# dpu_block_v2.py -- DPU-native attention surrogate of higher capacity (channel gate, two depthwise spatial paths and a global spatial gate) used for the approximated-attention model.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv
import ultralytics.nn.modules.block as _block


class DPUAttention(nn.Module):
    """Higher-capacity DPU-mappable replacement for ultralytics Attention (v2)."""

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)              # warm-start source
        self.value = Conv(h, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)   # dw 3x3 local (warm-start)
        self.pe2 = Conv(dim, dim, 3, 1, g=dim, act=False)  # dw 3x3 stacked -> 5x5 RF (new)
        self.proj = Conv(dim, dim, 1, act=False)           # warm-start
        r = max(dim // 4, 16)                              # richer SE (v1 was dim//8)
        self.se_fc1 = nn.Conv2d(dim, r, 1)
        self.se_fc2 = nn.Conv2d(r, dim, 1)
        self.gs = nn.Conv2d(dim, dim, 1)                   # coarse-global spatial gate (on pooled v)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        v = self.value(qkv)
        s = F.adaptive_avg_pool2d(v, 1)                    # global context (DPU global avg pool)
        c = F.relu(self.se_fc1(s), inplace=False)
        gch = F.hardsigmoid(self.se_fc2(c))                # per-channel gate in [0,1]
        gsp = F.hardsigmoid(self.gs(s))                    # coarse-global spatial gate (broadcast)
        sp = self.pe(v)
        sp = sp + self.pe2(sp)                             # 3x3 + 5x5-effective depthwise spatial
        x = v * gch * gsp + sp                             # channel*global gates on value + spatial
        return self.proj(x)


def convert_attention(model: nn.Module, verbose: bool = True) -> int:
    """Replace every ultralytics `Attention` with the v2 `DPUAttention`, warm-starting the
    surviving convs (qkv, pe, proj). pe2 / gs / resized-SE init fresh. Returns #blocks converted."""
    n = 0
    for _pass in range(4):
        changed = False
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, _block.Attention) and not isinstance(child, DPUAttention):
                    dim = child.qkv.conv.in_channels
                    ratio = child.key_dim / child.head_dim
                    dev = next(child.parameters()).device
                    new = DPUAttention(dim, num_heads=child.num_heads, attn_ratio=ratio)
                    new.qkv.load_state_dict(child.qkv.state_dict())
                    new.pe.load_state_dict(child.pe.state_dict())
                    new.proj.load_state_dict(child.proj.state_dict())
                    setattr(parent, name, new.to(dev))
                    n += 1
                    changed = True
        if not changed:
            break
    left = sum(1 for m in model.modules()
               if isinstance(m, _block.Attention) and not isinstance(m, DPUAttention))
    if verbose:
        print(f"[dpu_block_v2] converted {n} Attention block(s) -> DPUAttention(v2); remaining={left}", flush=True)
    assert left == 0, f"{left} real Attention block(s) remain after conversion"
    return n
