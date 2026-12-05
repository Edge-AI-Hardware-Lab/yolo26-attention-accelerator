# Concat fix-point checker and fixer

See `../../docs/CONCAT_FIX.md`. Run inside the Vitis AI 3.5 container (needs `xir`), never on the board.
Typical use:

```bash
python3 xm_concat.py <compiled.xmodel>                     # list concats, fix_points, shapes
python3 cfx_concat_int.py <out.json> <quantized>_int.xmodel [...]   # same check before compiling
python3 fix_concat_fp_all.py <src>_int.xmodel <dst>_int.xmodel --min_bytes 524288   # add --dry to only report
vai_c_xir -x <fixed>_int.xmodel -a /opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json -o <out> -n <name>
python3 mc_count.py <compiled.xmodel>                      # static LOAD / CONV / SAVE / MISC counts
```
