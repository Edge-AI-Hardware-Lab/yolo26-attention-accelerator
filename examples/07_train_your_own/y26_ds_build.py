#!/usr/bin/env python3
# y26_ds_build.py -- Builds Pascal VOC or KITTI in YOLO format from Ultralytics' own dataset definitions, with a COCO-style JSON of the val labels.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
y26_ds_build.py <voc|kitti> <work dir on /scratch> <out dir>
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def log(*a):
    print(*a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


IMG_EXT = (".jpg", ".jpeg", ".png")


def images_of(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)


def move_all(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(src).iterdir()):
        if p.is_file():
            t = dst / p.name
            assert not t.exists(), "name collision while merging: %s" % t
            shutil.move(str(p), str(t))
            n += 1
    return n


def main():
    ds, work, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    assert ds in ("voc", "kitti"), ds
    assert str(work).startswith("/scratch/"), "work dir must be node-local scratch"
    assert not (out / "BUILD_OK").exists() and not (out / ("%s_yolo.tar" % ds)).exists(), \
        "%s already holds a built dataset: nothing is overwritten" % out
    import yaml as pyyaml
    import ultralytics
    from ultralytics.utils.downloads import safe_download
    yfile = Path(ultralytics.__file__).parent / "cfg" / "datasets" / {"voc": "VOC.yaml", "kitti": "kitti.yaml"}[ds]
    data = pyyaml.safe_load(open(yfile, encoding="utf-8"))
    names = [data["names"][i] for i in sorted(data["names"])]
    log("DS_BUILD", ds, "ultralytics", ultralytics.__version__, "definition", yfile, "md5",
        hashlib.md5(open(yfile, "rb").read()).hexdigest(), "classes", len(names))
    work.mkdir(parents=True, exist_ok=True)
    stage = work / "stage"
    t0 = time.time()
    if ds == "voc":
        root = work / "VOC"
        data["path"] = root
        exec(data["download"], {"yaml": data})          # Ultralytics' own download + conversion (check_det_dataset)
        zips = sorted((root / "images").glob("*.zip"))
        assert len(zips) == 3, "expected 3 VOC archives, found %s" % [z.name for z in zips]
        merged = {}
        for sp in ("train2012", "train2007", "val2012", "val2007"):
            merged[sp] = (move_all(root / "images" / sp, stage / "images" / "train"),
                          move_all(root / "labels" / sp, stage / "labels" / "train"))
        merged["test2007"] = (move_all(root / "images" / "test2007", stage / "images" / "val"),
                              move_all(root / "labels" / "test2007", stage / "labels" / "val"))
        log("DS_BUILD voc folders (images, labels) merged:", json.dumps(merged))
    else:
        url = data["download"]
        assert isinstance(url, str) and url.startswith("http") and url.endswith(".zip"), url
        safe_download(url, dir=work, unzip=True, delete=False)
        zips = sorted(work.glob("*.zip"))
        assert len(zips) == 1, "expected 1 KITTI archive, found %s" % [z.name for z in zips]
        cand = [p for p in work.rglob("images") if p.is_dir() and (p / "train").is_dir() and (p / "val").is_dir()]
        assert len(cand) == 1, "KITTI layout not found after unzip: %s" % cand
        root = cand[0].parent
        for kind in ("images", "labels"):
            for sp in ("train", "val"):
                move_all(root / kind / sp, stage / kind / sp)
        merged = {}
    log("DS_BUILD download + conversion seconds", round(time.time() - t0))

    # ---- counts and checks
    import cv2
    counts = {"dataset": ds, "ultralytics": ultralytics.__version__, "definition": str(yfile.name),
              "names": names, "merged_from": merged, "splits": {}}
    gt = None
    for sp in ("train", "val"):
        imgs = images_of(stage / "images" / sp)
        ldir = stage / "labels" / sp
        assert ldir.is_dir() and not ldir.is_symlink() and not (stage / "images" / sp).is_symlink()
        n_lab = len(list(ldir.glob("*.txt")))
        per_cls = [0] * len(names)
        empty = missing = bad = 0
        exts = {}
        if sp == "val":
            gt = {"info": {"description": "%s val ground truth from the Ultralytics YOLO labels (y26_ds_build.py)" % ds,
                           "y26_yolo_gt": True, "nc": len(names)},
                  "images": [], "annotations": [],
                  "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)]}
        aid = 0
        for k, p in enumerate(imgs):
            exts[p.suffix.lower()] = exts.get(p.suffix.lower(), 0) + 1
            lp = ldir / (p.stem + ".txt")
            rows = []
            if lp.is_file():
                for line in lp.read_text().splitlines():
                    v = line.split()
                    if not v:
                        continue
                    if len(v) != 5:
                        bad += 1
                        continue
                    rows.append((int(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4])))
            else:
                missing += 1
            if not rows:
                empty += 1
            for r in rows:
                per_cls[r[0]] += 1
            if sp == "val":
                im = cv2.imread(str(p), cv2.IMREAD_COLOR)   # the reader of the harness: same height / width
                assert im is not None, "cannot read %s" % p
                h, w = im.shape[:2]
                gt["images"].append({"id": k + 1, "file_name": p.name, "width": w, "height": h})
                for c, xc, yc_, bw, bh in rows:
                    aid += 1
                    x, y, ww, hh = (xc - bw / 2) * w, (yc_ - bh / 2) * h, bw * w, bh * h
                    gt["annotations"].append({"id": aid, "image_id": k + 1, "category_id": c + 1,
                                              "bbox": [round(x, 3), round(y, 3), round(ww, 3), round(hh, 3)],
                                              "area": round(ww * hh, 3), "iscrowd": 0})
        counts["splits"][sp] = {"images": len(imgs), "label_files": n_lab, "images_without_label_file": missing,
                                "images_without_boxes": empty, "bad_label_lines": bad, "boxes": sum(per_cls),
                                "boxes_per_class": dict(zip(names, per_cls)), "image_types": exts}
        log("DS_BUILD", ds, sp, json.dumps({k: v for k, v in counts["splits"][sp].items() if k != "boxes_per_class"}))
        assert len(imgs) > 0 and sum(per_cls) > 0 and bad == 0
    want = {"voc": (16551, 4952), "kitti": (5985, 1496)}[ds]           # the counts of the Ultralytics yaml comments
    have = (counts["splits"]["train"]["images"], counts["splits"]["val"]["images"])
    counts["expected_images_train_val"] = list(want)
    counts["images_match_ultralytics_yaml"] = have == want
    log("DS_BUILD images train/val", have, "Ultralytics yaml says", want, "MATCH" if have == want else "DIFFERENT")
    assert have == want, "image counts differ from the Ultralytics definition"
    (stage / "annotations").mkdir(exist_ok=True)
    with open(stage / "annotations" / "instances_val.json", "w") as f:
        json.dump(gt, f)
    with open(stage / "names.yaml", "w") as f:
        f.write("names:\n" + "".join("  %d: %s\n" % (i, n) for i, n in enumerate(names)))

    # ---- to /dpc: archives, tar, checksums, counts
    (out / "archives").mkdir(parents=True, exist_ok=True)
    sums = []
    for z in zips:
        t = out / "archives" / z.name
        assert not t.exists(), "%s exists" % t
        shutil.copy2(str(z), str(t))
        s1, s2 = sha256(z), sha256(t)
        assert s1 == s2, "copy of %s differs" % z.name
        sums.append((s1, "archives/" + z.name, t.stat().st_size))
        log("DS_BUILD archive", z.name, t.stat().st_size, "bytes sha256", s1)
    tar = out / ("%s_yolo.tar" % ds)
    subprocess.run(["tar", "-cf", str(tar), "-C", str(stage), "images", "labels", "annotations", "names.yaml"], check=True)
    sums.append((sha256(tar), tar.name, tar.stat().st_size))
    log("DS_BUILD tar", tar, tar.stat().st_size, "bytes sha256", sums[-1][0])
    with open(out / "SHA256SUMS.txt", "w") as f:
        for s, n, b in sums:
            f.write("%s  %s  (%d bytes)\n" % (s, n, b))
    counts["files"] = [{"name": n, "bytes": b, "sha256": s} for s, n, b in sums]
    counts["built"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out / "COUNTS.json", "w") as f:
        json.dump(counts, f, indent=1)
    shutil.copy2(str(stage / "names.yaml"), str(out / "names.yaml"))
    (out / "BUILD_OK").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    log("DS_BUILD_OK", ds, "out", out, "seconds", round(time.time() - t0))


if __name__ == "__main__":
    main()
