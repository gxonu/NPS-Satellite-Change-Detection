#!/usr/bin/env python
"""b-FLAIR-test 1,730쌍 -> m5 적응 학습용 171x171 타일과 색인 (코드설명서 3.2절).

prepare_bflair 는 설명서 7~8쪽 코드 그대로. 행정구역 35·52·86 = val, 나머지 = train.
벌목 라벨이 없으므로 tree_valid=0. 256 캔버스 패딩은 설명서대로 학습 로더에서 해야 한다(여기서는 171 유지).

  python scripts/prepare_bflair.py --src data/external/bflair --dst data/processed/bflair_171
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

VAL_DEPARTMENTS = {"35", "52", "86"}


def prepare_bflair(pre, post, building_mask):
    side = round(512 * 0.2 / 0.6)
    pre = np.asarray(Image.fromarray(pre[:, :, :3]).resize((side, side), Image.Resampling.LANCZOS))
    post = np.asarray(Image.fromarray(post[:, :, :3]).resize((side, side), Image.Resampling.LANCZOS))
    label = Image.fromarray((building_mask > 0).astype(np.uint8) * 255)
    label = np.asarray(label.resize((side, side), Image.Resampling.NEAREST)) > 0
    valid = (pre.max(2) > 0) & (post.max(2) > 0)
    building = (label & valid).astype(np.float32)
    target = np.stack([building, np.zeros_like(building)])
    return pre, post, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    meta = json.loads((src / "metadata.json").read_text())
    rows = []
    for k in sorted(meta, key=int):
        dep = str(meta[k]["departement"])
        split = "val" if dep in VAL_DEPARTMENTS else "train"
        pre, post, t = prepare_bflair(tifffile.imread(src / "t1" / f"{k}.tif"), tifffile.imread(src / "t2" / f"{k}.tif"),
                                      tifffile.imread(src / "annotations" / f"{k}.tif"))
        rel = f"tiles_bflair/{split}/bflair_{k}"
        out = dst / rel
        out.mkdir(parents=True, exist_ok=True)
        for name, arr in (("pre", pre), ("post", post), ("building", (t[0] * 255).astype(np.uint8)),
                          ("tree", (t[1] * 255).astype(np.uint8))):
            Image.fromarray(arr).save(out / f"{name}.png")
        black = float(1 - ((pre.max(2) > 0) & (post.max(2) > 0)).mean())
        rows.append([f"bflair_{k}", split, "bflair", rel, 0.6, int(t[0].any()), 0, 1, 0, round(black, 4), 0, dep])
    with (dst / "index_bflair.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("id split source rel gsd has_building has_tree bld_valid tree_valid black_frac is_water department".split())
        w.writerows(rows)
    for s in ("train", "val"):
        r = [x for x in rows if x[1] == s]
        print(s, len(r), "building+", sum(x[5] for x in r))


if __name__ == "__main__":
    main()
