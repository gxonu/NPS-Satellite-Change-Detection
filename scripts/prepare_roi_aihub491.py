#!/usr/bin/env python
"""AI Hub 491 녹지지역 -> ROI 분류기 학습용 6x80x80 조각 (코드설명서 2절·3.2절).

[원문] 1508x754 를 전·후 754x754 로 분리, Lanczos 로 100x100 축소, 주석 x 는 754 로 나눈 나머지, 좌표 x100/754,
       정점 중앙값 중심 80x80, 80px 반사 확장. 2017·2018 = train, 2019 = val.
[추정] 라벨: polygon.shift 0(후 영상에만 있음 = 신축) = 양성, 1(철거)·2(변경) = 음성.
       원본의 "초기 선별 485개(양성 308·음성 177)" 기준은 문서에 없어 선별하지 않고 면적·shift 를 함께 저장한다.
"""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    zi = zipfile.ZipFile(Path(a.src) / "TS9_08_녹지지역.zip")
    zl = zipfile.ZipFile(Path(a.src) / "TL9_08_녹지지역.zip")
    rois, rows, skipped = [], [], 0
    for n in sorted(zl.namelist()):
        ann = json.loads(zl.read(n))["annotations"]
        if not ann:
            continue
        img = tifffile.imread(io.BytesIO(zi.read(n[:-len(".json")])))
        if img.shape != (754, 1508, 3):
            raise ValueError(f"{n}: {img.shape}")
        pair = [np.pad(np.asarray(Image.fromarray(img[:, s:s + 754]).resize((100, 100), Image.Resampling.LANCZOS)),
                       ((80, 80), (80, 80), (0, 0)), mode="reflect") for s in (0, 754)]
        for p in ann:
            pts = np.asarray(p["polygon.points"], np.float64)
            if pts[:, 0].min() < 754 <= pts[:, 0].max():     # 전·후 경계에 걸친 주석은 나머지 연산이 깨짐
                skipped += 1
                continue
            pts = np.stack([pts[:, 0] % 754, pts[:, 1]], 1) * (100 / 754)
            cx, cy = np.clip(np.round(np.median(pts, 0)), 0, 99).astype(int)
            x, y = pts.T
            area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            rois.append(np.concatenate([q[cy + 40:cy + 120, cx + 40:cx + 120] for q in pair], 2))
            year, shift = Path(n).name[:4], p["polygon.shift"]
            rows.append([len(rows), Path(n).name, p["polygon.id"], year, "val" if year == "2019" else "train", shift,
                         int(shift == 0), round(float(area), 1)])
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / "roi_uint8.npy", np.stack(rois))           # (N,80,80,6) = [전 RGB, 후 RGB]
    with (dst / "roi_index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("row file polygon year split shift label area_px".split())
        w.writerows(rows)
    for s in ("train", "val"):
        r = [x for x in rows if x[4] == s]
        print(s, len(r), "positive", sum(x[6] for x in r))
    print("skipped (경계에 걸침)", skipped)


if __name__ == "__main__":
    main()
