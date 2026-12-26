#!/usr/bin/env python
"""AI Hub 71363 SkySat -> 지붕 분할 256x256 crop (VGG16-UNet 보조망 학습용, 코드설명서 3.2절).

[원문] 1·2·3번 밴드 = RGB, 라벨 10 = 건물, 8연결 40~3,000px 건물 중심 주변 최대 4개, 전체 위치 최소 6개, 중복 제거,
       검정 5% 초과 제외, 좌표계+변환행렬 식별값으로 학습·검증 분리.
[추정] 중심 주변 흔들림 ±32px, 검증 비율 20%(원본 11,507 : 2,814), 난수 시드.
"""
import argparse
import csv
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi

S = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--val-frac", type=float, default=0.2)
    a = ap.parse_args()
    zi = zipfile.ZipFile(Path(a.src) / "VS_02._Skyset.zip")
    zl = zipfile.ZipFile(Path(a.src) / "VL_01.LABEL_02._Skyset.zip")
    labels = {n.strip("/"): n for n in zl.namelist()}
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    # 작은 파일 수만 개를 NAS 에 만들지 않도록 zip 하나에 담는다 (src.data.TileStore 로 읽힘)
    with zipfile.ZipFile(dst / "roof_crops.zip", "w", zipfile.ZIP_STORED) as out:
        for raw in sorted(zi.namelist()):
            name = raw.strip("/")
            with tifffile.TiffFile(io.BytesIO(zi.read(raw))) as tf:
                img, g = tf.asarray()[:, :, :3], tf.pages[0].geotiff_tags
            lab = tifffile.imread(io.BytesIO(zl.read(labels[name]))) == 10
            loc = f"{g.get('ProjectedCSTypeGeoKey')}|{g.get('ModelPixelScale')}|{g.get('ModelTiepoint')}"
            h = hashlib.sha1(loc.encode()).hexdigest()
            split = "val" if int(h[:8], 16) / 2**32 < a.val_frac else "train"
            rng = np.random.default_rng(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16))
            H, W = lab.shape
            cc, n = ndi.label(lab, structure=np.ones((3, 3)))
            area = np.bincount(cc.ravel(), minlength=n + 1)
            ids = [i for i in range(1, n + 1) if 40 <= area[i] <= 3000]
            pos = []
            if ids:
                for i in rng.choice(ids, min(4, len(ids)), replace=False):
                    cy, cx = ndi.center_of_mass(cc == i)
                    jy, jx = rng.integers(-32, 33, 2)
                    pos.append((int(np.clip(cy - S / 2 + jy, 0, H - S)), int(np.clip(cx - S / 2 + jx, 0, W - S))))
            while len(pos) < 6:
                pos.append((int(rng.integers(H - S + 1)), int(rng.integers(W - S + 1))))
            for y, x in sorted(set(pos)):
                c = img[y:y + S, x:x + S]
                if (c == 0).all(-1).mean() > 0.05:
                    continue
                m = lab[y:y + S, x:x + S]
                rel = f"roof/{split}/{Path(name).stem}_{y}_{x}"
                for k, arr in (("image", c), ("mask", (m * 255).astype(np.uint8))):
                    b = io.BytesIO()
                    Image.fromarray(np.ascontiguousarray(arr)).save(b, "PNG")
                    out.writestr(f"{rel}/{k}.png", b.getvalue())
                rows.append([rel, split, h[:12], int(m.sum())])
    with (dst / "roof_index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("rel split location building_px".split())
        w.writerows(rows)
    tr, va = [{r[2] for r in rows if r[1] == s} for s in ("train", "val")]
    for s in ("train", "val"):
        r = [x for x in rows if x[1] == s]
        print(s, len(r), "with building", sum(x[3] > 0 for x in r))
    print("locations", len(tr), len(va), "overlap", len(tr & va))


if __name__ == "__main__":
    main()
