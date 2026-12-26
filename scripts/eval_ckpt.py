#!/usr/bin/env python
"""학습 가중치(.pt)를 로컬 검증셋 v4 로 채점(공식 산식). 검증셋이 AI Hub 유래라 국외 서버에 두지 않을 때 쓴다.

python scripts/eval_ckpt.py --ckpt experiments/e100_t4_overseas/m1/ep005.pt --out <폴더> [--device cpu] [--every 4] [--tta]
--every N: 검증 쌍을 N 개마다 하나만 써서 빠르게 본다(epoch 비교용, 최종 비교는 1).
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score import load_gt, read_text  # noqa: E402
from src.data import ChangeDataset, TileStore  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import DATA, find_index, validate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--tta", action="store_true")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("THREADS", 8)))
idx = pd.read_csv(io.StringIO(read_text(find_index("train_index_v4.csv"))))
va = idx[(idx["split"] == "val") & (idx["source"] == "kr_skysat_val")].iloc[::a.every].reset_index(drop=True)
ds = ChangeDataset(va, TileStore([DATA / "valset_v4.zip"]), train=False)
gt = load_gt(f"{DATA / 'valset_v4.zip'}::evalv4_meta_only/gt.csv")
for c in a.ckpt:
    t0, ck = time.time(), torch.load(c, map_location="cpu", weights_only=False)
    m = build_model(ck["cfg"]["model"])
    m.load_state_dict(ck["model"])
    name = f"{Path(c).parent.name}_{Path(c).stem}_every{a.every}{'_tta' if a.tta else ''}"
    r = validate(m.to(a.device), ds, torch.device(a.device), gt, Path(a.out) / f"{name}.csv", tta=a.tta)
    rec = {"ckpt": c, "epoch": ck["epoch"], "n": len(va), "score": round(r["score"], 4),
           **{f"{k}_{x}": round(v[x], 4) for k, v in r["classes"].items() for x in ("score", "f1", "shape")},
           "time_s": round(time.time() - t0)}
    with open(Path(a.out) / "scores.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
