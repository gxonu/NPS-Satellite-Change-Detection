#!/usr/bin/env python
"""m0~m5 앙상블(코드설명서 5.3절)과 단일 모델을 로컬 검증셋 v4 로 한 번에 채점. ROI·SAM3 후처리는 포함하지 않는다.

python scripts/eval_ensemble.py --runs experiments/e100_t4_full --out <폴더> [--every 4] [--tta]
--tta 는 원본처럼 8종 최댓값(약 8배 느림). --every N 은 검증 쌍을 N 개마다 하나만 쓴다.
"""
import argparse
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score import load_gt, load_prediction, read_text, score  # noqa: E402
from src.data import ChangeDataset, TileStore  # noqa: E402
from src.models import build_model, ensemble_building, ensemble_tree, infer  # noqa: E402
from src.postprocess import POST, mask_to_cell, postprocess_class  # noqa: E402
from src.train import DATA, find_index  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--tta", action="store_true")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("THREADS", 16)))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
idx = pd.read_csv(io.StringIO(read_text(find_index("train_index_v4.csv"))))
va = idx[(idx["split"] == "val") & (idx["source"] == "kr_skysat_val")].iloc[::a.every].reset_index(drop=True)
ds = ChangeDataset(va, TileStore([DATA / "valset_v4.zip"]), train=False)
models, info = {}, {}
for i in range(6):
    ck = torch.load(Path(a.runs) / f"m{i}/best.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["cfg"]["model"])
    m.load_state_dict(ck["model"])
    models[i], info[f"m{i}"] = m.to(a.device).eval(), {"epoch": ck["epoch"]}
rows, t0 = {}, time.time()
for s in range(0, len(ds), a.batch):
    items = [ds[i] for i in range(s, min(s + a.batch, len(ds)))]
    pre, post = (torch.stack([it[k] for it in items]).to(a.device) for k in ("pre", "post"))
    r = {i: infer(m, pre, post, tta=a.tta) for i, m in models.items()}
    r384 = infer(models[1], pre, post, tta=a.tta, size=384)
    out_ = {f"m{i}": r[i] for i in r}
    ens = []
    for k in (0, 1):                                    # 0: 확률맵, 1: presence
        b = ensemble_building({i: r[i][k][:, 0] for i in r})
        t = ensemble_tree(r[1][k][:, 1], r[2][k][:, 1], r384[k][:, 1])
        ens.append(torch.stack([b, t], 1))
    out_["ensemble"] = tuple(ens)
    for name, (prob, pres) in out_.items():
        prob, pres = prob.cpu().numpy(), pres.cpu().numpy()
        for j, it in enumerate(items):
            v = it["px_valid"].numpy() > 0
            rows.setdefault(name, []).append((it["id"], *(
                mask_to_cell(postprocess_class(prob[j, c], float(pres[j, c]), v, POST[n]), POST[n])
                for c, n in enumerate(("new_building", "tree_removal")))))
    if (s // a.batch) % 20 == 0:
        print(f"{s + len(items)}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
tag = f"every{a.every}{'_tta' if a.tta else ''}"
result = {"n": len(ds), "tta": a.tta, "models": info}
for g in ("gt", "gt_p40", "gt_p27", "gt_p15"):
    gt = load_gt(f"{DATA / 'valset_v4.zip'}::evalv4_meta_only/{g}.csv")
    ids = set(va["id"])
    sub = {k: v for k, v in gt.items() if k in ids}
    for name, rr in rows.items():
        p = out / f"{name}_{tag}.csv"
        if g == "gt":
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "new_building", "tree_removal"])
                w.writerows(rr)
        pred = load_prediction(p, ids)
        r = score({k: v for k, v in pred.items() if k in sub}, sub)
        result.setdefault(name, {})[g] = {"n": len(sub), "score": round(r["score"], 4), **{
            f"{c}_{x}": round(v[x], 4) for c, v in r["classes"].items() for x in ("score", "f1", "shape")}}
(out / f"summary_{tag}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
for name in rows:
    print(name, result[name]["gt"])
