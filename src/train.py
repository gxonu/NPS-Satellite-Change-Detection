"""변화탐지 모델 학습 루프 (m0~m4). 매 epoch 로컬 검증셋(kr_skysat_val 2,953쌍)을 공식 산식으로 채점.

근거: 코드설명서 6.1절 표(배치·학습률·epoch), DATASET_BUILD_v4.md 4절(색인·출처 가중치·pos_boost).
  m0 기본 증축       : train_index_v4_bld.csv, batch 32, lr 4e-4, 최대 100 epoch, 손실 base(1·1·0.5·0.2)
  m1 기본 두 클래스  : train_index_v4.csv,     batch 32, lr 2e-4, 최대 100 epoch, 손실 base
  m2 벌목 특화       : train_index_v4_tree.csv, m1 에서 시작, AdamW lr 8e-5, 선택 epoch 5, 벌목 손실 + presence 0.8,
                       양성 가중치 3배, 300px 미만 양성 추가 2배
  m3 ResNet 증축 보완: train_index_v4.csv, 인코더 lr 4e-5 / 나머지 2e-4, 선택 epoch 5
  m4 DINOv2 증축 보완: 인코더 동결, lr 3e-4, batch 24, 1,200 step
  m5 b-FLAIR 적응    : m0 에서 시작, a491 제외 + b-FLAIR 1,309쌍(가중치 15), 인코더 lr 1e-6, 선택 step 250

[추정] 옵티마이저 AdamW(wd 1e-2)·cosine 스케줄(warmup 3%)·bf16 autocast, 검증 시 TTA 끔(--val-tta 로 켬),
       best 기준 = gt.csv 로컬 점수.

예) CPU 점검:  python src/train.py --preset m3 --device cpu --limit-train 8 --limit-val 16 --epochs 1 --batch 2 \
                --out /tmp/smoke
    GPU 학습:  python src/train.py --preset m1 --device cuda:0 --out experiments/e101_m1_convnext
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score import load_gt, load_prediction, read_text, score  # noqa: E402
from src.data import AUG, SOURCE_WEIGHTS, SOURCES, ChangeDataset, TileStore, is_positive, sample_weights  # noqa: E402
from src.losses import LOSS_PRESETS, change_loss  # noqa: E402
from src.models import build_model, infer  # noqa: E402
from src.postprocess import POST, common_valid, mask_to_cell, postprocess_class  # noqa: E402

DATA = ROOT / "data/processed"
PRESETS = {
    "m0": dict(model="m0", index="train_index_v4_bld.csv", batch=32, lr=4e-4, enc_lr=None, epochs=100, loss="base"),
    "m1": dict(model="m1", index="train_index_v4.csv", batch=32, lr=2e-4, enc_lr=None, epochs=100, loss="base"),
    "m2": dict(model="m2", index="train_index_v4_tree.csv", batch=32, lr=8e-5, enc_lr=None, epochs=5, loss="tree",
               init="m1", tree_boost=True),
    "m3": dict(model="m3", index="train_index_v4.csv", batch=32, lr=2e-4, enc_lr=4e-5, epochs=5, loss="followup"),
    "m4": dict(model="m4", index="train_index_v4_bld.csv", batch=24, lr=3e-4, enc_lr=None, epochs=None, steps=1200,
               loss="followup"),
    # m5: [원문] m0 에서 시작, AI Hub 491 제외 + b-FLAIR 학습 1,309쌍(표본 가중치 15), 인코더 lr 1e-6, 선택 step 250
    #     [추정] batch 32, 나머지 lr 1e-5, 손실 followup
    "m5": dict(model="m5", index="train_index_v4_bld.csv", batch=32, lr=1e-5, enc_lr=1e-6, epochs=None, steps=250,
               loss="followup", init="m0", bflair_weight=15.0, exclude=["a491"]),
}
BFLAIR = DATA / "bflair_171"


def find_index(name: str) -> str:
    """색인 파일: data/processed/index_v4/ 의 '... (1).csv' 이름도 허용, 없으면 trainset zip 안."""
    for p in [DATA / "index_v4" / name, DATA / "index_v4" / name.replace(".csv", " (1).csv")]:
        if p.exists():
            return str(p)
    return f"{DATA / 'trainset_v4.zip'}::{name}"


def tree_small_boost(df, store, w):
    """m2: 벌목 양성 3배, 300px 미만 양성 추가 2배 (면적은 tree.png 에서 계산)."""
    pos = ((df["has_tree"] > 0) & (df["tree_valid"] > 0)).to_numpy()
    w = w.copy()
    for i in np.flatnonzero(pos):
        area = int((store.image(df.at[i, "rel"], "tree.png") > 127).sum())
        w[i] *= 3.0 * (2.0 if area < 300 else 1.0)
    return w


def make_optimizer(model, lr, enc_lr, wd=1e-2):
    enc = {id(p) for p in model.encoder_parameters()} if enc_lr else set()
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in enc], "lr": lr}]
    if enc:
        groups.append({"params": [p for p in model.parameters() if p.requires_grad and id(p) in enc], "lr": enc_lr})
    return torch.optim.AdamW(groups, weight_decay=wd)


@torch.no_grad()
def validate(model, ds, device, gt, out_csv, tta=False, batch=16):
    model.eval()
    rows = []
    for s in range(0, len(ds), batch):
        items = [ds[i] for i in range(s, min(s + batch, len(ds)))]
        pre = torch.stack([it["pre"] for it in items]).to(device)
        post = torch.stack([it["post"] for it in items]).to(device)
        prob, pres = infer(model, pre, post, tta=tta)
        prob, pres = prob.cpu().numpy(), pres.cpu().numpy()
        for j, it in enumerate(items):
            valid = it["px_valid"].numpy() > 0
            cells = [mask_to_cell(postprocess_class(prob[j, k], float(pres[j, k]), valid, POST[c]), POST[c])
                     for k, c in enumerate(("new_building", "tree_removal"))]
            rows.append((it["id"], *cells))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "new_building", "tree_removal"])
        w.writerows(rows)
    ids = {r[0] for r in rows}
    sub = {k: v for k, v in gt.items() if k in ids}
    return score(load_prediction(out_csv, set(gt)), sub)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--index")
    ap.add_argument("--root", action="append", help="타일 root (폴더/zip). 기본: trainset_v4.zip, valset_v4.zip")
    ap.add_argument("--val-gt", default=f"{DATA / 'valset_v4.zip'}::evalv4_meta_only/gt.csv")
    ap.add_argument("--init", help="시작 가중치 .pt (m2 는 m1 best, m5 는 m0 best)")
    ap.add_argument("--pretrained", action="store_true",
                    help="원본과 같은 timm 사전학습 가중치(models.ZOO 태그, 상업 이용 가능 라이선스) 사용 — 첫 실행 시 다운로드")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--steps", type=int, help="총 step 수 (지정 시 epochs 대신)")
    ap.add_argument("--epoch-samples", type=int, default=0, help="epoch 당 가중 복원추출 수 (기본: 학습 행 수)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--val-tta", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto",
                    help="auto: GPU 가 bf16 을 하드웨어로 지원하면 bf16, 아니면(T4 등) fp16+GradScaler")
    ap.add_argument("--hours", type=float, help="학습 시간 예산(검증 포함). 지정하면 epoch 대신 경과 시간으로 학습률을 줄이고 끝낸다")
    ap.add_argument("--resume", action="store_true", help="<out>/last.pt 가 있으면 이어서 학습")
    ap.add_argument("--no-val", action="store_true", help="검증셋이 없는 서버용. best.pt = 마지막 가중치")
    ap.add_argument("--exclude-source", action="append", default=[], help="학습에서 뺄 출처")
    ap.add_argument("--ckpt-every", type=int, default=300, help="last.pt 저장 간격(step)")
    ap.add_argument("--keep-every", type=int, default=0, help="N epoch 마다 가중치를 ep###.pt 로 따로 남김(다른 서버에서 채점용)")
    a = ap.parse_args(argv)

    cfg = dict(PRESETS[a.preset])
    for k in ("batch", "lr", "epochs", "steps"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if cfg.get("init") and not a.init:
        ap.error(f"{a.preset} 는 {cfg['init']} 가중치에서 시작합니다: --init <{cfg['init']} best.pt> 필요")
    cfg["index"] = a.index or find_index(cfg["index"])
    roots = a.root or [str(DATA / "trainset_v4.zip"), str(DATA / "valset_v4.zip")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)

    import pandas as pd
    full = pd.read_csv(io.StringIO(read_text(cfg["index"])))
    tr = full[(full["split"] == "train") & full["source"].isin(SOURCES)].reset_index(drop=True)
    va = full[(full["split"] == "val") & (full["source"] == "kr_skysat_val")].reset_index(drop=True)
    tr = tr[~tr["source"].isin(cfg.get("exclude", []) + a.exclude_source)].reset_index(drop=True)
    if cfg.get("bflair_weight"):
        bf = pd.read_csv(BFLAIR / "index_bflair.csv")
        tr = pd.concat([tr, bf[bf["split"] == "train"][list(tr.columns)]], ignore_index=True)
        roots.append(str(BFLAIR))
    if a.limit_train:
        tr = tr.sample(n=min(a.limit_train, len(tr)), random_state=a.seed).reset_index(drop=True)
    if a.limit_val:
        va = va.head(a.limit_val)
    store = TileStore(roots)
    w = sample_weights(tr, {**SOURCE_WEIGHTS, "bflair": cfg.get("bflair_weight", 1.0)}, pos_boost=2.0)
    if cfg.get("tree_boost"):
        w = tree_small_boost(tr, store, w)
    n_epoch = a.epoch_samples or len(tr)
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), n_epoch, replacement=True)
    tr_ds = ChangeDataset(tr, store, train=True, aug=AUG, seed=a.seed)
    va_ds = ChangeDataset(va, store, train=False)
    loader = torch.utils.data.DataLoader(tr_ds, batch_size=cfg["batch"], sampler=sampler, num_workers=a.workers,
                                         drop_last=len(tr) >= cfg["batch"], persistent_workers=a.workers > 0,
                                         collate_fn=lambda b: {k: (torch.stack([x[k] for x in b]) if k != "id" else
                                                                   [x[k] for x in b]) for k in b[0]})
    steps_per_epoch = max(1, len(loader))
    total = cfg.get("steps") or steps_per_epoch * cfg["epochs"]
    epochs = math.ceil(total / steps_per_epoch)

    model = build_model(cfg["model"], pretrained=a.pretrained)
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=True)
        print("init", a.init, model.load_state_dict(sd.get("model", sd), strict=False))
    model.to(device)
    opt = make_optimizer(model, cfg["lr"], cfg.get("enc_lr"))
    base_lr = [g["lr"] for g in opt.param_groups]
    if a.hours and not cfg.get("steps"):      # step 수가 정해진 모델(m4, m5)은 step 과 시간 중 먼저 닿는 쪽에서 끝난다
        total = epochs = 10**9
    loss_cfg = LOSS_PRESETS[cfg["loss"]]
    gt = None if a.no_val else load_gt(a.val_gt)
    mode = a.amp
    if mode == "auto":
        mode = "none" if device.type != "cuda" else (
            "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16")
    amp, dtype = mode != "none", torch.float16 if mode == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler(device.type, enabled=mode == "fp16")
    run = dict(cfg, roots=roots, hours=a.hours, exclude_source=a.exclude_source, n_train=len(tr), n_val=len(va), steps_total=total, epochs_run=epochs,
               steps_per_epoch=steps_per_epoch, device=str(device), amp=mode, seed=a.seed, aug=AUG, loss_cfg=vars(loss_cfg),
               pos_rate=float(is_positive(tr).mean()), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "config.json").write_text(json.dumps(run, ensure_ascii=False, indent=1))
    print(json.dumps(run, ensure_ascii=False))

    step, best, ep0, spent = 0, -1.0, 1, 0.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, best, ep0, spent = ck["step"], ck["best"], ck["epoch"] + 1, ck["spent"]
        print(f"resume step {step} epoch {ep0} spent {spent / 3600:.2f}h", flush=True)
    began = time.time() - spent
    bad = 0

    def progress():
        return max(step / total, (time.time() - began) / (a.hours * 3600) if a.hours else 0.0)

    def save(name, **kw):      # 임시 파일에 쓰고 교체: 저장 중에 rsync 로 가져가도 깨지지 않음
        torch.save({"model": model.state_dict(), "epoch": ep, "cfg": run, **kw}, out / (name + ".tmp"))
        (out / (name + ".tmp")).replace(out / name)

    def save_last():
        save("last.pt", opt=opt.state_dict(), scaler=scaler.state_dict(), step=step, best=best,
             spent=time.time() - began)

    log = (out / "metrics.jsonl").open("a")
    for ep in range(ep0, 10**9):      # 끝은 progress() 가 정한다(중간에 끊겨 이어 학습해도 총 step 유지)
        if progress() >= 1:
            break
        model.train()
        tr_ds.set_epoch(ep)
        t0, agg, n_ep = time.time(), {}, 0
        for batch in loader:
            p = progress()
            for g, lr0 in zip(opt.param_groups, base_lr):
                g["lr"] = lr0 * min(1.0, p / 0.03 + 0.01) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=amp):
                logits, pres = model(batch["pre"], batch["post"])
            L = change_loss(logits, pres, batch, loss_cfg)
            bad = 0 if torch.isfinite(L["loss"]) else bad + 1
            if bad >= 5:
                raise RuntimeError(f"loss 가 5번 연속 NaN/inf (step {step})")
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            n_ep += 1
            for k, v in L.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach())
            if step % 100 == 0:
                mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0
                print(f"step {step} ep {ep} {(time.time() - t0) / n_ep:.3f}s/step loss {agg['loss'] / n_ep:.3f} "
                      f"진행 {progress():.1%} GPU {mem:.1f}GB", flush=True)
            if step % a.ckpt_every == 0:
                save_last()
            if progress() >= 1:
                break
        rec = {"epoch": ep, "step": step, "time_s": round(time.time() - t0, 1),
               **{f"train_{k}": v / max(1, n_ep) for k, v in agg.items()}}
        if device.type == "cuda":
            rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if not a.no_val and (ep % a.val_every == 0 or progress() >= 1):
            r = validate(model, va_ds, device, gt, out / "val_pred" / f"ep{ep:03d}.csv", tta=a.val_tta)
            rec.update({"val_score": r["score"],
                        **{f"val_{c}_{m}": r["classes"][c][m] for c in r["classes"] for m in ("score", "f1", "shape")}})
            if r["score"] > best:
                best = r["score"]
                save("best.pt", val=r)
        if a.no_val:
            save("best.pt")
        if a.keep_every and (ep % a.keep_every == 0 or progress() >= 1):
            save(f"ep{ep:03d}.pt")
        save_last()
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    print(f"done best={best:.4f} -> {out}")


if __name__ == "__main__":
    main()
