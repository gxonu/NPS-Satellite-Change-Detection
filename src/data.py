"""학습·검증 데이터: 타일 저장소(zip/폴더), 색인, 가중 샘플러, 증강.

근거: trainset_v4.zip 의 DATASET_BUILD_v4.md 4절(학습 설정), 코드설명서 1절(공통 유효영역)·6.1절(가중 표본 추출).

  data:
    index: train_index_v4.csv      (34,472행 = train 31,519 + val 2,953)
    sources: [linz, valais, a491, linz_akl, linz_akl22, kr_skysat_synth]
    source_weights: {linz: 1.0, valais: 1.0, a491: 1.0, linz_akl: 1.0, linz_akl22: 1.0, kr_skysat_synth: 0.5}
    pos_boost: 2.0
    aug: {p_swap: 0.15, p_nodata: 0.25, p_shadow: 0.3, max_shift: 3}
  bld_valid / tree_valid 로 클래스별 손실을 반드시 가린다.

[원문 그대로] 위 설정값, 색인 열, 타일 파일 이름(pre/post/building/tree.png), ImageNet 정규화.
[원문 그대로] 증강 수치·방식은 코드설명서 3.4절(아래 augment docstring), p_shift 0.35 도 3.4절.
[추정] p_nodata 구현, 양성 판정 = (has_building & bld_valid) | (has_tree & tree_valid).
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CLASSES = ("new_building", "tree_removal")
SOURCES = ("linz", "valais", "a491", "linz_akl", "linz_akl22", "kr_skysat_synth")
SOURCE_WEIGHTS = {"linz": 1.0, "valais": 1.0, "a491": 1.0, "linz_akl": 1.0, "linz_akl22": 1.0, "kr_skysat_synth": 0.5}
AUG = {"p_swap": 0.15, "p_nodata": 0.25, "p_shadow": 0.3, "max_shift": 3, "p_shift": 0.35}


# ---------------------------------------------------------------- 저장소
class TileStore:
    """여러 root(폴더 또는 zip)에서 '<rel>/<name>.png' 를 찾아 읽는다. DataLoader worker 마다 zip 을 새로 연다."""

    def __init__(self, roots):
        self.roots = [Path(r) for r in roots]
        self._names: list[set | None] = []
        for r in self.roots:
            if r.suffix == ".zip":
                with zipfile.ZipFile(r) as z:
                    self._names.append(set(z.namelist()))
            else:
                self._names.append(None)
        self._zips: dict[int, zipfile.ZipFile] = {}
        self._pid = None

    def _zip(self, i: int) -> zipfile.ZipFile:
        if self._pid != os.getpid():
            self._zips, self._pid = {}, os.getpid()
        if i not in self._zips:
            self._zips[i] = zipfile.ZipFile(self.roots[i])
        return self._zips[i]

    def read_bytes(self, rel: str, name: str) -> bytes:
        key = f"{rel}/{name}"
        for i, (root, names) in enumerate(zip(self.roots, self._names)):
            if names is not None:
                if key in names:
                    return self._zip(i).read(key)
            elif (root / key).exists():
                return (root / key).read_bytes()
        raise FileNotFoundError(key)

    def has(self, rel: str, name: str = "pre.png") -> bool:
        key = f"{rel}/{name}"
        return any((key in n) if n is not None else (r / key).exists() for r, n in zip(self.roots, self._names))

    def image(self, rel: str, name: str) -> np.ndarray:
        with Image.open(io.BytesIO(self.read_bytes(rel, name))) as im:
            return np.asarray(im.convert("RGB") if name in ("pre.png", "post.png") else im.convert("L"))


# ---------------------------------------------------------------- 색인·샘플러
def load_index(path, split: str | None = None, sources=None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if split is not None:
        df = df[df["split"] == split]
    if sources is not None:
        df = df[df["source"].isin(list(sources))]
    return df.reset_index(drop=True)


def is_positive(df: pd.DataFrame) -> np.ndarray:
    return (((df["has_building"] > 0) & (df["bld_valid"] > 0)) | ((df["has_tree"] > 0) & (df["tree_valid"] > 0))).to_numpy()


def sample_weights(df: pd.DataFrame, source_weights=SOURCE_WEIGHTS, pos_boost: float = 2.0) -> np.ndarray:
    w = df["source"].map(lambda s: source_weights.get(s, 1.0)).to_numpy(np.float64)
    return w * np.where(is_positive(df), pos_boost, 1.0)


# ---------------------------------------------------------------- 증강 (코드설명서 3.4절)
def _shift_zero(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """정수 화소 평행이동, 빈 영역은 0(무영상)으로 채움."""
    out = np.zeros_like(img)
    h, w = img.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = img[ys, xs]
    return out


def augment(pre, post, bld, tree, rng: np.random.Generator, aug=AUG, geometric: bool = True,
            cls_valid=(1, 1)):
    """[원문] 무작위 90도 회전, 좌우·상하 반전 각 0.5 / p_shadow(0.30): 한 시점에 밝기 배율 0.72~1.28·가산 -18~18
    / 0.35 확률로 pre 를 -3~3px 이동, 빈 곳 0 / 유효 클래스 변화 마스크가 빈 샘플만 0.15 확률로 전·후 교환.
    [추정] p_nodata(0.25, DATASET_BUILD 설정)는 한 시점 가장자리에 검은 사각형 주입. 밝기 변환은 영상 화소에만."""
    pre, post, bld, tree = pre.copy(), post.copy(), bld.copy(), tree.copy()
    if geometric:
        k = int(rng.integers(4))
        arrs = [np.rot90(a, k, axes=(0, 1)) for a in (pre, post, bld, tree)]
        if rng.random() < 0.5:
            arrs = [a[:, ::-1] for a in arrs]
        if rng.random() < 0.5:
            arrs = [a[::-1] for a in arrs]
        pre, post, bld, tree = [np.ascontiguousarray(a) for a in arrs]
    if rng.random() < aug.get("p_shadow", 0.30):
        tgt = pre if rng.random() < 0.5 else post
        has = tgt.max(-1) > 0
        x = tgt.astype(np.float32) * rng.uniform(0.72, 1.28) + rng.uniform(-18, 18)
        tgt[has] = np.clip(x, 0, 255).astype(np.uint8)[has]
    s = int(aug.get("max_shift", 3))
    if s > 0 and rng.random() < aug.get("p_shift", 0.35):
        pre = _shift_zero(pre, int(rng.integers(-s, s + 1)), int(rng.integers(-s, s + 1)))
    empty = all(not (v and m.any()) for v, m in zip(cls_valid, (bld, tree)))
    if empty and rng.random() < aug.get("p_swap", 0.15):
        pre, post = post, pre
    if rng.random() < aug.get("p_nodata", 0.0):
        tgt = pre if rng.random() < 0.5 else post
        h, w = tgt.shape[:2]
        rh, rw = int(rng.integers(16, h // 2)), int(rng.integers(16, w // 2))
        side = int(rng.integers(4))
        y0 = 0 if side == 0 else (h - rh if side == 1 else int(rng.integers(0, h - rh)))
        x0 = 0 if side == 2 else (w - rw if side == 3 else int(rng.integers(0, w - rw)))
        tgt[y0:y0 + rh, x0:x0 + rw] = 0
    return pre, post, bld, tree


def pad_native(pre, post, target, size=256, offset=None):
    """코드설명서 7쪽 그대로: 작은 타일을 확대하지 않고 검정 캔버스에 배치. offset 없으면 중앙."""
    h, w = pre.shape[:2]
    if pre.shape != post.shape or target.shape[1:] != (h, w):
        raise ValueError("Image and label dimensions must agree")
    if h > size or w > size:
        raise ValueError("Tile exceeds canvas; refusing implicit rescale")
    y, x = offset if offset is not None else ((size - h) // 2, (size - w) // 2)
    if not (0 <= y <= size - h and 0 <= x <= size - w):
        raise ValueError("Invalid padding offset")
    a = np.zeros((size, size, 3), pre.dtype)
    b = np.zeros_like(a)
    t = np.zeros((target.shape[0], size, size), target.dtype)
    a[y:y + h, x:x + w] = pre
    b[y:y + h, x:x + w] = post
    t[:, y:y + h, x:x + w] = target
    return a, b, t


def normalize(img: np.ndarray) -> np.ndarray:
    return ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


# ---------------------------------------------------------------- Dataset
class ChangeDataset:
    """torch Dataset 호환. 반환: dict(pre[3,H,W], post[3,H,W], target[2,H,W], cls_valid[2], px_valid[H,W], presence[2])."""

    def __init__(self, df: pd.DataFrame, store: TileStore, train: bool, aug=AUG, geometric: bool = True, seed: int = 0):
        self.df, self.store, self.train, self.aug, self.geometric, self.seed = (df.reset_index(drop=True), store, train,
                                                                                aug, geometric, seed)
        self._epoch = 0

    def set_epoch(self, e: int):
        self._epoch = e

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int):
        import torch
        row = self.df.iloc[i]
        rel = row["rel"]
        pre = self.store.image(rel, "pre.png")
        post = self.store.image(rel, "post.png")
        bld = (self.store.image(rel, "building.png") > 127).astype(np.uint8)
        tree = (self.store.image(rel, "tree.png") > 127).astype(np.uint8)
        rng = np.random.default_rng([self.seed, self._epoch, i, int(torch.randint(2**31, (1,)))]) if self.train else None
        if pre.shape[0] < 256 or pre.shape[1] < 256:      # b-FLAIR 171x171: 학습은 무작위 위치, 검증은 중앙
            h, w = pre.shape[:2]
            off = (int(rng.integers(257 - h)), int(rng.integers(257 - w))) if self.train else None
            pre, post, (bld, tree) = pad_native(pre, post, np.stack([bld, tree]), offset=off)
        if self.train:
            pre, post, bld, tree = augment(pre, post, bld, tree, rng, self.aug, self.geometric,
                                           (row["bld_valid"], row["tree_valid"]))
        valid = ~((pre == 0).all(-1) | (post == 0).all(-1))
        target = np.stack([bld, tree]).astype(np.float32) * valid
        cls_valid = np.array([row["bld_valid"], row["tree_valid"]], np.float32)
        return {
            "pre": torch.from_numpy(normalize(pre)),
            "post": torch.from_numpy(normalize(post)),
            "target": torch.from_numpy(target),
            "cls_valid": torch.from_numpy(cls_valid),
            "px_valid": torch.from_numpy(valid.astype(np.float32)),
            "presence": torch.from_numpy((target.reshape(2, -1).max(1) > 0).astype(np.float32)),
            "id": row["id"],
        }
