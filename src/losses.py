"""분할 손실: BCE + Dice + presence + boundary, 공간·클래스 유효영역 마스킹.

근거: 코드설명서 6.1절 "기본 두 모델의 학습 설정에는 BCE·Dice·presence·boundary 손실 가중치가 각각 1.0·1.0·0.5·0.2",
"ResNet 및 DINOv2 후속 학습은 공간·클래스 유효영역을 반영한 BCE와 Dice에 presence 손실", "벌목 특화 모델은 벌목 분할
손실과 0.8 가중치의 presence 손실". DATASET_BUILD_v4.md: bld_valid / tree_valid 마스킹 필수.

[원문 그대로] 네 항과 가중치, 유효영역 마스킹, 벌목 특화의 presence 0.8.
[추정] Dice 는 클래스별로 배치 전체를 합쳐 계산, boundary 항은 정답 경계 띠(3x3 팽창-침식)에서의 BCE,
       ResNet/DINOv2 의 presence 가중치 0.5.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class LossCfg:
    bce: float = 1.0
    dice: float = 1.0
    presence: float = 0.5
    boundary: float = 0.2
    class_mask: tuple = (1.0, 1.0)   # 학습할 클래스 (벌목 특화 = (0, 1))


LOSS_PRESETS = {
    "base": LossCfg(1.0, 1.0, 0.5, 0.2),               # m0, m1
    "followup": LossCfg(1.0, 1.0, 0.5, 0.0),           # m3, m4
    "tree": LossCfg(1.0, 1.0, 0.8, 0.0, (0.0, 1.0)),   # m2
}


def boundary_band(target: torch.Tensor) -> torch.Tensor:
    dil = F.max_pool2d(target, 3, 1, 1)
    ero = -F.max_pool2d(-target, 3, 1, 1)
    return (dil - ero).clamp(0, 1)


def change_loss(logits, pres_logits, batch, cfg: LossCfg):
    """logits (B,C,H,W), pres_logits (B,C), batch: target(B,C,H,W) cls_valid(B,C) px_valid(B,H,W) presence(B,C)."""
    t = batch["target"]
    cm = torch.as_tensor(cfg.class_mask, device=t.device, dtype=t.dtype)
    cv = batch["cls_valid"] * cm                                  # (B,C)
    w = batch["px_valid"][:, None] * cv[:, :, None, None]         # (B,C,H,W)
    logits = logits.float()
    out = {}
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    out["bce"] = (bce * w).sum() / w.sum().clamp_min(1.0)
    p = torch.sigmoid(logits) * w
    inter = (p * t).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + (t * w).sum((0, 2, 3))
    has = (cv.sum(0) > 0).float()
    dice = 1 - (2 * inter + 1.0) / (den + 1.0)
    out["dice"] = (dice * has).sum() / has.sum().clamp_min(1.0)
    pb = F.binary_cross_entropy_with_logits(pres_logits.float(), batch["presence"], reduction="none")
    out["presence"] = (pb * cv).sum() / cv.sum().clamp_min(1.0)
    if cfg.boundary > 0:
        band = boundary_band(t) * w
        out["boundary"] = (bce * band).sum() / band.sum().clamp_min(1.0)
    else:
        out["boundary"] = logits.new_zeros(())
    out["loss"] = cfg.bce * out["bce"] + cfg.dice * out["dice"] + cfg.presence * out["presence"] + cfg.boundary * out["boundary"]
    return out
