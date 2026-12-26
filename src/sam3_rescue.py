"""증축 보정: SAM3 지붕 보정·후보 추가 (코드설명서 5.4~5.5절).

[원문] 프롬프트 3종, 확률 결합식, 변화 확률 = 후 x (1 - 전), 모든 임계값·면적 조건, 마지막 단계(Sam3PostRoofConsensus) 흐름.
[추정] SAM3 호출부(concept_map 등은 설명서에 정의가 없음), 보조망과 SAM3 후보의 교차 순서, ROI 확률 함수의 형태.

SAM3 공식 코드 폴더를 NPS_SAM3_DIR (기본 weights/sam3) 에서 읽는다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from torch.nn import functional as F

from src.models import combine_scores, pool_features
from src.postprocess import EIGHT

EXT = Path(__file__).resolve().parents[1] / "weights"
SAM3_DIR = Path(os.environ.get("NPS_SAM3_DIR", EXT / "sam3"))
SAM3_CKPT = Path(os.environ.get("NPS_SAM3_CKPT", EXT / "sam3_weights/sam3.pt"))
PROMPTS = ("building", "roof", "house")


def combine_prompt(presence, semantic, masks, scores):
    """존재 확률 x max(의미 분할, max_instance(마스크 확률 x 인스턴스 분류 확률)). masks (Q,H,W), scores (Q,)."""
    inst = (masks * scores[:, None, None]).amax(0) if len(masks) else torch.zeros_like(semantic)
    return presence * torch.maximum(semantic, inst)


def components(mask, lo=1, hi=np.inf):
    lab, n = ndi.label(mask, structure=EIGHT)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    return [lab == i for i in range(1, n + 1) if lo <= area[i] <= hi]


class Sam3Roof:
    def __init__(self, device="cuda", ckpt=SAM3_CKPT):
        sys.path.insert(0, str(SAM3_DIR))
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        model = build_sam3_image_model(bpe_path=str(SAM3_DIR / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"), device=device,
                                       checkpoint_path=str(ckpt), load_from_HF=False)
        self.device, self.model, self.processor = device, model, Sam3Processor(model, device=device)

    def _autocast(self):
        return torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16)

    @torch.inference_mode()
    def encode(self, rgb):
        """영상 하나 -> (건물 확률맵 HxW float32, 256채널 영상 특징). 영상 인코더는 한 번만 돈다."""
        h, w = rgb.shape[:2]
        up = lambda x: F.interpolate(x.float(), size=(h, w), mode="bilinear", align_corners=False)  # noqa: E731
        with self._autocast():
            state = self.processor.set_image(Image.fromarray(rgb))
            feat = state["backbone_out"]["vision_features"].float()
            maps = []
            for prompt in PROMPTS:
                self.processor.reset_all_prompts(state)
                state["backbone_out"].update(self.model.backbone.forward_text([prompt], device=self.device))
                out = self.model.forward_grounding(backbone_out=state["backbone_out"], find_input=self.processor.find_stage,
                                                   geometric_prompt=self.model._get_dummy_prompt(), find_target=None)
                maps.append(combine_prompt(out["presence_logit_dec"].float().sigmoid().reshape(-1)[0],
                                           up(out["semantic_seg"]).sigmoid()[0, 0],
                                           up(out["pred_masks"][0][:, None]).sigmoid()[:, 0],
                                           out["pred_logits"][0].float().sigmoid().reshape(-1)))
        return torch.stack(maps).amax(0).cpu().numpy(), feat


def change_map(pre_map, post_map):
    return post_map * (1 - pre_map)


def refine_existing(mask, change, post_map):
    """ROI 를 통과한 기존 후보: 성분 안 변화 확률 >=0.5 가 20px 이상이면 후 건물 확률 >=0.5 영역만 유지."""
    out = np.zeros_like(mask, bool)
    for c in components(mask):
        if (c & (change >= 0.5)).sum() >= 20:
            out |= c & (post_map >= 0.5)
    return out


def rescue_empty(change, valid, aux_pre, aux_post, roi_prob):
    """기존 후보가 없을 때: SAM3 변화 후보 ∩ 지붕 보조망 후보(5x5 팽창), ROI 확률 >=0.65. roi_prob(mask) -> float."""
    out = np.zeros_like(valid, bool)
    if ((change >= 0.15) & valid).sum() < 20:
        return out
    aux = (aux_post >= 0.8) & (ndi.maximum_filter(aux_pre, size=7) <= 0.15) & valid
    support = np.zeros_like(out)
    for c in components(aux, 20, 1000):
        support |= c
    support = ndi.binary_dilation(support, np.ones((5, 5), bool))
    for c in components((change >= 0.65) & valid, 20):
        c = c & support
        if c.any() and roi_prob(c) >= 0.65:
            out |= c
    return out


@torch.no_grad()
def add_consensus(existing, proposal_map, valid, feat_pre, feat_post, old_heads, new_heads=None, thr=0.65):
    """proposal_map >=0.65 후보(기존 7x7 주변 제외, 20~1,500px)를 특징 분류기 합의로 추가.
    변화 후보 단계: proposal_map = change, new_heads=None. 마지막 단계: proposal_map = post_map, new_heads = 2개."""
    out = np.zeros_like(valid, bool)
    cand = components((proposal_map >= thr) & valid & ~ndi.maximum_filter(existing, size=7), 20, 1500)
    if not cand:
        return out
    pair = pool_features(feat_pre, feat_post, torch.as_tensor(np.stack(cand), device=feat_pre.device))[:, 1]
    s = combine_scores(torch.stack([h(pair).sigmoid() for h in old_heads]))
    if new_heads is not None:
        s = torch.minimum(s, torch.stack([h(pair).sigmoid() for h in new_heads]).mean(0))
    for c, ok in zip(cand, (s >= thr).cpu().numpy()):
        if ok:
            out |= c
    return out
