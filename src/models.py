"""변화탐지 모델·TTA·앙상블·후보 분류기.

근거: 코드설명서 5.2(구조·역할), 5.3(TTA·앙상블), 5.4(ROI 분류기), 5.5(SAM3 특징 분류기), 19~21쪽 코드.

[원문 그대로] TemporalFusion, ConvBNAct, vector, Head, pool_features, combine_scores, 앙상블 식, D4 TTA(최댓값),
              벌목 384 입력 추가, ROI ResNet18(6ch, 512->1), DINOv2 ViT-S/14 252 입력·2·5·8·11 블록·3x3 대응·12ch 세부 분기.
              사전학습 가중치 태그(코드설명서 2절 라이선스 표): tf_efficientnetv2_s.in21k_ft_in1k(Apache-2.0),
              convnext_tiny.fb_in22k_ft_in1k(Apache-2.0), resnet18.tv_in1k(BSD-3), DINOv2 ViT-S/14(Apache-2.0).
[추정] 디코더 채널·깊이, presence head 형태(avg+max pool -> Linear), DINOv2 대응 softmax 온도 0.1·투영 차원 256.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


# 받아 둔 timm 가중치 폴더. 다른 서버에서는 NPS_TIMM_DIR 로 바꾼다.
TIMM_DIR = Path(os.environ.get("NPS_TIMM_DIR", Path(__file__).resolve().parents[1] / "weights/timm"))


def create_timm(name: str, pretrained: bool = False, **kw):
    """pretrained=True 면 로컬 파일만 읽는다(네트워크·공용 HF 토큰을 쓰지 않음)."""
    import timm
    if pretrained:
        f = TIMM_DIR / name / "model.safetensors"
        if not f.exists():
            raise FileNotFoundError(f"사전학습 가중치 없음: {f} (NPS_TIMM_DIR 확인)")
        kw["pretrained_cfg_overlay"] = dict(file=str(f))
    return timm.create_model(name, pretrained=pretrained, **kw)


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TemporalFusion(nn.Module):
    """코드설명서 19쪽 그대로: 채널 절반 교환 후 [f1, f2, |f1-f2|, f1*f2] -> 1x1 -> 3x3."""

    def __init__(self, c, cout, exchange=True):
        super().__init__()
        self.exchange = exchange
        self.proj = nn.Sequential(nn.Conv2d(4 * c, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                  ConvBNAct(cout, cout))

    def forward(self, f1, f2):
        if self.exchange:
            c = f1.shape[1] // 2
            f1, f2 = torch.cat([f1[:, :c], f2[:, c:]], 1), torch.cat([f2[:, :c], f1[:, c:]], 1)
        # ConvNeXt 특징은 곱 f1*f2 가 fp16 범위(65,504)를 넘어 NaN 이 된다 -> 이 층만 fp32
        with torch.autocast(f1.device.type, enabled=False):
            f1, f2 = f1.float(), f2.float()
            return self.proj(torch.cat([f1, f2, (f1 - f2).abs(), f1 * f2], 1))


class PresenceHead(nn.Module):
    def __init__(self, c, classes):
        super().__init__()
        self.fc = nn.Linear(2 * c, classes)

    def forward(self, x):
        return self.fc(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))


class SiameseUNet(nn.Module):
    """가중치 공유 인코더(전·후를 배치로 묶어 통과) + 단계별 TemporalFusion + skip 디코더 + presence head."""

    def __init__(self, backbone: str, classes: int = 2, pretrained: bool = False, max_ch: int = 256, min_ch: int = 32):
        super().__init__()
        self.encoder = create_timm(backbone, features_only=True, pretrained=pretrained)
        chs = self.encoder.feature_info.channels()
        fch = [min(c, max_ch) for c in chs]
        self.fuse = nn.ModuleList(TemporalFusion(c, f) for c, f in zip(chs, fch))
        self.dec = nn.ModuleList()
        prev = fch[-1]
        for i in range(len(chs) - 2, -1, -1):
            out = max(fch[i], min_ch)
            self.dec.append(nn.Sequential(ConvBNAct(prev + fch[i], out), ConvBNAct(out, out)))
            prev = out
        self.seg = nn.Sequential(ConvBNAct(prev, min_ch), nn.Conv2d(min_ch, classes, 1))
        self.presence = PresenceHead(fch[-1], classes)

    def encoder_parameters(self):
        return self.encoder.parameters()

    def forward(self, pre, post):
        b = pre.shape[0]
        feats = self.encoder(torch.cat([pre, post], 0))
        fused = [m(f[:b], f[b:]) for m, f in zip(self.fuse, feats)]
        x = fused[-1]
        for blk, skip in zip(self.dec, reversed(fused[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, skip], 1))
        logits = F.interpolate(self.seg(x), size=pre.shape[-2:], mode="bilinear", align_corners=False)
        return logits, self.presence(fused[-1])


class DinoChange(nn.Module):
    """m4: 동결 DINOv2 ViT-S/14(252 입력, 2·5·8·11 블록) + 후 기준 전 3x3 이웃 softmax 대응 + 12ch 세부 분기."""

    def __init__(self, classes: int = 2, pretrained: bool = False, blocks=(2, 5, 8, 11), img: int = 252,
                 dim: int = 256, tau: float = 0.1):
        super().__init__()
        self.vit = create_timm("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained, img_size=img, num_classes=0)
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.blocks, self.img, self.tau = list(blocks), img, tau
        c = self.vit.embed_dim * len(self.blocks)
        self.proj = nn.Sequential(nn.Conv2d(c, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(ConvBNAct(4 * dim, dim), ConvBNAct(dim, dim))
        self.up = nn.ModuleList([ConvBNAct(dim, 128), ConvBNAct(128, 64), ConvBNAct(64, 32)])
        self.detail = nn.Sequential(ConvBNAct(12, 32), ConvBNAct(32, 32))
        self.head = nn.Sequential(ConvBNAct(64, 32), nn.Conv2d(32, classes, 1))
        self.presence = PresenceHead(dim, classes)

    def encoder_parameters(self):
        return iter(())

    def train(self, mode=True):
        super().train(mode)
        self.vit.eval()
        return self

    def _feat(self, x):
        x = F.interpolate(x, size=(self.img, self.img), mode="bilinear", align_corners=False)
        with torch.no_grad():
            outs = self.vit.forward_intermediates(x, indices=self.blocks, output_fmt="NCHW", intermediates_only=True)
        return self.proj(torch.cat(outs, 1))

    def _correspond(self, fpre, fpost):
        b, c, h, w = fpre.shape
        cand = F.unfold(fpre, 3, padding=1).reshape(b, c, 9, h, w)
        sim = (F.normalize(cand, dim=1) * F.normalize(fpost, dim=1).unsqueeze(2)).sum(1)
        wgt = torch.softmax(sim / self.tau, dim=1)
        return (cand * wgt.unsqueeze(1)).sum(2)

    def forward(self, pre, post):
        b = pre.shape[0]
        f = self._feat(torch.cat([pre, post], 0))
        fpre, fpost = f[:b], f[b:]
        matched = self._correspond(fpre, fpost)
        x = self.fuse(torch.cat([fpre, fpost, (matched - fpost).abs(), matched * fpost], 1))
        pres = self.presence(x)
        for blk in self.up:
            x = blk(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        x = F.interpolate(x, size=pre.shape[-2:], mode="bilinear", align_corners=False)
        d = self.detail(torch.cat([pre, post, (pre - post).abs(), pre * post], 1))
        return self.head(torch.cat([x, d], 1)), pres


class RoiClassifier(nn.Module):
    """5.4절: 첫 합성곱을 6채널로 확장한 ResNet18 + 512->1. 입력 6x80x80(crop_roi_pair)."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.net = create_timm("resnet18.tv_in1k", pretrained=pretrained, in_chans=6, num_classes=1)

    def forward(self, x):
        return self.net(x).flatten()


def interpolate_state_dicts(a: dict, b: dict, alpha: float = 0.5) -> dict:
    """ROI 분류기 '초기·적응 가중치 파라미터별 50:50 보간'."""
    return {k: (a[k].float() * (1 - alpha) + b[k].float() * alpha).to(a[k].dtype) if a[k].is_floating_point() else a[k]
            for k in a}


# ---------------------------------------------------------------- SAM3 특징 분류기 (코드설명서 19~21쪽 그대로)
def vector(a, b):
    return torch.cat([a, b, b - a, (b - a).abs()], -1) * a.shape[-1] ** .5


class Head(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(channels * 4, 128), nn.GELU(), nn.Dropout(.2),
                                 nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, pair):
        return self.net(vector(pair[:, 0], pair[:, 1])).flatten()


def pool_features(before, after, masks):
    before, after = [F.normalize(f.float(), dim=1) for f in (before, after)]
    h, w = before.shape[-2:]
    candidates = F.unfold(before, kernel_size=3, padding=1).reshape(1, before.shape[1], 9, h, w)
    similarity = (candidates * after.unsqueeze(2)).sum(1)
    index = similarity.argmax(1).unsqueeze(1).unsqueeze(2).expand(-1, before.shape[1], 1, -1, -1)
    matched = candidates.gather(2, index).squeeze(2)
    weights = F.interpolate(masks[:, None].float(), size=(h, w), mode="area")[:, 0]
    sums = weights.sum((1, 2))
    assert torch.all(sums > 0), "Empty feature support"
    weights = weights / sums[:, None, None]

    def pool(f):
        return F.normalize(torch.einsum("nhw,chw->nc", weights, f[0]), dim=1)

    post = pool(after)
    return torch.stack([torch.stack([pool(before), post], 1), torch.stack([pool(matched), post], 1)], 1)


def combine_scores(scores):
    """두 분류기 그룹 x 두 seed: 그룹 안은 평균, 그룹 사이는 최솟값."""
    assert scores.shape[0] == 4
    return scores.reshape(2, 2, scores.shape[1]).mean(1).amin(0)


def head_loss(head: Head, fwd_pair, labels, same_pair, rev_pair_pos):
    """6.2절: BCE(정방향, 라벨) + 0.5 BCE(동일 시점, 0) + 0.5 BCE(양성의 역방향, 0)."""
    bce = F.binary_cross_entropy_with_logits
    loss = bce(head(fwd_pair), labels.float())
    s = head(same_pair)
    loss = loss + 0.5 * bce(s, torch.zeros_like(s))
    if rev_pair_pos is not None and len(rev_pair_pos):
        r = head(rev_pair_pos)
        loss = loss + 0.5 * bce(r, torch.zeros_like(r))
    return loss


# ---------------------------------------------------------------- 추론·TTA·앙상블
def _fwd(x, k, flip):
    x = torch.rot90(x, k, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if flip else x


def _inv(x, k, flip):
    if flip:
        x = torch.flip(x, dims=(3,))
    return torch.rot90(x, -k, dims=(2, 3))


@torch.no_grad()
def infer(model, pre, post, tta: bool = False, size: int | None = None):
    """확률(B,C,H,W)·presence 확률(B,C). tta=True 면 회전 4 x 좌우반전 2 = 8종의 최댓값(5.3절).
    size 를 주면 그 크기로 키워 추론하고 원래 크기로 되돌린다(벌목 384 추론)."""
    h, w = pre.shape[-2:]
    if size and size != h:
        pre = F.interpolate(pre, size=(size, size), mode="bilinear", align_corners=False)
        post = F.interpolate(post, size=(size, size), mode="bilinear", align_corners=False)
    best_p = best_c = None
    for k in (range(4) if tta else [0]):
        for flip in ((False, True) if tta else (False,)):
            logits, pres = model(_fwd(pre, k, flip), _fwd(post, k, flip))
            p = _inv(torch.sigmoid(logits.float()), k, flip)
            c = torch.sigmoid(pres.float())
            best_p = p if best_p is None else torch.maximum(best_p, p)
            best_c = c if best_c is None else torch.maximum(best_c, c)
    if best_p.shape[-2:] != (h, w):
        best_p = F.interpolate(best_p, size=(h, w), mode="bilinear", align_corners=False)
    return best_p, best_c


def ensemble_building(b: dict):
    """5.3절: 0.75 x (0.75 x max(0.75 b0 + 0.25 b5, b1) + 0.25 b3) + 0.25 b4  (괄호 짝은 가중치 합 1 이 되도록 해석).
    확률맵과 presence 확률 모두에 같은 식."""
    mx = torch.maximum if torch.is_tensor(b[0]) else __import__("numpy").maximum
    return 0.75 * (0.75 * mx(0.75 * b[0] + 0.25 * b[5], b[1]) + 0.25 * b[3]) + 0.25 * b[4]


def ensemble_tree(m1_256, m2_256, m1_384):
    mx = torch.maximum if torch.is_tensor(m1_256) else __import__("numpy").maximum
    return mx(mx(m1_256, m2_256), m1_384)


# ---------------------------------------------------------------- 모델 목록 (5.2절 표)
ZOO = {
    "m0": dict(arch="siamese", backbone="tf_efficientnetv2_s.in21k_ft_in1k", role="증축 기본"),
    "m1": dict(arch="siamese", backbone="convnext_tiny.fb_in22k_ft_in1k", role="증축·벌목 기본"),
    "m2": dict(arch="siamese", backbone="convnext_tiny.fb_in22k_ft_in1k", role="벌목 특화 (m1 에서 추가 학습)"),
    "m3": dict(arch="siamese", backbone="resnet18.tv_in1k", role="증축 보완"),
    "m4": dict(arch="dino", backbone="vit_small_patch14_dinov2.lvd142m", role="증축 보완 (인코더 동결)"),
    "m5": dict(arch="siamese", backbone="tf_efficientnetv2_s.in21k_ft_in1k", role="증축 (m0 에서 b-FLAIR 적응)"),
}


def build_model(name: str, pretrained: bool = False, classes: int = 2):
    cfg = ZOO[name] if name in ZOO else dict(arch="siamese", backbone=name)
    if cfg["arch"] == "dino":
        return DinoChange(classes=classes, pretrained=pretrained)
    return SiameseUNet(cfg["backbone"], classes=classes, pretrained=pretrained)
