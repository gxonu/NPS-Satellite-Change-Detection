"""분할 확률맵 -> 제출 폴리곤.

우승 제출(submission_y_sam3_post_roof_f10_20261002) 코드설명서 5.6절 "초기 분할 후처리와 최종 폴리곤" 재구성.
  주 분할망 확률에 공통 유효영역 적용 -> presence·상위 40화소 평균으로 존재 판정 -> 화소 임계값 이진화
  -> 열기·닫기(3x3) -> 작은 8연결 성분 제거 -> 내부 구멍 채우기 -> 공통 유효영역 재적용
  -> 행별 런 사각형 Shapely 합집합 -> 위상 보존 단순화 -> 소수 둘째 자리.

[원문 그대로] 표의 임계값 7종, 처리 순서, 화소 좌표 규약, cell_mask.
[추정] presence 와 상위 40 평균은 둘 다 하한을 넘어야 양성(AND). "전체 마스크 최소 면적" 은 후처리 뒤 화소 수 기준.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

H = W = 256
EIGHT = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class PostCfg:
    presence_min: float      # presence 확률 하한
    top40_min: float         # 상위 40화소 평균 확률 하한
    pixel_thr: float         # 화소 확률 임계값
    min_component: int       # 8연결 성분 최소 면적(px)
    min_total: int           # 전체 마스크 최소 면적(px)
    open_k: int = 3
    close_k: int = 3
    simplify: float = 0.6
    ndigits: int = 2
    topk: int = 40


# 코드설명서 5.6절 표 (증축 / 벌목)
POST_BUILDING = PostCfg(presence_min=0.45, top40_min=0.525, pixel_thr=0.50, min_component=24, min_total=20)
POST_TREE = PostCfg(presence_min=0.05, top40_min=0.90, pixel_thr=0.70, min_component=40, min_total=80)
POST = {"new_building": POST_BUILDING, "tree_removal": POST_TREE}


def common_valid(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    """두 시점 중 하나라도 (0,0,0) 인 화소는 무영상 -> 제외 (코드설명서 1절)."""
    return ~((pre == 0).all(-1) | (post == 0).all(-1))


def topk_mean(prob: np.ndarray, k: int = 40) -> float:
    flat = np.asarray(prob, np.float32).ravel()
    k = min(k, flat.size)
    return float(np.partition(flat, flat.size - k)[flat.size - k:].mean())


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    lab, n = ndi.label(mask, structure=EIGHT)
    if n == 0 or min_area <= 1:
        return mask
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= min_area
    keep[0] = False
    return keep[lab]


def clean_mask(prob: np.ndarray, valid: np.ndarray, cfg: PostCfg) -> np.ndarray:
    m = prob >= cfg.pixel_thr
    if cfg.open_k > 1:
        m = ndi.binary_opening(m, structure=np.ones((cfg.open_k, cfg.open_k), bool))
    if cfg.close_k > 1:
        m = ndi.binary_closing(m, structure=np.ones((cfg.close_k, cfg.close_k), bool))
    m = remove_small(m, cfg.min_component)
    m = ndi.binary_fill_holes(m)
    return m & valid


def postprocess_class(prob: np.ndarray, presence: float | None, valid: np.ndarray, cfg: PostCfg) -> np.ndarray:
    """한 클래스의 확률맵(H,W)·presence 확률 -> 최종 이진 마스크."""
    prob = np.asarray(prob, np.float32) * valid
    empty = np.zeros(prob.shape, bool)
    if presence is not None and presence < cfg.presence_min:
        return empty
    if topk_mean(prob, cfg.topk) < cfg.top40_min:
        return empty
    m = clean_mask(prob, valid, cfg)
    if m.sum() < cfg.min_total:
        return empty
    return m


def mask_to_polygons(mask: np.ndarray, simplify: float = 0.6, ndigits: int = 2,
                     min_part_area: float = 0.0, min_total_area: float = 20.0) -> list:
    """이진 마스크 -> 폴리곤 목록(구멍 없음). 공식 베이스라인 노트북의 mask_to_polygons 와 같은 방식.

    행 단위 런을 화소 경계 사각형으로 만들어 합집합. 화소 (r,c) = [c,c+1] x [r,r+1].
    """
    m = np.asarray(mask, dtype=bool)
    boxes = []
    for r in np.flatnonzero(m.any(axis=1)):
        pad = np.concatenate(([0], m[r].astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(pad))
        for s, e in zip(edges[::2], edges[1::2]):
            boxes.append(box(float(s), float(r), float(e), float(r + 1)))
    if not boxes:
        return []
    g = unary_union(boxes)
    parts = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
    parts = [p for p in parts if isinstance(p, Polygon) and p.area >= min_part_area]
    if not parts or sum(p.area for p in parts) < min_total_area:
        return []
    out = []
    for p in parts:
        if simplify > 0:
            p = p.simplify(simplify, preserve_topology=True)
        if p.is_empty or p.area <= 0:
            continue
        out.append([[round(float(x), ndigits), round(float(y), ndigits)] for x, y in list(p.exterior.coords)[:-1]])
    return out


def polygons_to_cell(polys: list) -> str:
    return json.dumps(polys, separators=(",", ":")) if polys else ""


def mask_to_cell(mask: np.ndarray, cfg: PostCfg | None = None, **kw) -> str:
    if cfg is not None:
        kw.setdefault("simplify", cfg.simplify)
        kw.setdefault("ndigits", cfg.ndigits)
    return polygons_to_cell(mask_to_polygons(mask, **kw))


def cell_mask(cell: str | None) -> np.ndarray:
    """코드설명서 5.6절 코드 그대로: 폴리곤 셀 -> 256x256 bool (PIL, 좌표 반올림)."""
    from PIL import Image, ImageDraw
    image = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(image)
    for polygon in json.loads(cell or "[]"):
        points = [(int(np.clip(round(float(x)), 0, 255)), int(np.clip(round(float(y)), 0, 255))) for x, y in polygon]
        if len(points) >= 3:
            draw.polygon(points, fill=1)
    return np.asarray(image).astype(bool)
