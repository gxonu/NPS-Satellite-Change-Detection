#!/usr/bin/env python
"""로컬 채점기 — 2026 국립공원 위성 모니터링 AI 챌린지 주제3 공식 산식 재현.

근거: docs/official/intro_9306_20260928.txt 66-79행(산식), data_9306_20260928.txt 98-125행(결과 파일 규칙).

  클래스 점수 = 0.5 x F1 + 0.5 x 형상 점수,  최종 = 증축·벌목 클래스 점수 평균
  F1   : 쌍 단위 존재 판정의 macro F1 (양성 F1, 음성 F1 평균).
         정답 폴리곤이 있으면 양성, 예측 합집합 면적(패치로 clip 후)이 20px 이상이면 양성 예측.
  형상 : 정답 양성 쌍마다 P = |pred ∩ dil1(gt)| / |pred|, R = |gt ∩ dil1(pred)| / |gt|, 조화평균.
         분모는 정답 양성 쌍 전체, 양성 예측이 아닌 쌍은 0점.
         dil1 = 바깥으로 1px buffer, 모서리 뾰족하게 연장(mitre). 축 정렬 도형에서는 3x3 팽창과 같다.

공식 문서에 없는 세부(추정): mitre_limit = 5.0(shapely 기본), 정답 쪽에는 20px 규칙을 적용하지 않음,
분모가 0인 F1(예: 정답·예측 양성이 모두 없음)은 1.0.

사용:
  python scripts/score.py --pred pred.csv --gt valset_v4.zip::evalv4_meta_only/gt.csv \
      --gt valset_v4.zip::evalv4_meta_only/gt_p40.csv [--json out.json]
  python scripts/score.py --selftest
  경로에 "<zip>::<member>" 를 쓰면 zip 안의 파일을 바로 읽는다.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import zipfile
from pathlib import Path

from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

CLASSES = ("new_building", "tree_removal")
PATCH = box(0.0, 0.0, 256.0, 256.0)
MIN_POS_AREA = 20.0
MAX_VERTS_CELL = 262_144
MAX_VERTS_FILE = 5_000_000
MITRE_LIMIT = 5.0
SIZE_BINS = ((20, 50), (50, 100), (100, 300), (300, 1000), (1000, math.inf))


class SubmissionError(ValueError):
    """공식 규칙상 '제출 전체 채점 실패' 에 해당하는 오류."""


# ---------------------------------------------------------------- 입출력
def read_text(spec: str | Path) -> str:
    """일반 경로 또는 '<archive.zip>::<member>' 를 읽어 문자열로 돌려준다."""
    spec = str(spec)
    if "::" in spec:
        arc, member = spec.split("::", 1)
        with zipfile.ZipFile(arc) as z:
            return z.read(member).decode("utf-8-sig")
    return Path(spec).read_text(encoding="utf-8-sig")


def read_rows(spec: str | Path) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(read_text(spec))))
    return rows


# ---------------------------------------------------------------- 셀 파싱
def _reject_const(c):
    raise SubmissionError(f"숫자가 아닌 좌표 {c}")


def parse_cell(cell: str | None, where: str = "") -> list[list[tuple[float, float]]]:
    """셀 하나(JSON 폴리곤 목록 문자열) -> 점 목록들. 빈 칸·[] 은 빈 목록. 규칙 위반은 SubmissionError."""
    s = (cell or "").strip()
    if not s:
        return []
    try:
        obj = json.loads(s, parse_constant=_reject_const)
    except SubmissionError as e:
        raise SubmissionError(f"{where}: {e}") from None
    except ValueError as e:
        raise SubmissionError(f"{where}: JSON 으로 읽을 수 없음 ({e})") from None
    if not isinstance(obj, list):
        raise SubmissionError(f"{where}: 폴리곤 목록(JSON 배열)이 아님")
    polys = []
    for poly in obj:
        if not isinstance(poly, list):
            raise SubmissionError(f"{where}: 폴리곤이 점 목록이 아님")
        pts = []
        for pt in poly:
            if not (isinstance(pt, list) and len(pt) == 2):
                raise SubmissionError(f"{where}: 점이 [x, y] 가 아님 (배열 깊이 오류)")
            for v in pt:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise SubmissionError(f"{where}: 숫자가 아닌 좌표 {v!r}")
            pts.append((float(pt[0]), float(pt[1])))
        polys.append(pts)
    return polys


def _polygonal(g):
    """make_valid 결과 등에서 면 성분만 남긴다."""
    if g.is_empty:
        return g
    if isinstance(g, (Polygon, MultiPolygon)):
        return g
    parts = [p for p in getattr(g, "geoms", []) if isinstance(p, (Polygon, MultiPolygon))]
    return unary_union(parts) if parts else Polygon()


def to_geometry(polys, min_area: float = 0.0):
    """점 목록들 -> 패치로 clip 한 합집합 도형. 면적 < min_area 이면 None(빈 예측)."""
    parts = []
    for pts in polys:
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts = pts[:-1]
        if len(pts) < 3:
            continue
        p = Polygon(pts)
        if not p.is_valid:
            p = _polygonal(make_valid(p))
        if p.is_empty or p.area <= 0:
            continue
        p = _polygonal(p.intersection(PATCH))
        if not p.is_empty and p.area > 0:
            parts.append(p)
    if not parts:
        return None
    g = _polygonal(unary_union(parts))
    if g.is_empty or g.area < max(min_area, 1e-12):
        return None
    return g


# ---------------------------------------------------------------- 검증
def load_prediction(spec, valid_ids: set[str]) -> dict[str, dict]:
    """결과 CSV 를 공식 규칙으로 검증하고 {id: {cls: geometry|None}} 를 돌려준다."""
    text = read_text(spec)
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise SubmissionError("빈 파일") from None
    header = [h.strip() for h in header]
    for col in ("id",) + CLASSES:
        if col not in header:
            raise SubmissionError(f"헤더에 '{col}' 열이 없음: {header}")
    idx = {c: header.index(c) for c in ("id",) + CLASSES}
    out, total_verts = {}, 0
    for lineno, row in enumerate(reader, start=2):
        if not row or all(not c.strip() for c in row):
            continue
        row = row + [""] * (len(header) - len(row))
        pid = row[idx["id"]].strip()
        if pid not in valid_ids:
            raise SubmissionError(f"{lineno}행: 목록에 없는 id '{pid}'")
        if pid in out:
            raise SubmissionError(f"{lineno}행: 중복 id '{pid}'")
        rec = {}
        for c in CLASSES:
            polys = parse_cell(row[idx[c]], f"{lineno}행 {pid}/{c}")
            nv = sum(len(p) for p in polys)
            if nv > MAX_VERTS_CELL:
                raise SubmissionError(f"{lineno}행 {pid}/{c}: 정점 {nv} > {MAX_VERTS_CELL}")
            total_verts += nv
            rec[c] = to_geometry(polys, MIN_POS_AREA)
        out[pid] = rec
    if total_verts > MAX_VERTS_FILE:
        raise SubmissionError(f"파일 전체 정점 {total_verts} > {MAX_VERTS_FILE}")
    return out


def load_gt(spec) -> dict[str, dict]:
    rows = read_rows(spec)
    gt = {}
    for r in rows:
        gt[r["id"].strip()] = {c: to_geometry(parse_cell(r.get(c), f"gt {r['id']}/{c}"), 0.0) for c in CLASSES}
    return gt


# ---------------------------------------------------------------- 산식
def dil1(g):
    return g.buffer(1.0, join_style="mitre", mitre_limit=MITRE_LIMIT)


def shape_f(pred, gt) -> float:
    if pred is None or gt is None:
        return 0.0
    p = pred.intersection(dil1(gt)).area / pred.area
    r = gt.intersection(dil1(pred)).area / gt.area
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _f1(tp, fp, fn) -> float:
    den = 2 * tp + fp + fn
    return 1.0 if den == 0 else 2 * tp / den


def score(pred: dict[str, dict], gt: dict[str, dict]) -> dict:
    """pred/gt: {id: {cls: geometry|None}}. gt 의 id 만 채점한다(pred 에 없으면 빈 예측)."""
    res = {"n": len(gt), "classes": {}}
    for c in CLASSES:
        tp = fp = fn = tn = 0
        shapes, det_shapes = [], []
        bins = {f"{lo}-{hi}": [0, 0, 0.0] for lo, hi in SIZE_BINS}  # n, detected, shape_sum
        for pid, g in gt.items():
            t = g[c]
            p = pred.get(pid, {}).get(c)
            if t is not None and p is not None:
                tp += 1
            elif t is None and p is not None:
                fp += 1
            elif t is not None and p is None:
                fn += 1
            else:
                tn += 1
            if t is not None:
                f = shape_f(p, t)
                shapes.append(f)
                if p is not None:
                    det_shapes.append(f)
                for lo, hi in SIZE_BINS:
                    if lo <= t.area < hi or (lo == SIZE_BINS[0][0] and t.area < lo):
                        b = bins[f"{lo}-{hi}"]
                        b[0] += 1
                        b[1] += int(p is not None)
                        b[2] += f
                        break
        f1_pos, f1_neg = _f1(tp, fp, fn), _f1(tn, fn, fp)
        f1 = (f1_pos + f1_neg) / 2
        shape = sum(shapes) / len(shapes) if shapes else 0.0
        res["classes"][c] = {
            "score": 0.5 * f1 + 0.5 * shape,
            "f1": f1, "f1_pos": f1_pos, "f1_neg": f1_neg, "shape": shape,
            "shape_detected": sum(det_shapes) / len(det_shapes) if det_shapes else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall_by_size": {k: {"n": v[0], "recall": v[1] / v[0] if v[0] else None,
                                   "shape": v[2] / v[0] if v[0] else None} for k, v in bins.items()},
        }
    res["score"] = sum(res["classes"][c]["score"] for c in CLASSES) / len(CLASSES)
    return res


def format_report(name: str, r: dict) -> str:
    lines = [f"[{name}] n={r['n']}  SCORE {r['score']:.4f}"]
    for c in CLASSES:
        k = r["classes"][c]
        lines.append(
            f"  {c:13s} score {k['score']:.4f} | F1 {k['f1']:.4f} (pos {k['f1_pos']:.4f} neg {k['f1_neg']:.4f})"
            f" | shape {k['shape']:.4f} (detected {k['shape_detected']:.4f})"
            f" | tp {k['tp']} fp {k['fp']} fn {k['fn']} tn {k['tn']}")
        sz = "  ".join(f"{b}:{v['recall']:.2f}/{v['n']}" for b, v in k["recall_by_size"].items() if v["n"])
        if sz:
            lines.append(f"  {'':13s} recall by gt area(px²) {sz}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 자체 시험
def selftest() -> None:
    def rect(x0, y0, x1, y1):
        return json.dumps([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])

    # 1) 공식 예시 3행이 읽혀야 한다
    ex = 'id,new_building,tree_removal\nu0001,"[[[10,10],[30,10],[30,22],[10,22]]]",\n' \
         'u0002,,"[[[128.01,54.11],[153.99,69.11],[141.99,89.89],[116.01,74.89]]]"\nu0003,,\n'
    ids = {"u0001", "u0002", "u0003"}
    p = load_prediction_text(ex, ids)
    assert abs(p["u0001"]["new_building"].area - 240) < 1e-9 and p["u0001"]["tree_removal"] is None
    assert abs(p["u0002"]["tree_removal"].area - 720) < 0.5   # 30x24 회전 사각형
    # 2) 정답 = 예측 -> 1.0
    gt = {k: dict(v) for k, v in p.items()}
    assert abs(score(p, gt)["score"] - 1.0) < 1e-12
    # 3) 축 정렬 사각형을 1px 옮기면 형상 1.0, 2px 옮기면 1 미만
    g = {"a": {"new_building": to_geometry(parse_cell(rect(10, 10, 30, 22))), "tree_removal": None}}
    s1 = {"a": {"new_building": to_geometry(parse_cell(rect(11, 10, 31, 22)), 20), "tree_removal": None}}
    s2 = {"a": {"new_building": to_geometry(parse_cell(rect(12, 10, 32, 22)), 20), "tree_removal": None}}
    assert abs(score(s1, g)["classes"]["new_building"]["shape"] - 1.0) < 1e-12
    f2 = score(s2, g)["classes"]["new_building"]["shape"]
    assert abs(f2 - 228 / 240) < 1e-9, f2       # P = R = 19x12 / 20x12
    # 4) 20px 미만 예측은 빈 예측
    assert to_geometry(parse_cell(rect(0, 0, 4, 4)), MIN_POS_AREA) is None
    # 5) 패치 밖은 잘린다
    assert abs(to_geometry(parse_cell(rect(250, 250, 300, 300)), 20).area - 36) < 1e-9
    # 6) 모두 빈 예측의 값: F1_pos 0, F1_neg 2N/(2N+P), 형상 0
    gt6 = {"a": {"new_building": g["a"]["new_building"], "tree_removal": None}, "b": {c: None for c in CLASSES}}
    r6 = score({}, gt6)["classes"]["new_building"]
    assert r6["f1_pos"] == 0 and abs(r6["f1_neg"] - 2 / 3) < 1e-12 and r6["shape"] == 0
    # 7) 채점 실패 조건
    bad = {
        "JSON": 'id,new_building,tree_removal\nu0001,"[[[1,2]",\n',
        "점 목록만": 'id,new_building,tree_removal\nu0001,"[[1,2],[3,4],[5,6]]",\n',
        "한 겹 더": 'id,new_building,tree_removal\nu0001,"[[[[1,2],[3,4],[5,6]]]]",\n',
        "객체": 'id,new_building,tree_removal\nu0001,"{""a"":1}",\n',
        "NaN": 'id,new_building,tree_removal\nu0001,"[[[NaN,2],[3,4],[5,6]]]",\n',
        "문자 좌표": 'id,new_building,tree_removal\nu0001,"[[[""1"",2],[3,4],[5,6]]]",\n',
        "목록 외 id": 'id,new_building,tree_removal\nzzz,,\n',
        "중복 id": 'id,new_building,tree_removal\nu0001,,\nu0001,,\n',
        "헤더": 'id,new_building\nu0001,\n',
    }
    for name, txt in bad.items():
        try:
            load_prediction_text(txt, ids)
        except SubmissionError:
            continue
        raise AssertionError(f"채점 실패여야 함: {name}")
    # 8) 점 3개 미만·면적 0 폴리곤은 무시(실패 아님), 자기교차는 복구
    ok = load_prediction_text('id,new_building,tree_removal\nu0001,"[[[1,2],[3,4]],[[0,0],[5,0],[10,0]]]",'
                              '"[[[0,0],[10,10],[10,0],[0,10]]]"\n', ids)
    assert ok["u0001"]["new_building"] is None
    assert ok["u0001"]["tree_removal"] is not None and abs(ok["u0001"]["tree_removal"].area - 50) < 1e-9
    print("selftest OK")


def load_prediction_text(text: str, valid_ids: set[str]):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write(text)
    try:
        return load_prediction(f.name, valid_ids)
    finally:
        Path(f.name).unlink(missing_ok=True)


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", help="결과 CSV (경로 또는 zip::member)")
    ap.add_argument("--gt", action="append", default=[], help="정답 CSV, 여러 번 주면 판별로 채점")
    ap.add_argument("--json", help="결과를 JSON 으로 저장할 경로")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    if not a.pred or not a.gt:
        ap.error("--pred 와 --gt 가 필요합니다")
    gts = {g: load_gt(g) for g in a.gt}
    all_ids = set().union(*(set(v) for v in gts.values()))
    try:
        pred = load_prediction(a.pred, all_ids)
    except SubmissionError as e:
        print(f"채점 실패(공식 규칙): {e}", file=sys.stderr)
        return 2
    results = {}
    for g, gt in gts.items():
        results[g] = score(pred, gt)
        print(format_report(Path(g.split("::")[-1]).name, results[g]))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"pred": str(a.pred), "results": results}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
