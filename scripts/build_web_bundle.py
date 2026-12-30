from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from adaptive_raid_predictor import (
    AdaptiveRaidPredictor,
    RaidSeasonData as PredictorSeasonData,
    SegmentCurve,
    SegmentMeta as PredictorSegmentMeta,
    TierMeta as PredictorTierMeta,
)
from raid_data_pipeline import RaidSeasonData as PipelineSeasonData, load_master_dataset

BUNDLE_VERSION = "2.0.0"
KST = timezone(timedelta(hours=9))


# =============================================================================
# 1. SciPy PCHIP 다항식 계수 직렬화 유틸리티
# =============================================================================
def serialize_pchip_ppoly(pchip: PchipInterpolator) -> Dict[str, Any]:
    """
    SciPy PchipInterpolator의 구간 매듭(x)과 구간별 3차 계수([c3, c2, c1, c0]) 추출.
    구간 i (x[i] <= t <= x[i+1], dx = t - x[i])에서:
      P(t)  = ((c3*dx + c2)*dx + c1)*dx + c0
      P'(t) = (3*c3*dx + 2*c2)*dx + c1
    """
    return {
        "x": [float(v) for v in pchip.x],
        "c": [[float(coef) for coef in row] for row in pchip.c.T],
    }


def export_score_rank_curve(scores: np.ndarray, ranks: np.ndarray) -> Dict[str, Any]:
    """(score -> ln rank) 단조 감소 곡선을 JS 직독용 JSON 객체로 직렬화."""
    df = (
        pd.DataFrame({"score": scores, "rank": ranks})
        .groupby("score", as_index=False)["rank"]
        .max()
        .sort_values("score", ascending=True)
    )
    s = df["score"].to_numpy(dtype=float)
    r = np.minimum.accumulate(np.maximum(df["rank"].to_numpy(dtype=float), 1.0))
    log_r = np.log(r)

    if len(s) >= 2:
        pchip = PchipInterpolator(s, log_r, extrapolate=False)
        right_slope = min(float(pchip.derivative()(s[-1])), 0.0)
        ppoly = serialize_pchip_ppoly(pchip)
    else:
        right_slope = 0.0
        ppoly = {"x": [float(s[0])], "c": []}

    return {
        "min_score": float(s[0]),
        "max_score": float(s[-1]),
        "worst_rank": float(r[0]),
        "best_rank": float(r[-1]),
        "n_points": int(len(s)),
        "right_slope": float(right_slope),
        "x": ppoly["x"],
        "c": ppoly["c"],
    }


# =============================================================================
# 2. 모드별(TA / GA) 일차별 진행률 프로파일 학습 및 직렬화
# =============================================================================
def default_progress_knots(mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """과거 스냅샷이 부족할 때 사용하는 KR 기본 진행률 매듭값."""
    hours = np.array([0.0, 6.0, 12.0, 24.0, 48.0, 72.0, 96.0, 120.0])
    if mode == "GA":
        mults = np.array([1.00, 1.11, 1.20, 1.36, 1.72, 2.25, 3.05, 4.20])
        sigmas = np.array([0.00, 0.028, 0.048, 0.078, 0.130, 0.195, 0.270, 0.350])
    else:
        mults = np.array([1.00, 1.09, 1.16, 1.28, 1.55, 1.92, 2.42, 3.10])
        sigmas = np.array([0.00, 0.025, 0.042, 0.068, 0.115, 0.165, 0.220, 0.285])
    return hours, np.log(mults), sigmas


def _default_banded_knots(mode: str) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    h_def, m_def, s_def = default_progress_knots(mode)
    if mode == "TA":
        h = np.array([0.0, 1.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0, 96.0], dtype=float)
        m_top = np.array([0.0, 0.012, 0.038, 0.077, 0.120, 0.157, 0.361, 0.774, 1.143], dtype=float)
        s_top = np.array([0.0, 0.041, 0.039, 0.044, 0.053, 0.046, 0.083, 0.109, 0.259], dtype=float)
        m_plat = np.array([0.0, 0.008, 0.030, 0.061, 0.098, 0.117, 0.212, 0.313, 0.454], dtype=float)
        s_plat = np.array([0.0, 0.025, 0.025, 0.025, 0.025, 0.028, 0.132, 0.058, 0.138], dtype=float)
        return {"top": (h, m_top, s_top), "plat": (h, m_plat, s_plat)}
    return {"top": (h_def, m_def, s_def), "plat": (h_def, m_def, s_def)}


def _interp_full_kr_rank(kr_df: pd.DataFrame, score: float) -> Optional[float]:
    df = kr_df.sort_values("rank", ascending=True)
    ranks = df["rank"].to_numpy(dtype=float)
    scores = df["score"].to_numpy(dtype=float)
    if len(scores) < 2:
        return None
    if score >= scores[0]:
        return float(ranks[0])
    if score <= scores[-1]:
        return float(ranks[-1])
    return float(np.interp(score, scores[::-1], ranks[::-1]))


def fit_and_export_progress_profile(
    mode: str,
    snapshots_df: pd.DataFrame,
    finished_seasons: List[PipelineSeasonData],
    min_distinct_hours: int = 3,
) -> Dict[str, Any]:
    """Banded (Top <=3k vs Plat 3k~20k) progress PCHIP profile with season-level aggregation."""
    hours_grid = [1.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0, 96.0, 120.0, 144.0]
    defaults = _default_banded_knots(mode)

    obs: List[Dict[str, Any]] = []
    if not snapshots_df.empty:
        mode_snaps = snapshots_df[snapshots_df["mode"] == mode]
        season_map = {s.season_id: s for s in finished_seasons if s.mode == mode and s.kr_df is not None}
        for r in mode_snaps.itertuples(index=False):
            sid = int(r.season_id)
            if sid not in season_map:
                continue
            lr = float(r.live_rank)
            sc = float(r.score)
            if lr < 100.0 or lr > 20000.0:
                continue
            fr = _interp_full_kr_rank(season_map[sid].kr_df, sc)
            if fr is None or fr < 100.0:
                continue
            ratio = lr / fr
            if 0.02 <= ratio <= 1.15:
                obs.append(
                    {
                        "season_id": sid,
                        "hours_left": float(r.hours_left),
                        "live_rank": lr,
                        "log_mult": float(np.log(fr / lr)),
                    }
                )

    def fit_one_band(band_name: str, lo_r: float, hi_r: float) -> Dict[str, Any]:
        h_knots: List[float] = []
        m_knots: List[float] = []
        s_knots: List[float] = []

        for target_h in hours_grid:
            eff_tol = min(1.5, max(0.45, target_h * 0.25))
            by_season: Dict[int, List[float]] = {}
            for o in obs:
                if abs(o["hours_left"] - target_h) <= eff_tol and lo_r <= o["live_rank"] <= hi_r:
                    by_season.setdefault(o["season_id"], []).append(o["log_mult"])
            if not by_season:
                continue
            season_meds = [float(np.median(v)) for v in by_season.values()]
            med_lm = max(0.0, float(np.median(season_meds)))
            std_lm = float(np.std(season_meds, ddof=1)) if len(season_meds) >= 2 else 0.15
            std_lm = max(std_lm, 0.025)
            h_knots.append(target_h)
            m_knots.append(med_lm)
            s_knots.append(std_lm)

        if len(h_knots) >= min_distinct_hours:
            h_arr = np.asarray([0.0] + h_knots, dtype=float)
            m_arr = np.maximum.accumulate(np.asarray([0.0] + m_knots, dtype=float))
            s_arr = np.asarray([0.0] + s_knots, dtype=float)
            src_tag = "fitted_from_snapshots"
        else:
            h_arr, m_arr, s_arr = defaults[band_name]
            src_tag = "default_profile"

        mu_p = PchipInterpolator(h_arr, m_arr, extrapolate=False)
        sig_p = PchipInterpolator(h_arr, s_arr, extrapolate=False)
        return {
            "source": src_tag,
            "max_hours": float(h_arr[-1]),
            "mu_pchip": serialize_pchip_ppoly(mu_p),
            "sigma_pchip": serialize_pchip_ppoly(sig_p),
        }

    top_band = fit_one_band("top", 100.0, 3000.0)
    plat_band = fit_one_band("plat", 3001.0, 20000.0)

    return {
        "source": plat_band["source"],
        "max_hours": plat_band["max_hours"],
        "rank_slope": 0.0,
        "mu_pchip": plat_band["mu_pchip"],
        "sigma_pchip": plat_band["sigma_pchip"],
        "bands": {
            "top_max_rank": 3000,
            "top": top_band,
            "plat": plat_band,
        },
    }


# =============================================================================
# 3. 파이프라인 데이터 -> 예측기 어댑터 & 시즌 번들 컴파일
# =============================================================================
def to_predictor_season(s: PipelineSeasonData) -> PredictorSeasonData:
    return PredictorSeasonData(
        season_id=s.season_id,
        mode=s.mode,
        boss_name=s.boss_name,
        armor_signature=s.armor_signature,
        terrain=s.terrain,
        tier_meta={
            k: PredictorTierMeta(v.floor_score, v.score_per_sec, v.max_score)
            for k, v in s.tier_meta.items()
        },
        segment_meta={
            k: PredictorSegmentMeta(v.segment_key, dict(v.tier_counts), v.floor_score)
            for k, v in s.segment_meta.items()
        },
        jp_df=s.jp_df,
        kr_df=s.kr_df,
    )


def load_raw_season_docs(seasons_dir: Path) -> Dict[str, Dict[str, Any]]:
    raw_map: Dict[str, Dict[str, Any]] = {}
    for fpath in sorted(seasons_dir.glob("*.json")):
        doc = json.loads(fpath.read_text(encoding="utf-8"))
        raw_map[doc["raid_key"]] = doc
    return raw_map



# =============================================================================
# 3. D2-Fine (72구간 · bw=0.22 · 1시간 보간 · 세그먼트 분리 CDF) 빌더
# =============================================================================
HARD_TO_SEGMENT: Dict[str, str] = {
    "LU": "Lunatic",
    "TM": "Torment",
    "INS": "Insane",
    "EX": "Extreme",
    "HC": "Hardcore",
    "VH": "VeryHard",
    "H": "Hard",
    "N": "Normal",
}

DEFAULT_SEG_SPS: Dict[str, float] = {
    "Lunatic": 2880.0,
    "Torment": 1440.0,
    "Insane": 960.0,
    "Extreme": 720.0,
    "Hardcore": 480.0,
    "VeryHard": 240.0,
    "Hard": 120.0,
    "Normal": 60.0,
}

D2_FINE_LOG_RANKS = np.linspace(np.log(10.0), np.log(12000.0), 72)
D2_FINE_HOURS = np.array(
    [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 18.0, 24.0, 30.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0, 120.0, 144.0],
    dtype=float,
)
D2_FINE_BW = 0.22


def _pava_nondecreasing(values: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """가중 단조 비감소 회귀 (Pool Adjacent Violators Algorithm)."""
    n = len(values)
    if n <= 1:
        return values.copy()
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    blocks: List[List[float]] = []  # [start, end, w_sum, weighted_mean]
    for i in range(n):
        wi = max(float(w[i]), 1e-9)
        blocks.append([i, i, wi, float(values[i])])
        while len(blocks) >= 2 and blocks[-2][3] > blocks[-1][3]:
            b2 = blocks.pop()
            b1 = blocks.pop()
            w_tot = b1[2] + b2[2]
            avg = (b1[2] * b1[3] + b2[2] * b2[3]) / w_tot
            blocks.append([b1[0], b2[1], w_tot, avg])
    out = np.empty(n, dtype=float)
    for st, ed, _, avg in blocks:
        out[int(st) : int(ed) + 1] = avg
    return out


def _estimate_kr_end_ms(raw_doc: Dict[str, Any]) -> Optional[float]:
    snaps = raw_doc.get("kr_progress_snapshots") or []
    cands = []
    for s in snaps:
        cap = s.get("captured_at")
        hl = s.get("hours_left")
        if cap is None or hl is None:
            continue
        try:
            ts_ms = datetime.fromisoformat(str(cap)).timestamp() * 1000.0
            cands.append(ts_ms + float(hl) * 3600_000.0)
        except Exception:
            continue
    if cands:
        return float(np.median(cands))
    sched = raw_doc.get("schedule") or {}
    kr_end = sched.get("kr_end")
    if kr_end:
        try:
            return datetime.fromisoformat(f"{str(kr_end)[:10]}T03:59:59+09:00").timestamp() * 1000.0
        except Exception:
            return None
    return None


_ARONA_SEASON_LIST_CACHE: Dict[int, Dict[int, Dict[str, Any]]] = {}
_ARONA_FINE_DETAIL_CACHE: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}
_ARONA_TZ = timezone(timedelta(hours=8))
_SEG_ORDER_CDF = ["Lunatic", "Torment", "Insane", "Extreme", "Hardcore", "VeryHard", "Hard", "Normal"]


def _parse_arona_ts_ms(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return v * 1000.0 if v < 1e11 else v
    s = str(val).strip()
    if not s:
        return None
    try:
        v = float(s)
        return v * 1000.0 if v < 1e11 else v
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=_ARONA_TZ).timestamp() * 1000.0
        except ValueError:
            continue
    return None


def _parse_battle_time_sec(bt: Any) -> Optional[float]:
    if bt is None:
        return None
    if isinstance(bt, (int, float)):
        return float(bt)
    s = str(bt).strip()
    if not s:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        return float(s)
    except ValueError:
        return None


def _norm_arona_seg(hard_val: Any) -> str:
    h = str(hard_val or "").strip()
    if not h:
        return ""
    if h in HARD_TO_SEGMENT:
        return HARD_TO_SEGMENT[h]
    hu = h.upper()
    if hu in HARD_TO_SEGMENT:
        return HARD_TO_SEGMENT[hu]
    extra = {"INS": "Insane", "HD": "Hard", "H": "Hard", "NM": "Normal", "N": "Normal"}
    return extra.get(hu, h)


def _load_arona_season_meta(arona_dir: Path, srv: int) -> Dict[int, Dict[str, Any]]:
    if srv in _ARONA_SEASON_LIST_CACHE:
        return _ARONA_SEASON_LIST_CACHE[srv]
    p = arona_dir / "TA" / f"srv_{srv}" / "season_list.json"
    out: Dict[int, Dict[str, Any]] = {}
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            items = raw.get("data") if isinstance(raw, dict) else raw
            for it in (items or []):
                if not isinstance(it, dict) or it.get("season") is None:
                    continue
                sid = int(it["season"])
                m = it.get("map")
                map_key = m.get("key") if isinstance(m, dict) else str(m or "")
                out[sid] = {
                    "season": sid,
                    "bossId": it.get("bossId"),
                    "boss": it.get("boss") or "",
                    "map": map_key,
                    "end_ms": _parse_arona_ts_ms(it.get("endTime")),
                }
        except Exception:
            pass
    _ARONA_SEASON_LIST_CACHE[srv] = out
    return out


def _resolve_fine_curve_path(arona_dir: Path, srv: int, season_id: int) -> Optional[Path]:
    for folder in (f"S{season_id:03d}", f"S0{season_id}"):
        p = arona_dir / "TA" / f"srv_{srv}" / folder / "fine_curve.json"
        if p.is_file():
            return p
    return None


def _load_fine_curve_detail(arona_dir: Path, srv: int, season_id: int) -> Optional[Dict[str, Any]]:
    """fine_curve.json에서 세그먼트별 동점 블록 보존 곡선 & 시간-점수 공식 (s0, sps) 추출."""
    key = (srv, season_id)
    if key in _ARONA_FINE_DETAIL_CACHE:
        return _ARONA_FINE_DETAIL_CACHE[key]

    fc_path = _resolve_fine_curve_path(arona_dir, srv, season_id)
    if fc_path is None:
        _ARONA_FINE_DETAIL_CACHE[key] = None
        return None
    try:
        doc = json.loads(fc_path.read_text(encoding="utf-8"))
    except Exception:
        _ARONA_FINE_DETAIL_CACHE[key] = None
        return None

    pts = [
        pt for pt in (doc.get("points") or [])
        if isinstance(pt, dict) and pt.get("rank") and pt.get("score")
        and int(pt["rank"]) > 0 and float(pt["score"]) > 0
    ]
    if len(pts) < 10:
        _ARONA_FINE_DETAIL_CACHE[key] = None
        return None
    pts.sort(key=lambda x: int(x["rank"]))

    by_seg: Dict[str, List[Tuple[float, float, Optional[float]]]] = {}
    ts_by_seg: Dict[str, List[Tuple[float, float]]] = {}
    for pt in pts:
        seg = _norm_arona_seg(pt.get("hard"))
        if not seg:
            continue
        r = float(pt["rank"])
        sc = float(pt["score"])
        bt = _parse_battle_time_sec(pt.get("battleTime"))
        by_seg.setdefault(seg, []).append((r, sc, bt))
        if bt is not None and 5.0 <= bt <= 3590.0:
            ts_by_seg.setdefault(seg, []).append((bt, sc))

    # 세그먼트별 정확한 score = s0 - sps * battleTime 추정 (Theil-Sen + 인라이어 선형회귀)
    formula: Dict[str, Tuple[float, float]] = {}
    for seg, pairs in ts_by_seg.items():
        if len(pairs) < 2:
            continue
        arr = np.array(pairs, dtype=float)
        t_vals, s_vals = arr[:, 0], arr[:, 1]
        if float(np.ptp(t_vals)) < 1.0:
            continue
        slopes = []
        n = len(t_vals)
        step = max(1, n // 40)
        for i in range(0, n, step):
            for j in range(i + 1, n, step):
                dt = t_vals[j] - t_vals[i]
                if abs(dt) >= 2.0:
                    slopes.append(-(s_vals[j] - s_vals[i]) / dt)
        if not slopes:
            continue
        sps = float(np.median(slopes))
        if sps <= 50.0:
            continue
        s0 = float(np.median(s_vals + sps * t_vals))
        inliers = np.abs(s_vals - (s0 - sps * t_vals)) < 500.0
        if int(np.sum(inliers)) >= 2 and float(np.ptp(t_vals[inliers])) >= 1.0:
            coef = np.polyfit(t_vals[inliers], s_vals[inliers], 1)
            sps = float(-coef[0])
            s0 = float(coef[1])
        formula[seg] = (s0, sps)

    segs: Dict[str, Dict[str, Any]] = {}
    export_segs: Dict[str, Dict[str, Any]] = {}
    for seg, rows in by_seg.items():
        if len(rows) < 2:
            continue
        rows.sort(key=lambda x: x[0])
        ranks = np.array([x[0] for x in rows], dtype=float)
        scores = np.array([x[1] for x in rows], dtype=float)
        for i in range(1, len(scores)):
            if scores[i] > scores[i - 1]:
                scores[i] = scores[i - 1]
        groups: Dict[float, List[float]] = {}
        for r, sc in zip(ranks, scores):
            if sc not in groups:
                groups[sc] = [r, r]
            else:
                groups[sc][0] = min(groups[sc][0], r)
                groups[sc][1] = max(groups[sc][1], r)
        sc_asc = np.array(sorted(groups.keys()), dtype=float)
        r_lo = np.array([groups[s][0] for s in sc_asc], dtype=float)
        r_hi = np.array([groups[s][1] for s in sc_asc], dtype=float)
        r_mid = 0.5 * (r_lo + r_hi)
        segs[seg] = {
            "sc_asc": sc_asc,
            "r_lo": r_lo,
            "r_hi": r_hi,
            "r_mid": r_mid,
            "r_top": float(ranks[0]),
            "r_bot": float(ranks[-1]),
        }
        export_segs[seg] = {
            "s": [round(float(s), 1) for s in sc_asc],
            "r_lo": [int(round(x)) for x in r_lo],
            "r_hi": [int(round(x)) for x in r_hi],
        }

    result = {
        "server": srv,
        "season": season_id,
        "segs": segs,
        "formula": formula,
        "export_segs": export_segs,
    }
    _ARONA_FINE_DETAIL_CACHE[key] = result
    return result


def _load_matched_jp_fine(arona_dir: Path, kr_season_id: int) -> Optional[Dict[str, Any]]:
    """KR TA 시즌에 대응하는 일섭(srv_3) fine_curve 상세 로드 (bossId+map 우선, +3 폴백)."""
    kr_meta = _load_arona_season_meta(arona_dir, 7).get(kr_season_id)
    jp_meta_map = _load_arona_season_meta(arona_dir, 3)
    best_jp: Optional[int] = None
    if kr_meta and kr_meta.get("bossId") is not None:
        for jp_sid in sorted(jp_meta_map.keys()):
            jm = jp_meta_map[jp_sid]
            if (
                jm.get("bossId") == kr_meta.get("bossId")
                and jm.get("map") == kr_meta.get("map")
                and abs((jp_sid - kr_season_id) - 3) <= 2
                and _resolve_fine_curve_path(arona_dir, 3, jp_sid) is not None
            ):
                best_jp = jp_sid
                break
    if best_jp is None:
        cand = kr_season_id + 3
        if _resolve_fine_curve_path(arona_dir, 3, cand) is not None:
            best_jp = cand
    if best_jp is None:
        return None
    return _load_fine_curve_detail(arona_dir, 3, best_jp)


def _eval_fine_seg_rank(seg_model: Dict[str, Any], score: float) -> Tuple[float, float, float, float]:
    """동점 블록 보존 fine curve 조회 -> (r_mid, r_lo, r_hi, bracket_rank_gap)."""
    sc_asc = seg_model["sc_asc"]
    if len(sc_asc) == 0:
        return 1.0, 1.0, 1.0, 0.0
    if score >= sc_asc[-1]:
        return float(seg_model["r_mid"][-1]), float(seg_model["r_lo"][-1]), float(seg_model["r_hi"][-1]), 0.0
    if score <= sc_asc[0]:
        return float(seg_model["r_mid"][0]), float(seg_model["r_lo"][0]), float(seg_model["r_hi"][0]), 0.0
    idx = int(np.searchsorted(sc_asc, score))
    if idx < len(sc_asc) and abs(sc_asc[idx] - score) < 1e-6:
        return float(seg_model["r_mid"][idx]), float(seg_model["r_lo"][idx]), float(seg_model["r_hi"][idx]), 0.0
    s0, s1 = float(sc_asc[idx - 1]), float(sc_asc[idx])
    t = (score - s0) / max(1e-9, s1 - s0)
    r_bot = float(seg_model["r_lo"][idx - 1])
    r_top = float(seg_model["r_hi"][idx])
    r_val = r_bot + t * (r_top - r_bot)
    return float(r_val), float(r_val), float(r_val), abs(r_bot - r_top)


def _build_seg_cdf_from_view(
    view: List[Dict[str, Any]],
    season: Optional[PipelineSeasonData] = None,
    formula_by_seg: Optional[Dict[str, Tuple[float, float]]] = None,
    exact_12k: Optional[float] = None,
) -> Dict[str, Any]:
    """
    M3-Tight 10초 분포 CDF 변환:
    - 일섭 fine_curve 공식 (s0, sps)으로 (bt-10, bt] 정밀 경계 복원
    - 관측 최저점(s_rep)으로 하한을 조여 빈 하단 꼬리 제거 (s_lo = max(s_lo_form, s_rep))
    - 실측 12,000위 앵커가 있으면 해당 세그먼트 경계에 단조 병합
    """
    by_seg: Dict[str, List[Tuple[Optional[float], float, float]]] = {}
    for item in view or []:
        if not isinstance(item, dict):
            continue
        sc = float(item.get("score") or 0.0)
        num = float(item.get("number") or 0.0)
        if sc <= 0.0 or num <= 0.0:
            continue
        seg = _norm_arona_seg(item.get("hard"))
        if not seg:
            continue
        bt = _parse_battle_time_sec(item.get("battleTime"))
        by_seg.setdefault(seg, []).append((bt, sc, num))

    if not by_seg:
        return {"total_count": 0, "segments": {}}

    formula_map = formula_by_seg or {}
    seg_order = list(_SEG_ORDER_CDF) + [s for s in by_seg.keys() if s not in _SEG_ORDER_CDF]
    out_segs: Dict[str, Any] = {}
    cum = 0.0

    for seg in seg_order:
        rows = by_seg.get(seg)
        if not rows:
            continue
        rows.sort(key=lambda x: (x[0] if x[0] is not None else 1e9, -x[1]))

        merged: List[Tuple[Optional[float], float, float]] = []
        for bt, sc, num in rows:
            if merged and bt is not None and merged[-1][0] == bt:
                old_bt, old_sc, old_num = merged[-1]
                merged[-1] = (old_bt, min(old_sc, sc), old_num + num)
            else:
                merged.append((bt, sc, num))

        s0_f, sps_f = formula_map.get(seg, (None, None))
        sps_fallback = DEFAULT_SEG_SPS.get(seg, 1440.0)
        max_cap = float("inf")
        if season is not None and seg in season.segment_meta:
            sm = season.segment_meta[seg]
            max_cap = float(sm.max_score)
            sps_calc = sum(
                cnt * season.tier_meta[t].score_per_sec
                for t, cnt in sm.tier_counts.items()
                if t in season.tier_meta
            )
            if sps_calc > 0:
                sps_fallback = float(sps_calc)

        base_r = cum
        seg_start = cum + 1.0
        bins: List[Dict[str, float]] = []
        for idx, (bt, sc_rep, num) in enumerate(merged):
            r_start = cum
            r_end = cum + num
            if s0_f is not None and sps_f is not None and bt is not None:
                s_lo = s0_f - sps_f * bt
                s_hi = min(max_cap, s0_f - sps_f * max(0.0, bt - 10.0))
                if sc_rep < s_lo:
                    s_lo = sc_rep
                if sc_rep > s_hi:
                    s_hi = sc_rep
                # M3-Tight: 이론 하한보다 관측 최저점(sc_rep)이 높으면 하단 빈 꼬리 제거
                if s_lo < sc_rep < s_hi - 1.0:
                    s_lo = sc_rep
            else:
                if idx == 0:
                    s_hi = min(max_cap, sc_rep + 10.0 * sps_fallback)
                else:
                    s_hi = max(sc_rep + 1.0, merged[idx - 1][1])
                s_lo = sc_rep
            bins.append({
                "s_lo": float(s_lo),
                "s_hi": float(max(s_hi, s_lo)),
                "r_start": float(r_start),
                "r_end": float(r_end),
            })
            cum += num

        seg_count = int(round(cum - base_r))
        if seg_count <= 0:
            continue

        # 인접 버킷 간 경계 역전 방지
        for i in range(len(bins) - 1):
            if bins[i]["s_lo"] < bins[i + 1]["s_hi"]:
                mid = 0.5 * (bins[i]["s_lo"] + bins[i + 1]["s_hi"])
                bins[i]["s_lo"] = mid
                bins[i + 1]["s_hi"] = mid

        edge_map: Dict[float, float] = {}
        for b in bins:
            s_hi_r = round(b["s_hi"], 1)
            s_lo_r = round(b["s_lo"], 1)
            r_top_v = max(1.0, b["r_start"])
            r_bot_v = max(1.0, b["r_end"])
            edge_map[s_hi_r] = min(edge_map.get(s_hi_r, 1e12), r_top_v)
            edge_map[s_lo_r] = max(edge_map.get(s_lo_r, 0.0), r_bot_v)

        if exact_12k is not None and exact_12k > 0.0 and seg_start <= 12000.0 <= cum + 3000.0:
            if bins[-1]["s_lo"] - 100000.0 <= exact_12k <= bins[0]["s_hi"] + 100000.0:
                edge_map[round(float(exact_12k), 1)] = 12000.0

        e_s = np.array(sorted(edge_map.keys()), dtype=float)
        e_r = np.array([edge_map[s] for s in e_s], dtype=float)
        for i in range(len(e_r) - 2, -1, -1):
            if e_r[i] < e_r[i + 1]:
                e_r[i] = e_r[i + 1]

        out_segs[seg] = {
            "base_rank": int(round(base_r)),
            "count": seg_count,
            "scores": [round(float(s), 1) for s in e_s],
            "ranks": [round(float(r), 1) for r in e_r],
        }

    return {"total_count": int(round(cum)), "segments": out_segs}


def _eval_debinned_rank_py(
    seg_cdf: Dict[str, Any],
    score: float,
    jp_seg_model: Optional[Dict[str, Any]] = None,
    jp_blend: float = 0.88,
) -> Tuple[float, float]:
    """M3-Tight + JP fine_curve 서브버킷 De-binning -> (live_rank, sig_bin)."""
    e_s = seg_cdf["scores"]
    e_r = seg_cdf["ranks"]
    n = len(e_s)
    if n < 2:
        return max(1.0, float(e_r[0] if n == 1 else 1.0)), 0.12
    if score >= e_s[-1]:
        return max(1.0, float(e_r[-1])), 0.10
    if score <= e_s[0]:
        return max(1.0, float(e_r[0])), 0.15

    idx = int(np.searchsorted(e_s, score))
    if idx <= 0:
        return max(1.0, float(e_r[0])), 0.10
    if idx >= n:
        return max(1.0, float(e_r[-1])), 0.10

    s_lo, s_hi = float(e_s[idx - 1]), float(e_s[idx])
    r_lo_score = float(e_r[idx - 1])  # 낮은 점수 쪽(큰 등수)
    r_hi_score = float(e_r[idx])      # 높은 점수 쪽(작은 등수)
    if r_lo_score <= r_hi_score + 0.5 or s_hi <= s_lo + 1e-6:
        return max(1.0, 0.5 * (r_hi_score + r_lo_score)), 0.03

    u_lin = (s_hi - score) / (s_hi - s_lo)
    raw_bin_w = abs(float(np.log(max(1.0, r_lo_score) / max(1.0, r_hi_score))))

    if jp_seg_model is not None and len(jp_seg_model["sc_asc"]) >= 2:
        jr_top = _eval_fine_seg_rank(jp_seg_model, s_hi)[0]
        jr_bot = _eval_fine_seg_rank(jp_seg_model, s_lo)[0]
        jr_cur, jr_lo, jr_hi, _ = _eval_fine_seg_rank(jp_seg_model, score)
        if jr_bot > jr_top + 5.0:
            u_jp = min(1.0, max(0.0, (jr_cur - jr_top) / (jr_bot - jr_top)))
            u_mix = jp_blend * u_jp + (1.0 - jp_blend) * u_lin
            tie_frac = max(0.0, (jr_hi - jr_lo) / (jr_bot - jr_top))
            r_pred = r_hi_score + u_mix * (r_lo_score - r_hi_score)
            r_span_hi = r_hi_score + min(1.0, u_mix + 0.5 * tie_frac) * (r_lo_score - r_hi_score)
            r_span_lo = r_hi_score + max(0.0, u_mix - 0.5 * tie_frac) * (r_lo_score - r_hi_score)
            tie_sig = (float(np.log(max(1.0, r_span_hi))) - float(np.log(max(1.0, r_span_lo)))) / float(np.sqrt(12.0))
            sig_bin = max(0.03, float(np.sqrt(tie_sig * tie_sig + (0.055 * raw_bin_w) ** 2)))
            return max(1.0, r_pred), sig_bin

    r_pred = r_hi_score + u_lin * (r_lo_score - r_hi_score)
    sig_bin = max(0.03, raw_bin_w / float(np.sqrt(12.0)))
    return max(1.0, r_pred), sig_bin


def _solve_score_at_live_rank_py(
    live_cdf: Dict[str, Any],
    live_rank: float,
    jp_fine_segs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Tuple[str, float, float]]:
    """live_cdf에서 M3-Tight De-binning 역산으로 live_rank에 해당하는 (segment, score, sig_bin) 반환."""
    segs = live_cdf.get("segments") or {}
    for seg, d in segs.items():
        base_r = float(d["base_rank"])
        cnt = float(d["count"])
        if base_r < live_rank <= base_r + cnt:
            e_s = d["scores"]
            if len(e_s) < 2:
                return seg, float(e_s[0]), 0.12
            jp_seg = (jp_fine_segs or {}).get(seg)
            lo_s, hi_s = float(e_s[0]), float(e_s[-1])
            r_hi, sig_hi = _eval_debinned_rank_py(d, hi_s, jp_seg)
            if live_rank <= r_hi:
                return seg, hi_s, sig_hi
            r_lo, sig_lo = _eval_debinned_rank_py(d, lo_s, jp_seg)
            if live_rank >= r_lo:
                return seg, lo_s, sig_lo
            a, b = lo_s, hi_s
            for _ in range(34):
                mid = 0.5 * (a + b)
                rm, _ = _eval_debinned_rank_py(d, mid, jp_seg)
                if rm > live_rank:
                    a = mid
                else:
                    b = mid
            sc_val = 0.5 * (a + b)
            _, sig_b = _eval_debinned_rank_py(d, sc_val, jp_seg)
            return seg, sc_val, sig_b
    return None


def _eval_seg_final_rank(
    seg: str,
    score: float,
    kr_fine_segs: Dict[str, Dict[str, Any]],
    final_cdf: Dict[str, Any],
    jp_fine_segs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[float]:
    """KR fine_curve(동점 블록 보존) 우선 조회; 희소 공백(S082 <600위 등)은 M3-Tight 최종 분포 폴백."""
    if seg in kr_fine_segs:
        sm = kr_fine_segs[seg]
        sc_asc = sm["sc_asc"]
        if len(sc_asc) >= 2 and sc_asc[0] <= score <= sc_asc[-1]:
            r_mid, _, _, gap = _eval_fine_seg_rank(sm, score)
            # 상단 dense-only 수집 공백(r<600에서 인접 실측점 간격 > 250위)은 최종 M3-Tight CDF 폴백
            if not (r_mid < 650.0 and gap > 250.0):
                return float(r_mid)
    seg_d = (final_cdf.get("segments") or {}).get(seg)
    if seg_d and len(seg_d["scores"]) >= 2:
        r_val, _ = _eval_debinned_rank_py(seg_d, score, (jp_fine_segs or {}).get(seg))
        return float(r_val)
    if seg in kr_fine_segs:
        r_mid, _, _, _ = _eval_fine_seg_rank(kr_fine_segs[seg], score)
        return float(r_mid)
    return None


def _load_ta_season_dist_series(
    arona_dir: Path,
    season: PipelineSeasonData,
    raw_doc: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    sdir = arona_dir / "TA" / "srv_7" / f"S{season.season_id:03d}"
    sd_path = sdir / "score_distribute.json"
    if not sd_path.is_file():
        return None
    end_ms = _estimate_kr_end_ms(raw_doc)
    if end_ms is None:
        return None
    try:
        sd = json.loads(sd_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    rtimes = sd.get("recordTime") or []
    views = sd.get("scoreDistributeViews") or []
    n = min(len(rtimes), len(views))
    if n < 2:
        return None

    # 실측 12,000위 시계열 (rank_cutoffs.json)
    rc_t_list: List[float] = []
    rc_12k_list: List[float] = []
    rc_path = sdir / "rank_cutoffs.json"
    if rc_path.is_file():
        try:
            rc = json.loads(rc_path.read_text(encoding="utf-8"))
            for t_raw, v_raw in zip(rc.get("time") or [], (rc.get("data") or {}).get("12000") or []):
                if v_raw is not None and float(v_raw) > 0:
                    tm = _parse_arona_ts_ms(t_raw)
                    if tm is not None:
                        rc_t_list.append(tm)
                        rc_12k_list.append(float(v_raw))
        except Exception:
            pass
    rc_t = np.array(rc_t_list, dtype=float)
    rc_12k = np.array(rc_12k_list, dtype=float)

    # 미래 누수 0: 공식 및 De-binning 형상은 6개월 먼저 끝난 JP fine_curve만 사용
    jp_fine = _load_matched_jp_fine(arona_dir, season.season_id)
    jp_formula = jp_fine["formula"] if jp_fine else {}
    jp_fine_segs = jp_fine["segs"] if jp_fine else {}
    jp_fine_export = jp_fine["export_segs"] if jp_fine else None

    kr_fine = _load_fine_curve_detail(arona_dir, 7, season.season_id)
    kr_fine_segs = kr_fine["segs"] if kr_fine else {}

    def _match_12k(rt_ms: float) -> Optional[float]:
        if len(rc_t) == 0:
            return None
        j = int(np.argmin(np.abs(rc_t - rt_ms)))
        if abs(rc_t[j] - rt_ms) <= 2.0 * 3600_000.0:
            return float(rc_12k[j])
        return None

    final_rt = _parse_arona_ts_ms(rtimes[0])
    final_12k = _match_12k(final_rt) if final_rt is not None else None
    final_cdf = _build_seg_cdf_from_view(views[0], season=season, formula_by_seg=jp_formula, exact_12k=final_12k)

    snaps: List[Tuple[float, Dict[str, Any]]] = []
    for i in range(n):
        rt_ms = _parse_arona_ts_ms(rtimes[i])
        if rt_ms is None:
            continue
        h_left = (end_ms - rt_ms) / 3600_000.0
        if h_left < -0.25 or h_left > 165.0:
            continue
        cdf = _build_seg_cdf_from_view(
            views[i],
            season=season,
            formula_by_seg=jp_formula,
            exact_12k=_match_12k(rt_ms),
        )
        if cdf["total_count"] >= 50:
            snaps.append((max(0.0, h_left), cdf))

    if not snaps:
        return None
    snaps.sort(key=lambda x: x[0])
    return {
        "season_id": season.season_id,
        "final_cdf": final_cdf,
        "fine_segs": kr_fine_segs,
        "jp_fine_segs": jp_fine_segs,
        "jp_fine_export": jp_fine_export,
        "has_fine": len(kr_fine_segs) > 0,
        "snaps": snaps,
    }


def build_d2_fine_growth_table(
    target: PipelineSeasonData,
    past_ta_seasons: List[PipelineSeasonData],
    raw_docs: Dict[str, Dict[str, Any]],
    arona_dir: Path,
    dist_cache: Dict[int, Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """
    타겟 이전 TA 시즌(season_id < target.season_id)만으로 M3-Tight De-binned 72구간 · bw=0.22 ·
    1시간 선형 보간 Causal 성장률 테이블 생성 (미래 누수 0).
    """
    if target.mode != "TA":
        return None

    loaded: List[Dict[str, Any]] = []
    for s in past_ta_seasons:
        if s.season_id not in dist_cache:
            dist_cache[s.season_id] = _load_ta_season_dist_series(arona_dir, s, raw_docs[s.raid_key])
        entry = dist_cache[s.season_id]
        if entry is not None:
            loaded.append(entry)

    if not loaded:
        return None

    ranks_grid = np.exp(D2_FINE_LOG_RANKS)
    n_h = len(D2_FINE_HOURS)
    n_g = len(D2_FINE_LOG_RANKS)

    # 사전 계산: (season, snap_idx) -> (h_left, growth_arr, quality_w_arr)
    season_snap_growth: List[Tuple[int, List[Tuple[float, np.ndarray, np.ndarray]]]] = []
    for entry in loaded:
        sid = entry["season_id"]
        final_cdf = entry["final_cdf"]
        kr_fine_segs = entry["fine_segs"]
        jp_fine_segs = entry["jp_fine_segs"]
        per_snap: List[Tuple[float, np.ndarray, np.ndarray]] = []
        for h_left, cdf in entry["snaps"]:
            arr = np.full(n_g, np.nan, dtype=float)
            qws = np.zeros(n_g, dtype=float)
            max_cov = float(cdf["total_count"]) * 0.98
            for g_idx, r_g in enumerate(ranks_grid):
                if r_g > max_cov:
                    break
                res = _solve_score_at_live_rank_py(cdf, float(r_g), jp_fine_segs=jp_fine_segs)
                if res is None:
                    continue
                seg, sc_val, sig_b = res
                r_fin = _eval_seg_final_rank(seg, sc_val, kr_fine_segs, final_cdf, jp_fine_segs=jp_fine_segs)
                if r_fin is None or r_fin <= 0.0:
                    continue
                arr[g_idx] = float(np.log(max(r_fin, float(r_g)) / float(r_g)))
                qws[g_idx] = 1.0 / (1.0 + (sig_b / 0.14) ** 2)
            if np.any(np.isfinite(arr)):
                per_snap.append((h_left, arr, qws))
        if per_snap:
            # 근마감(h<=1.5h)에서 정적 디비닝/버킷 오차로 비물리적 점프(>0.15, 약 1.16배 초과)가
            # 발생한 그리드 구간은 해당 시즌 전 시점에서 마스킹하여 growth table 오염 차단
            if per_snap[0][0] <= 1.5:
                end_arr = per_snap[0][1]
                bad_g = np.isfinite(end_arr) & (end_arr > 0.15)
                if np.any(bad_g):
                    cleaned = []
                    for h_s, a_s, q_s in per_snap:
                        a_c = a_s.copy()
                        q_c = q_s.copy()
                        a_c[bad_g] = np.nan
                        q_c[bad_g] = 0.0
                        if np.any(np.isfinite(a_c)):
                            cleaned.append((h_s, a_c, q_c))
                    per_snap = cleaned
            if per_snap:
                season_snap_growth.append((sid, per_snap))

    if not season_snap_growth:
        return None

    diff_x = D2_FINE_LOG_RANKS[:, None] - D2_FINE_LOG_RANKS[None, :]
    K_mat = np.exp(-0.5 * (diff_x / D2_FINE_BW) ** 2)

    mean_grid = np.zeros((n_h, n_g), dtype=float)
    sigma_grid = np.full((n_h, n_g), 0.025, dtype=float)

    for hi, h_target in enumerate(D2_FINE_HOURS):
        if h_target <= 1e-6:
            mean_grid[hi, :] = 0.0
            sigma_grid[hi, :] = 0.025
            continue

        season_smoothed: List[np.ndarray] = []
        for _, per_snap in season_snap_growth:
            hs = np.array([x[0] for x in per_snap], dtype=float)
            pos = int(np.searchsorted(hs, h_target))
            interp_arr = np.full(n_g, np.nan, dtype=float)
            interp_qw = np.zeros(n_g, dtype=float)
            lo_idx = pos - 1 if pos > 0 else None
            hi_idx = pos if pos < len(hs) else None

            lo_ok = lo_idx is not None and abs(h_target - hs[lo_idx]) <= 3.5
            hi_ok = hi_idx is not None and abs(hs[hi_idx] - h_target) <= 3.5

            if lo_ok and hi_ok:
                h0, a0, q0 = per_snap[lo_idx]
                h1, a1, q1 = per_snap[hi_idx]
                w = (h_target - h0) / max(h1 - h0, 1e-6)
                both = np.isfinite(a0) & np.isfinite(a1)
                only0 = np.isfinite(a0) & ~np.isfinite(a1)
                only1 = ~np.isfinite(a0) & np.isfinite(a1)
                interp_arr[both] = (1.0 - w) * a0[both] + w * a1[both]
                interp_qw[both] = (1.0 - w) * q0[both] + w * q1[both]
                interp_arr[only0] = a0[only0]
                interp_qw[only0] = q0[only0]
                interp_arr[only1] = a1[only1]
                interp_qw[only1] = q1[only1]
            elif lo_ok:
                interp_arr = per_snap[lo_idx][1].copy()
                interp_qw = per_snap[lo_idx][2].copy()
            elif hi_ok:
                interp_arr = per_snap[hi_idx][1].copy()
                interp_qw = per_snap[hi_idx][2].copy()
            else:
                continue

            valid = np.isfinite(interp_arr) & (interp_qw > 0.0)
            if not np.any(valid):
                continue
            sm = np.full(n_g, np.nan, dtype=float)
            for g in range(n_g):
                ws = K_mat[g, valid] * interp_qw[valid]
                w_sum = float(np.sum(ws))
                if w_sum >= 0.08:
                    sm[g] = float(np.sum(ws * interp_arr[valid]) / w_sum)
            season_smoothed.append(sm)

        raw_mean = np.full(n_g, np.nan, dtype=float)
        raw_sig = np.full(n_g, np.nan, dtype=float)
        fallback_sig = max(0.06, 0.15 * min(1.0, h_target / 48.0))
        if season_smoothed:
            mat = np.vstack(season_smoothed)
            for g in range(n_g):
                col = mat[:, g]
                vals = col[np.isfinite(col)]
                n_s = len(vals)
                if n_s == 0:
                    continue
                raw_mean[g] = float(np.mean(vals))
                if n_s >= 2:
                    var_b = float(np.var(vals, ddof=1)) * (1.0 + 1.0 / n_s)
                    raw_sig[g] = float(np.sqrt(var_b + 0.025 ** 2))
                else:
                    raw_sig[g] = float(np.sqrt(fallback_sig ** 2 + 0.025 ** 2))

        fin_m = np.isfinite(raw_mean)
        if np.any(fin_m):
            idx_all = np.arange(n_g)
            raw_mean = np.interp(idx_all, idx_all[fin_m], raw_mean[fin_m])
            raw_sig = np.interp(idx_all, idx_all[fin_m], raw_sig[fin_m])
        else:
            if hi > 0:
                raw_mean = mean_grid[hi - 1, :].copy()
                raw_sig = np.maximum(sigma_grid[hi - 1, :], fallback_sig)
            else:
                raw_mean = np.zeros(n_g, dtype=float)
                raw_sig = np.full(n_g, fallback_sig, dtype=float)

        proj_log = _pava_nondecreasing(D2_FINE_LOG_RANKS + raw_mean)
        mean_grid[hi, :] = np.maximum(0.0, proj_log - D2_FINE_LOG_RANKS)
        sigma_grid[hi, :] = np.clip(raw_sig, 0.025, 0.85)

    # 남은 시간(h) 축 단조 비감소 보정 (마감에 가까워질수록 잔여 성장률·σ 역전 방지)
    for g in range(n_g):
        if n_h > 2:
            mean_grid[1:, g] = np.maximum(0.0, _pava_nondecreasing(mean_grid[1:, g]))
            sigma_grid[1:, g] = np.clip(_pava_nondecreasing(sigma_grid[1:, g]), 0.025, 0.85)

    return {
        "version": "d2_fine_m3_tight_v2.1",
        "bw": D2_FINE_BW,
        "train_seasons": [int(e["season_id"]) for e in loaded],
        "fine_truth_seasons": [int(e["season_id"]) for e in loaded if e["has_fine"]],
        "hours": [round(float(h), 2) for h in D2_FINE_HOURS],
        "log_ranks": [round(float(x), 4) for x in D2_FINE_LOG_RANKS],
        "mean_growth": [[round(float(v), 4) for v in row] for row in mean_grid],
        "sigma_growth": [[round(float(v), 4) for v in row] for row in sigma_grid],
    }


def _match_live_cdf_for_hour(
    target_dist: Optional[Dict[str, Any]],
    hours_left: float,
    max_diff_h: float = 2.5,
) -> Optional[Dict[str, Any]]:
    if not target_dist:
        return None
    snaps = target_dist.get("snaps") or []
    if not snaps:
        return None
    best_h, best_cdf = min(snaps, key=lambda x: abs(x[0] - hours_left))
    if abs(best_h - hours_left) > max_diff_h:
        return None
    return {
        "hours_left": round(float(best_h), 2),
        "total_count": int(best_cdf["total_count"]),
        "segments": best_cdf["segments"],
    }




def _apply_ga_sigma_floor(pp: Dict[str, Any]) -> Dict[str, Any]:
    """대결전(GA) 소표본 진행률의 과소추정 sigma_prog에 남은 시간 비례 최소 하한 적용."""
    xs = [float(v) for v in pp["x"]]
    c = pp["c"]
    n_seg = len(xs) - 1
    row_major = (len(c) == n_seg and n_seg != 4) or (len(c) > 0 and len(c[0]) == 4 and len(c) == n_seg)

    def _eval(t: float) -> float:
        idx = n_seg - 1
        for i in range(n_seg):
            if xs[i] <= t <= xs[i + 1]:
                idx = i
                break
        if t <= xs[0]:
            c0, c1, c2, c3 = c[0] if row_major else (c[0][0], c[1][0], c[2][0], c[3][0])
            return float(c3)
        c0, c1, c2, c3 = c[idx] if row_major else (c[0][idx], c[1][idx], c[2][idx], c[3][idx])
        dt = (xs[-1] - xs[-2]) if t >= xs[-1] else (t - xs[idx])
        return float(((c0 * dt + c1) * dt + c2) * dt + c3)

    ys = np.array([max(_eval(h), min(0.15, 0.015 + 0.0080 * h)) for h in xs], dtype=float)
    return serialize_pchip_ppoly(PchipInterpolator(np.asarray(xs, dtype=float), ys, extrapolate=True))


def build_ga_rank_map(
    past_ga_seasons: List[PipelineSeasonData],
) -> Optional[Dict[str, Any]]:
    """과거 마감 대결전(GA) 시즌만으로 Causal 비선형 log(R_jp) -> log(R_kr) PCHIP 매핑 생성."""
    valid = [
        s for s in past_ga_seasons
        if s.mode == "GA" and s.kr_df is not None and len(s.kr_df) >= 20 and len(s.jp_df) >= 20
    ]
    if not valid:
        return None

    grid_jp = np.array(
        [1, 5, 10, 25, 50, 100, 200, 350, 600, 1000, 1600, 2500, 4000, 6500, 10000, 15000, 21000, 30000, 50000, 100000, 200000],
        dtype=float,
    )

    def _interp_score_by_rank(pts: List[Tuple[float, float]], r: float) -> float:
        if r <= pts[0][0]:
            return pts[0][1]
        if r >= pts[-1][0]:
            return pts[-1][1]
        for (r0, s0), (r1, s1) in zip(pts, pts[1:]):
            if r0 <= r <= r1:
                t = (r - r0) / (r1 - r0) if r1 > r0 else 0.0
                return s0 + t * (s1 - s0)
        return pts[-1][1]

    def _interp_rank_by_score(pts: List[Tuple[float, float]], sc: float) -> float:
        if sc >= pts[0][1]:
            return pts[0][0]
        if sc <= pts[-1][1]:
            return pts[-1][0]
        for (r0, s0), (r1, s1) in zip(pts, pts[1:]):
            if s0 >= sc >= s1:
                t = (s0 - sc) / (s0 - s1) if s0 > s1 else 0.0
                return r0 + t * (r1 - r0)
        return pts[-1][0]

    per_season_pairs = []
    for s in valid:
        jp_pts = sorted(
            [(float(row.rank), float(row.score)) for row in s.jp_df.itertuples(index=False)],
            key=lambda x: x[0],
        )
        kr_pts = sorted(
            [(float(row.rank), float(row.score)) for row in s.kr_df.itertuples(index=False)],
            key=lambda x: x[0],
        )
        per_season_pairs.append((jp_pts, kr_pts))

    xs_log = []
    ys_log = []
    for rj in grid_jp:
        vals = []
        for jp_pts, kr_pts in per_season_pairs:
            if rj > jp_pts[-1][0] * 1.05:
                continue
            sj = _interp_score_by_rank(jp_pts, float(rj))
            rk = _interp_rank_by_score(kr_pts, sj)
            vals.append(math.log(max(1.0, rk)))
        if vals:
            xs_log.append(math.log(float(rj)))
            ys_log.append(float(np.median(vals)))

    if len(xs_log) < 4:
        return None

    x_arr = np.asarray(xs_log, dtype=float)
    y_arr = np.maximum.accumulate(np.maximum(0.0, np.asarray(ys_log, dtype=float)))
    pchip = PchipInterpolator(x_arr, y_arr, extrapolate=True)
    pp = serialize_pchip_ppoly(pchip)
    left_slope = float(np.clip((y_arr[1] - y_arr[0]) / max(1e-6, x_arr[1] - x_arr[0]), 0.5, 1.3))
    right_slope = float(np.clip((y_arr[-1] - y_arr[-2]) / max(1e-6, x_arr[-1] - x_arr[-2]), 0.5, 1.3))
    return {
        "source": "causal_ga_pchip",
        "n_seasons": len(valid),
        "x": pp["x"],
        "y": [round(float(v), 6) for v in y_arr.tolist()],
        "c": pp["c"],
        "left_slope": round(left_slope, 6),
        "right_slope": round(right_slope, 6),
    }


def compile_single_bundle(
    target: PipelineSeasonData,
    raw_doc: Dict[str, Any],
    all_seasons: List[PipelineSeasonData],
    snapshots_df: pd.DataFrame,
    raw_docs: Optional[Dict[str, Dict[str, Any]]] = None,
    arona_dir: Optional[Path] = None,
    dist_cache: Optional[Dict[int, Optional[Dict[str, Any]]]] = None,
    plat_rank: int = 12000,
    recent_k: int = 5,
    same_boss_k: int = 2,
) -> Dict[str, Any]:
    # 미래 누수 방지: 타겟보다 이전(season_id < target.season_id) 마감 시즌만 학습 풀로 사용
    past_same_mode = [
        s for s in all_seasons
        if s.mode == target.mode and s.season_id < target.season_id and s.kr_df is not None
    ]

    if past_same_mode:
        pred_history = [to_predictor_season(s) for s in past_same_mode]
        pred_target = to_predictor_season(target)
        model = AdaptiveRaidPredictor(recent_k=recent_k, same_boss_k=same_boss_k).fit_for_target(
            pred_history, pred_target
        )
        same_boss_hits = sum(1 for x in model.selected_info if x.pool_role in ("SAME_BOSS_2", "BOTH"))
        selected_seasons = [
            {
                "season_id": x.season_id,
                "boss_name": x.boss_name,
                "armor_signature": x.armor_signature,
                "terrain": x.terrain,
                "pool_role": x.pool_role,
                "w_macro": x.w_macro,
                "w_dt": x.w_dt,
                "era_alpha": x.era_alpha,
                "era_beta": x.era_beta,
            }
            for x in model.selected_info
        ]
        model_block = {
            "fit_status": "fitted",
            "alpha": float(model.alpha),
            "beta": float(model.beta),
            "delta_t_by_tier": {k: float(v) for k, v in model.delta_t_by_tier.items()},
            "meta_delta_t_by_tier": {k: float(v) for k, v in model.meta_delta_t_by_tier.items()},
            "default_delta_t": float(model.default_delta_t),
            # 동일 보스 매칭이 있으면 사전 dt 표준편차를 좁혀 초반 노이즈 억제
            "prior_scales": [0.18 if target.mode == "TA" else 0.20, 0.06, 3.8 if same_boss_hits > 0 else 6.0],
            "shape_noise": 0.035 if target.mode == "TA" else 0.040,
            "same_boss_matched_count": same_boss_hits,
            "calibration_params": {
                "method": "hierarchical_eb_v2",
                "sigma_prior": 0.14 if target.mode == "TA" else 0.16,
                "tau_seg": 0.12 if target.mode == "TA" else 0.14,
                "unobs_shrink": 0.30,
                "min_live_rank": 500,
                "max_live_rank": 20000,
                "min_jp_points_for_global": 5,
                "seam_imp_margin": 1.08,
            },
            "selected_seasons": selected_seasons,
        }
    else:
        # 최초 시즌 등 학습 이력이 아직 0개일 때의 안전한 기본값 폴백
        model_block = {
            "fit_status": "fallback_default",
            "alpha": 0.52,
            "beta": 0.91,
            "delta_t_by_tier": {t: 5.0 for t in target.tier_meta},
            "meta_delta_t_by_tier": {t: 5.0 for t in target.tier_meta},
            "default_delta_t": 5.0,
            "prior_scales": [0.22, 0.08, 7.0],
            "shape_noise": 0.045,
            "same_boss_matched_count": 0,
            "calibration_params": {
                "method": "hierarchical_eb_v2",
                "sigma_prior": 0.14 if target.mode == "TA" else 0.16,
                "tau_seg": 0.12 if target.mode == "TA" else 0.14,
                "unobs_shrink": 0.30,
                "min_live_rank": 500,
                "max_live_rank": 20000,
                "min_jp_points_for_global": 5,
                "seam_imp_margin": 1.08,
            },
            "selected_seasons": [],
        }

    # 진행률 프로파일도 타겟 이전 마감 시즌 스냅샷만으로 학습
    past_snaps = snapshots_df[snapshots_df["season_id"] < target.season_id] if not snapshots_df.empty else snapshots_df
    progress_block = fit_and_export_progress_profile(target.mode, past_snaps, past_same_mode)

    # 타겟 시즌 JP 세그먼트 곡선 직렬화
    jp_curves = {
        str(seg): export_score_rank_curve(grp["score"].to_numpy(), grp["rank"].to_numpy())
        for seg, grp in target.jp_df.groupby("segment")
    }

    # 대결전 개별 속성 JP 곡선 직렬화 (존재 시)
    jp_sub_curves: Dict[str, Dict[str, Any]] = {}
    if target.jp_sub_dfs:
        for armor, df in target.jp_sub_dfs.items():
            jp_sub_curves[armor] = {}
            for tier, grp in df.groupby("tier"):
                jp_sub_curves[armor][str(tier)] = export_score_rank_curve(
                    grp["score"].to_numpy(), grp["rank"].to_numpy()
                )

    # 대결전(GA) 전용 Causal 비선형 log(R_jp) -> log(R_kr) 매핑 & 수평 delta_t=0 고정
    ga_rank_map = None
    if target.mode == "GA":
        ga_rank_map = build_ga_rank_map(past_same_mode)
        model_block["delta_t_by_tier"] = {t: 0.0 for t in target.tier_meta}
        model_block["default_delta_t"] = 0.0
        if ga_rank_map is not None:
            model_block["fit_status"] = "ga_nonlinear"
        elif model_block.get("fit_status") == "fallback_default":
            model_block["alpha"] = 0.56
            model_block["beta"] = 1.0

    # D2-Fine 성장률 테이블(과거 시즌 Causal 학습) & 타겟 시즌 스냅샷별 세그먼트 분리 live_cdf 준비
    d2_growth_table = None
    target_dist = None
    jp_fine_segs = None
    if target.mode == "TA" and arona_dir is not None and raw_docs is not None:
        cache_ref = dist_cache if dist_cache is not None else {}
        d2_growth_table = build_d2_fine_growth_table(
            target=target,
            past_ta_seasons=past_same_mode,
            raw_docs=raw_docs,
            arona_dir=arona_dir,
            dist_cache=cache_ref,
        )
        if target.season_id not in cache_ref:
            cache_ref[target.season_id] = _load_ta_season_dist_series(arona_dir, target, raw_doc)
        target_dist = cache_ref[target.season_id]
        jp_fine_detail = _load_matched_jp_fine(arona_dir, target.season_id)
        if jp_fine_detail is not None:
            jp_fine_segs = jp_fine_detail.get("export_segs")

    # 최신 실시간 스냅샷 추출 (hours_left가 가장 작은 스냅샷을 기본 앵커로 프리로드)
    raw_snaps = raw_doc.get("kr_progress_snapshots") or []
    latest_snapshot = None
    if raw_snaps:
        best_snap = min(raw_snaps, key=lambda s: float(s["hours_left"]))
        best_h = float(best_snap["hours_left"])
        latest_snapshot = {
            "captured_at": best_snap["captured_at"],
            "hours_left": best_h,
            "source": best_snap.get("source", "manual"),
            "anchors": [
                {
                    "segment": pt["segment"],
                    "score": float(pt["score"]),
                    "live_rank": int(pt["live_rank"]),
                    "anchor_noise": 0.02,
                }
                for pt in best_snap["points"]
            ],
            "live_cdf": _match_live_cdf_for_hour(target_dist, best_h),
        }

    all_snapshots = []
    for s in sorted(raw_snaps, key=lambda x: float(x["hours_left"]), reverse=True):
        s_h = float(s["hours_left"])
        all_snapshots.append(
            {
                "captured_at": s["captured_at"],
                "hours_left": s_h,
                "source": s.get("source", "manual"),
                "anchors": [
                    {
                        "segment": pt["segment"],
                        "score": float(pt["score"]),
                        "live_rank": int(pt["live_rank"]),
                        "anchor_noise": 0.02,
                    }
                    for pt in s.get("points", [])
                ],
                "live_cdf": _match_live_cdf_for_hour(target_dist, s_h),
            }
        )

    # 대결전(GA) 비선형 매핑 신뢰도 반영(sigma_prior=0.07) 및 소표본 sigma_prog 하한 보정
    if target.mode == "GA":
        if ga_rank_map is not None and isinstance(model_block.get("calibration_params"), dict):
            model_block["calibration_params"]["sigma_prior"] = 0.07
            model_block["calibration_params"]["tau_seg"] = 0.07
        if isinstance(progress_block, dict) and isinstance(progress_block.get("sigma_pchip"), dict):
            progress_block["sigma_pchip"] = _apply_ga_sigma_floor(progress_block["sigma_pchip"])
            bands = progress_block.get("bands")
            if isinstance(bands, dict):
                for bk in ("top", "plat"):
                    if isinstance(bands.get(bk), dict) and isinstance(bands[bk].get("sigma_pchip"), dict):
                        bands[bk]["sigma_pchip"] = _apply_ga_sigma_floor(bands[bk]["sigma_pchip"])

    return {
        "bundle_version": BUNDLE_VERSION,
        "generated_at": datetime.now(KST).isoformat(timespec="seconds"),
        "raid": {
            "raid_key": target.raid_key,
            "mode": target.mode,
            "season_id": target.season_id,
            "boss_name": target.boss_name,
            "armor_signature": target.armor_signature,
            "armor_config": raw_doc["armor_config"],
            "terrain": target.terrain,
            "kr_status": target.kr_status,
            "schedule": raw_doc.get("schedule", {}),
            "plat_rank": plat_rank,
        },
        "tier_meta": {
            t: {
                "floor_score": m.floor_score,
                "score_per_sec": m.score_per_sec,
                "max_score": m.max_score,
            }
            for t, m in target.tier_meta.items()
        },
        "segments": {
            k: {
                "tier_counts": dict(m.tier_counts),
                "floor_score": m.floor_score,
                "max_score": m.max_score,
            }
            for k, m in target.segment_meta.items()
        },
        "ordered_segments": target.ordered_segments,
        "model": model_block,
        "progress_profile": progress_block,
        "ga_rank_map": ga_rank_map,
        "d2_growth_table": d2_growth_table,
        "jp_fine_segs": jp_fine_segs,
        "jp_curves": jp_curves,
        "jp_sub_curves": jp_sub_curves,
        "latest_snapshot": latest_snapshot,
        "snapshots": all_snapshots,
    }



_PLANA_TIER_ORDER = ["Lunatic", "Torment", "Insane", "Extreme", "Hardcore", "VeryHard", "Hard", "Normal"]


def _infer_ga_seg_from_meta(score: float, segments: Dict[str, Any]) -> Optional[str]:
    best_seg: Optional[str] = None
    best_key: Optional[Tuple[int, float, int, int]] = None
    for seg, sm in segments.items():
        if sm.floor_score <= score <= sm.max_score:
            tiers = list(sm.tier_counts.keys())
            idxs = [_PLANA_TIER_ORDER.index(t) for t in tiers if t in _PLANA_TIER_ORDER]
            sp = (max(idxs) - min(idxs)) if idxs else 9
            nd = len(idxs) if idxs else 9
            key = (0 if sp <= 1 else sp, float(sm.max_score - score), sp, nd)
            if best_key is None or key < best_key:
                best_key = key
                best_seg = seg
    return best_seg


def _thin_plana_seg_points(pts: List[Tuple[int, int]]) -> List[Tuple[int, float]]:
    if not pts:
        return []
    runs: List[Tuple[int, int, int]] = []
    i = 0
    n = len(pts)
    while i < n:
        r0, s = pts[i]
        j = i
        while j + 1 < n and pts[j + 1][1] == s:
            j += 1
        r1 = pts[j][0]
        runs.append((s, r0, r1))
        i = j + 1

    uniq: List[Tuple[int, float]] = []
    m = len(runs)
    for idx, (s, r0, r1) in enumerate(runs):
        if m == 1 or idx == 0:
            rep = float(r0)
        elif idx == m - 1:
            rep = float(r1)
        else:
            rep = 0.5 * (r0 + r1)
        uniq.append((s, rep))

    if len(uniq) <= 45:
        return uniq

    score_span = max(1.0, float(uniq[0][0] - uniq[-1][0]))
    kept: List[Tuple[int, float]] = [uniq[0]]
    last_s, last_r = uniq[0]
    for idx in range(1, len(uniq) - 1):
        s, r = uniq[idx]
        d_logr = abs(np.log(max(1.0, r)) - np.log(max(1.0, last_r)))
        d_sc = abs(last_s - s) / score_span
        if d_logr >= 0.032 or d_sc >= 0.015:
            kept.append((s, r))
            last_s, last_r = s, r
    kept.append(uniq[-1])
    return kept


def _enrich_ga_seasons_with_plana(seasons: List[PipelineSeasonData], data_dir: Path) -> None:
    plana_dir = data_dir / "plana_jp_lookup"
    if not plana_dir.is_dir():
        return
    for s in seasons:
        if s.mode != "GA":
            continue
        pl_path = plana_dir / f"{s.raid_key}.json"
        if not pl_path.is_file():
            continue
        plk = json.loads(pl_path.read_text(encoding="utf-8"))
        scores = plk.get("scores") or []
        ranks = plk.get("ranks") or []
        if len(scores) < 10 or len(scores) != len(ranks):
            continue

        max_pl_rank = int(plk["max_rank"])
        min_pl_score = int(plk["min_score"])
        old_segs = sorted(set(s.jp_df["segment"].astype(str).tolist()))

        by_seg: Dict[str, List[Tuple[int, int]]] = {}
        for rk, sc in zip(ranks, scores):
            seg = _infer_ga_seg_from_meta(float(sc), s.segment_meta)
            if seg is None:
                continue
            by_seg.setdefault(seg, []).append((int(rk), int(sc)))

        new_rows: List[Dict[str, Any]] = []
        for seg, pts in by_seg.items():
            pts.sort(key=lambda x: x[0])
            thinned = _thin_plana_seg_points(pts)
            for sc, rep_r in thinned:
                new_rows.append({"segment": seg, "score": float(sc), "rank": float(rep_r)})

        if not new_rows:
            continue

        tail_df = s.jp_df[
            (s.jp_df["rank"] > max_pl_rank) & (s.jp_df["score"] <= min_pl_score)
        ].copy()

        pl_df = pd.DataFrame(new_rows)
        for col in s.jp_df.columns:
            if col not in pl_df.columns:
                pl_df[col] = "plana_stats" if col == "source" else None
        pl_df = pl_df[s.jp_df.columns]

        merged = pd.concat([pl_df, tail_df], ignore_index=True)
        merged = merged.sort_values(["rank", "score"], ascending=[True, False]).reset_index(drop=True)
        object.__setattr__(s, "jp_df", merged)

        new_segs = sorted(set(merged["segment"].astype(str).tolist()))
        added_segs = [x for x in new_segs if x not in old_segs]
        print(
            f"  [Plana 보강] {s.raid_key}: 1~{max_pl_rank:,}위 반영 (총 {len(merged)}점, 세그먼트={new_segs}"
            + (f", 신규복원={added_segs}" if added_segs else "")
            + ")",
            flush=True,
        )


def build_web_bundles(
    data_dir: Path,
    out_dir: Path,
    schemas_dir: Optional[Path] = None,
    arona_dir: Optional[Path] = None,
    target_keys: Optional[List[str]] = None,
    include_finished: bool = False,
    plat_rank: int = 12000,
) -> None:
    bosses_path = data_dir / "bosses.json"
    seasons_dir = data_dir / "seasons"

    seasons, snapshots_df, issues = load_master_dataset(
        bosses_path=bosses_path,
        seasons_dir=seasons_dir,
        schemas_dir=schemas_dir,
        strict=True,
        include_legacy=False,
    )
    _enrich_ga_seasons_with_plana(seasons, data_dir)
    raw_docs = load_raw_season_docs(seasons_dir)

    if target_keys:
        key_set = set(target_keys)
        targets = [s for s in seasons if s.raid_key in key_set]
    elif include_finished:
        targets = list(seasons)
    else:
        targets = [s for s in seasons if s.kr_status in ("live", "upcoming")]
        if not targets and seasons:
            # live/upcoming이 없을 때는 가장 최신 시즌 1개를 기본 빌드
            targets = [seasons[-1]]

    raids_out = out_dir / "raids"
    raids_out.mkdir(parents=True, exist_ok=True)
    if not target_keys:
        for stale in raids_out.glob("*.json"):
            stale.unlink()

    resolved_arona = arona_dir if arona_dir is not None else (data_dir.parent / "arona_data")
    dist_cache: Dict[int, Optional[Dict[str, Any]]] = {}
    index_items = []
    for t in targets:
        bundle = compile_single_bundle(
            target=t,
            raw_doc=raw_docs[t.raid_key],
            all_seasons=seasons,
            snapshots_df=snapshots_df,
            raw_docs=raw_docs,
            arona_dir=resolved_arona,
            dist_cache=dist_cache,
            plat_rank=plat_rank,
        )
        plana_lk_path = data_dir / "plana_jp_lookup" / f"{t.raid_key}.json"
        if plana_lk_path.is_file():
            _plk = json.loads(plana_lk_path.read_text(encoding="utf-8"))
            bundle["jp_rank_lookup"] = {
                "source": _plk.get("source", "plana_stats"),
                "jp_season": _plk.get("jp_season"),
                "min_rank": int(_plk["min_rank"]),
                "max_rank": int(_plk["max_rank"]),
                "max_score": int(_plk["max_score"]),
                "min_score": int(_plk["min_score"]),
                "scores": _plk["scores"],
                "ranks": _plk["ranks"],
            }
        rel_path = f"raids/{t.raid_key}.json"
        (out_dir / rel_path).write_text(
            json.dumps(bundle, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        index_items.append(
            {
                "raid_key": t.raid_key,
                "mode": t.mode,
                "season_id": t.season_id,
                "boss_name": t.boss_name,
                "armor_signature": t.armor_signature,
                "terrain": t.terrain,
                "kr_status": t.kr_status,
                "bundle_path": rel_path,
                "has_live_snapshot": bundle["latest_snapshot"] is not None,
            }
        )
        d2_info = bundle.get("d2_growth_table")
        cdf_cnt = sum(1 for s in bundle.get("snapshots", []) if s.get("live_cdf"))
        d2_str = (
            f"D2-Fine(학습{len(d2_info['train_seasons'])}시즌/정밀{len(d2_info['fine_truth_seasons'])}, CDF {cdf_cnt}스냅)"
            if d2_info
            else f"ModelA전용(CDF {cdf_cnt}스냅)"
        )
        print(
            f"[컴파일 완료] {t.raid_key} ({t.boss_name} / {t.armor_signature}) "
            f"-> alpha={bundle['model']['alpha']:.3f}, beta={bundle['model']['beta']:.3f}, {d2_str}"
        )

    index_doc = {
        "bundle_version": BUNDLE_VERSION,
        "generated_at": datetime.now(KST).isoformat(timespec="seconds"),
        "raids": sorted(index_items, key=lambda x: (x["kr_status"] != "live", x["mode"], -x["season_id"])),
    }
    (out_dir / "bundle_index.json").write_text(
        json.dumps(index_doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n[인덱스 저장] {out_dir / 'bundle_index.json'} (총 {len(index_items)}개 번들, 경고 {len(issues)}건)")


def main() -> None:
    parser = argparse.ArgumentParser(description="마스터 JSON -> 정적 웹용 예측 모델 번들 빌더")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="마스터 데이터 폴더 (기본: ./data)")
    parser.add_argument("--out-dir", type=Path, default=Path("web_data"), help="웹 번들 출력 폴더 (기본: ./web_data)")
    parser.add_argument("--schemas-dir", type=Path, default=None, help="JSON 스키마 폴더 (선택)")
    parser.add_argument("--arona-dir", type=Path, default=Path("arona_data"), help="arona.icu 수집 데이터 폴더 (기본: ./arona_data)")
    parser.add_argument("--raid-key", nargs="*", default=None, help="특정 raid_key만 컴파일 (예: TA_074 GA_021)")
    parser.add_argument("--all", action="store_true", help="마감된 과거 시즌 포함 전체 번들 생성")
    parser.add_argument("--plat-rank", type=int, default=12000, help="기본 플래티넘 컷 등수 (기본: 12000)")
    args = parser.parse_args()

    build_web_bundles(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        schemas_dir=args.schemas_dir,
        arona_dir=args.arona_dir,
        target_keys=args.raid_key,
        include_finished=args.all,
        plat_rank=args.plat_rank,
    )


if __name__ == "__main__":
    main()
