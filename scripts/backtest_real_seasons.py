from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from adaptive_raid_predictor import (
    AdaptiveRaidPredictor,
    RaidSeasonData,
    build_curves,
    fit_global_ewma,
    fit_naive_mixed,
)
from build_web_bundle import load_raw_season_docs, to_predictor_season
from raid_data_pipeline import load_master_dataset

HOURS_GRID = [96.0, 72.0, 48.0, 24.0, 12.0, 6.0, 3.0, 1.0]


# =============================================================================
# 1. 보조 함수: KR 실측 곡선 보간 및 12k 컷 추출
# =============================================================================
def get_actual_cutoff(kr_df: pd.DataFrame, target_rank: float = 12000.0) -> Tuple[str, float]:
    df = kr_df.sort_values("rank", ascending=True).reset_index(drop=True)
    ranks = df["rank"].to_numpy(dtype=float)
    scores = df["score"].to_numpy(dtype=float)
    segs = df["segment"].astype(str).to_numpy()

    idx = int(np.argmin(np.abs(ranks - target_rank)))
    if abs(ranks[idx] - target_rank) <= 1.0:
        return str(segs[idx]), float(scores[idx])

    score = float(np.interp(target_rank, ranks, scores))
    # target_rank 직후(또는 직전) 난이도 채택
    pos = int(np.searchsorted(ranks, target_rank))
    seg = str(segs[min(pos, len(segs) - 1)])
    return seg, score


def interp_kr_final_rank(kr_df: pd.DataFrame, score: float) -> Optional[float]:
    """실측 KR 최종 곡선(rank 오름차순, score 내림차순)에서 주어진 score의 최종 등수 보간."""
    df = kr_df.sort_values("rank", ascending=True).reset_index(drop=True)
    ranks = df["rank"].to_numpy(dtype=float)
    scores = df["score"].to_numpy(dtype=float)
    if len(scores) < 2:
        return None
    if score >= scores[0]:
        return float(ranks[0])
    if score <= scores[-1]:
        return float(ranks[-1])
    # np.interp는 x 오름차순 필요 -> 역순 정렬
    return float(np.interp(score, scores[::-1], ranks[::-1]))


def get_score_per_sec(season: RaidSeasonData, segment: str) -> float:
    if segment in season.tier_meta:
        return float(season.tier_meta[segment].score_per_sec)
    if "Torment" in season.tier_meta:
        return float(season.tier_meta["Torment"].score_per_sec)
    return 1440.0


def predict_fixed_ratio_rank(
    target: RaidSeasonData,
    score: float,
    segment: str,
    curves: Dict[str, Any],
    alpha: float = 0.60,
) -> float:
    """단순 기준선: 동일 점수의 JP 등수에 고정 비율(alpha=0.60)만 곱한 예측."""
    seg = segment if segment in curves else (
        next(iter(curves.keys())) if curves else segment
    )
    if seg not in curves:
        return 12000.0
    jp_rank = float(curves[seg].eval_rank(score))
    return max(1.0, alpha * jp_rank)


def predict_fixed_ratio_cutoff(
    target: RaidSeasonData,
    target_kr_rank: float = 12000.0,
    alpha: float = 0.60,
) -> Tuple[str, float]:
    """단순 기준선: JP (target_kr_rank / alpha) 등수의 점수를 그대로 KR 컷으로 예측."""
    jp_target_rank = target_kr_rank / alpha
    return get_actual_cutoff(target.jp_df, target_rank=jp_target_rank)


def predict_cutoff_with_seg_scales(
    model: AdaptiveRaidPredictor,
    target: RaidSeasonData,
    curves: Dict[str, Any],
    target_kr_rank: float,
    scale_by_seg: Dict[str, float],
    default_scale: float = 1.0,
    seg_obs_meta: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[str, float]:
    seg_obs_meta = seg_obs_meta or {}
    candidates: List[Tuple[str, float, float, float, float, float, float]] = []
    last_seg = ""
    last_score = 0.0

    for seg in target.ordered_segments:
        if seg not in curves:
            continue
        jp_sub = target.jp_df[target.jp_df["segment"] == seg]
        if jp_sub.empty:
            continue
        s_seg = float(scale_by_seg.get(seg, default_scale))
        jp_min_sc = float(jp_sub["score"].min())
        jp_max_sc = float(jp_sub["score"].max())
        r_top = float(model.predict_rank(target, jp_max_sc, segment=seg, curves=curves)) * s_seg
        r_bot = float(model.predict_rank(target, jp_min_sc, segment=seg, curves=curves)) * s_seg
        b_top = float(model.alpha * (max(1.0, float(jp_sub["rank"].min())) ** model.beta)) * s_seg
        b_bot = float(model.alpha * (max(1.0, float(jp_sub["rank"].max())) ** model.beta)) * s_seg
        last_seg, last_score = seg, jp_min_sc
        if max(r_bot, b_bot) >= target_kr_rank:
            candidates.append((seg, jp_min_sc, jp_max_sc, r_top, r_bot, b_top, b_bot))

    if not candidates:
        return last_seg, last_score

    chosen = candidates[0]
    for cand in candidates[1:]:
        seg_hi, _, _, _, r_bot_hi, _, b_bot_hi = chosen
        seg_lo, _, _, r_top_lo, _, b_top_lo, _ = cand
        eff_top_lo = min(r_top_lo, b_top_lo)
        eff_bot_hi = max(r_bot_hi, b_bot_hi)
        if eff_top_lo <= target_kr_rank <= eff_bot_hi:
            meta_hi = seg_obs_meta.get(seg_hi)
            meta_lo = seg_obs_meta.get(seg_lo)
            hi_direct_covers = bool(meta_hi and meta_hi["max_imp_rank"] >= target_kr_rank)
            lo_direct_near = bool(
                meta_lo
                and meta_lo["min_live_rank"] <= target_kr_rank
                and meta_lo["min_imp_rank"] <= target_kr_rank * 1.08
            )
            if lo_direct_near and not hi_direct_covers:
                chosen = cand
                continue
            if not hi_direct_covers and not lo_direct_near:
                seam_rank = math.sqrt(max(1.0, eff_bot_hi) * max(1.0, eff_top_lo))
                if target_kr_rank > seam_rank:
                    chosen = cand
                    continue
        break

    seg, jp_min_sc, jp_max_sc, r_top, _, _, _ = chosen
    s_seg = float(scale_by_seg.get(seg, default_scale))
    if r_top >= target_kr_rank:
        return seg, jp_max_sc
    lo_sc, hi_sc = jp_min_sc, jp_max_sc
    for _ in range(50):
        mid = 0.5 * (lo_sc + hi_sc)
        r_mid = float(model.predict_rank(target, mid, segment=seg, curves=curves)) * s_seg
        if r_mid >= target_kr_rank:
            lo_sc = mid
        else:
            hi_sc = mid
    return seg, 0.5 * (lo_sc + hi_sc)


def evaluate_model_on_target(
    target: RaidSeasonData,
    model: Optional[AdaptiveRaidPredictor],
    curves: Dict[str, Any],
    fixed_alpha: Optional[float] = None,
    rank_scale: float = 1.0,
    scale_by_seg: Optional[Dict[str, float]] = None,
    seg_obs_meta: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    actual_seg, actual_12k = get_actual_cutoff(target.kr_df, 12000.0)
    sps = get_score_per_sec(target, actual_seg)

    actuals = target.kr_df["rank"].to_numpy(dtype=float)
    preds = []
    for row in target.kr_df.itertuples(index=False):
        r_seg = str(row.segment)
        s_eff = float(scale_by_seg.get(r_seg, rank_scale)) if scale_by_seg else rank_scale
        if model is not None:
            pr = model.predict_rank(target, float(row.score), segment=r_seg, curves=curves)
        else:
            pr = predict_fixed_ratio_rank(
                target, float(row.score), r_seg, curves, alpha=fixed_alpha or 0.60
            )
        preds.append(max(1.0, float(pr) * s_eff))

    preds_arr = np.asarray(preds, dtype=float)
    plat_mask = (actuals >= 5000.0) & (actuals <= 18000.0)
    plat_mae = float(np.mean(np.abs(preds_arr[plat_mask] - actuals[plat_mask]))) if plat_mask.any() else float("nan")

    wide_mask = (actuals >= 100.0) & (actuals <= 55000.0)
    mape = (
        float(np.mean(np.abs(preds_arr[wide_mask] - actuals[wide_mask]) / actuals[wide_mask]) * 100.0)
        if wide_mask.any()
        else float("nan")
    )

    if model is not None:
        if scale_by_seg:
            pred_seg, pred_12k = predict_cutoff_with_seg_scales(
                model,
                target,
                curves,
                12000.0,
                scale_by_seg,
                default_scale=rank_scale,
                seg_obs_meta=seg_obs_meta,
            )
        else:
            pred_seg, pred_12k = model.predict_cutoff_score(target, 12000.0 / rank_scale)
    else:
        pred_seg, pred_12k = predict_fixed_ratio_cutoff(
            target, target_kr_rank=12000.0 / rank_scale, alpha=fixed_alpha or 0.60
        )

    cut_pt_err = float(pred_12k) - actual_12k
    cut_sec_err = abs(cut_pt_err) / sps if sps > 0 else float("nan")

    s_act = float(scale_by_seg.get(actual_seg, rank_scale)) if scale_by_seg else rank_scale
    if model is not None:
        pred_rank_at_12k = float(
            model.predict_rank(target, actual_12k, segment=actual_seg, curves=curves)
        ) * s_act
    else:
        pred_rank_at_12k = (
            predict_fixed_ratio_rank(target, actual_12k, actual_seg, curves, alpha=fixed_alpha or 0.60)
            * s_act
        )

    return {
        "actual_seg": actual_seg,
        "actual_12k": actual_12k,
        "pred_seg": str(pred_seg),
        "pred_12k": float(pred_12k),
        "seg_hit": str(pred_seg) == actual_seg,
        "cut_pt_err": cut_pt_err,
        "cut_abs_pt": abs(cut_pt_err),
        "cut_sec_err": cut_sec_err,
        "pred_rank_at_12k": pred_rank_at_12k,
        "rank_err_at_12k": abs(pred_rank_at_12k - 12000.0),
        "plat_mae": plat_mae,
        "mape_pct": mape,
    }


# =============================================================================
# 2. 스냅샷 진행률(p(h) = live_rank / final_rank) 학습 및 실시간 보정
# =============================================================================
def extract_season_progress_obs(
    season: RaidSeasonData,
    raw_doc: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """단일 시즌의 스냅샷 각 포인트에 대해 (hours_left, score, live_rank, final_rank, ratio) 계산."""
    obs: List[Dict[str, Any]] = []
    for snap in raw_doc.get("kr_progress_snapshots", []):
        h_left = float(snap["hours_left"])
        for pt in snap.get("points", []):
            lr = float(pt["live_rank"])
            sc = float(pt["score"])
            seg = str(pt["segment"])
            fr = interp_kr_final_rank(season.kr_df, sc)
            if fr is None or fr < 100.0 or lr < 100.0:
                continue
            ratio = lr / fr
            if 0.02 <= ratio <= 1.15:
                obs.append(
                    {
                        "raid_key": str(raw_doc["raid_key"]),
                        "hours_left": h_left,
                        "segment": seg,
                        "score": sc,
                        "live_rank": lr,
                        "final_rank": fr,
                        "ratio": ratio,
                        "log_ratio": math.log(ratio),
                    }
                )
    return obs


def fit_progress_stats_at_hour(
    train_obs: List[Dict[str, Any]],
    target_h: float,
    tol_h: Optional[float] = None,
    min_live_rank: float = 100.0,
    max_live_rank: float = 20000.0,
) -> Optional[Tuple[float, float, int]]:
    eff_tol = tol_h if tol_h is not None else min(1.5, max(0.45, target_h * 0.25))
    by_season: Dict[str, List[float]] = {}
    for o in train_obs:
        if abs(o["hours_left"] - target_h) <= eff_tol and min_live_rank <= o["live_rank"] <= max_live_rank:
            by_season.setdefault(o["raid_key"], []).append(o["log_ratio"])
    if not by_season:
        return None
    season_meds = [float(np.median(vals)) for vals in by_season.values()]
    med_log = float(np.median(season_meds))
    std_log = float(np.std(season_meds, ddof=1)) if len(season_meds) >= 2 else 0.15
    std_log = max(std_log, 0.025)
    return math.exp(med_log), std_log, len(season_meds)


def fit_banded_progress_stats(
    train_obs: List[Dict[str, Any]],
    target_h: float,
) -> Dict[str, Tuple[float, float, int]]:
    bands: Dict[str, Tuple[float, float, int]] = {}
    st_top = fit_progress_stats_at_hour(train_obs, target_h, min_live_rank=100.0, max_live_rank=3000.0)
    st_plat = fit_progress_stats_at_hour(train_obs, target_h, min_live_rank=3001.0, max_live_rank=20000.0)
    if st_top is not None:
        bands["top"] = st_top
    if st_plat is not None:
        bands["plat"] = st_plat
    return bands


def estimate_live_rank_scale(
    target: RaidSeasonData,
    raw_doc: Dict[str, Any],
    prior_model: AdaptiveRaidPredictor,
    curves: Dict[str, Any],
    target_h: float,
    band_stats: Dict[str, Tuple[float, float, int]],
    sigma_prior: float = 0.14,
    tau_seg: float = 0.12,
    unobs_shrink: float = 0.30,
    tol_h: Optional[float] = None,
) -> Optional[Tuple[Dict[str, float], float, float, int, Dict[str, Dict[str, float]]]]:
    eff_tol = tol_h if tol_h is not None else min(1.5, max(0.45, target_h * 0.25))
    snaps = raw_doc.get("kr_progress_snapshots", [])
    matched = [s for s in snaps if abs(float(s["hours_left"]) - target_h) <= eff_tol]
    if not matched:
        return None
    snap = min(matched, key=lambda s: abs(float(s["hours_left"]) - target_h))

    jp_seg_counts = target.jp_df["segment"].astype(str).value_counts().to_dict()

    glob_deltas: List[float] = []
    glob_weights: List[float] = []
    glob_sigmas: List[float] = []
    by_seg: Dict[str, List[Tuple[float, float, float]]] = {}
    seg_obs_meta: Dict[str, Dict[str, float]] = {}

    for pt in snap.get("points", []):
        lr = float(pt["live_rank"])
        sc = float(pt["score"])
        seg = str(pt["segment"])
        # ??? ???(live_rank < 500) ??
        if lr < 500.0 or lr > 20000.0:
            continue
        band_key = "top" if lr <= 3000.0 else "plat"
        if band_key not in band_stats:
            continue
        p_hat, sig_h, _ = band_stats[band_key]
        prior_r = float(prior_model.predict_rank(target, sc, segment=seg, curves=curves))
        if prior_r <= 0:
            continue
        implied_final_r = lr / p_hat
        delta = math.log(implied_final_r / prior_r)
        # ?? ?? + ??? ?? (10k~12k ?? ??? ??)
        w_pt = (1.0 / (sig_h ** 2)) * math.sqrt(min(lr, 12000.0) / 1000.0)
        by_seg.setdefault(seg, []).append((delta, w_pt, sig_h))

        meta = seg_obs_meta.get(seg)
        if meta is None:
            seg_obs_meta[seg] = {
                "max_imp_rank": implied_final_r,
                "min_imp_rank": implied_final_r,
                "min_live_rank": lr,
            }
        else:
            meta["max_imp_rank"] = max(meta["max_imp_rank"], implied_final_r)
            meta["min_imp_rank"] = min(meta["min_imp_rank"], implied_final_r)
            meta["min_live_rank"] = min(meta["min_live_rank"], lr)

        # JP ?? ???? ???(>=5) ????? ?? ?? ??? ??
        if jp_seg_counts.get(seg, 0) >= 5:
            glob_deltas.append(delta)
            glob_weights.append(w_pt)
            glob_sigmas.append(sig_h)

    if not by_seg:
        return None

    if glob_deltas:
        delta_glob_raw = float(np.average(glob_deltas, weights=glob_weights))
        sig_glob = float(np.average(glob_sigmas, weights=glob_weights))
        eb_glob = (sigma_prior ** 2) / (sigma_prior ** 2 + sig_glob ** 2)
        delta_glob = eb_glob * delta_glob_raw
    else:
        eb_glob = 0.0
        delta_glob = 0.0

    # ??? ????? prior(1.0) ???? ??? ??
    default_unobs_scale = math.exp(unobs_shrink * delta_glob)

    scale_by_seg: Dict[str, float] = {}
    eb_list: List[float] = []
    for seg, items in by_seg.items():
        d_arr = [x[0] for x in items]
        w_arr = [x[1] for x in items]
        s_arr = [x[2] for x in items]
        d_seg_raw = float(np.average(d_arr, weights=w_arr))
        sig_seg = float(np.average(s_arr, weights=w_arr))
        w_seg = (tau_seg ** 2) / (tau_seg ** 2 + sig_seg ** 2)
        d_seg = (1.0 - w_seg) * delta_glob + w_seg * d_seg_raw
        scale_by_seg[seg] = math.exp(d_seg)
        eb_list.append(max(eb_glob, w_seg))

    n_used = sum(len(v) for v in by_seg.values())
    return scale_by_seg, default_unobs_scale, float(np.mean(eb_list)), n_used, seg_obs_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 총력전(TA) 시즌 롤링 & 실시간 스냅샷 보정 백테스트")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="마스터 데이터 폴더")
    parser.add_argument("--out-dir", type=Path, default=Path("backtest_out"), help="리포트 저장 폴더")
    parser.add_argument("--recent-k", type=int, default=5, help="Adaptive recent_k (기본 5)")
    parser.add_argument("--same-boss-k", type=int, default=2, help="Adaptive same_boss_k (기본 2)")
    args = parser.parse_args()

    seasons_raw, _, issues = load_master_dataset(
        bosses_path=args.data_dir / "bosses.json",
        seasons_dir=args.data_dir / "seasons",
        schemas_dir=None,
        strict=True,
        include_legacy=False,
    )
    raw_docs = load_raw_season_docs(args.data_dir / "seasons")

    # finished 상태인 TA 시즌을 시즌 번호 오름차순 정렬
    ta_raw = sorted(
        [s for s in seasons_raw if s.mode == "TA" and s.kr_status == "finished"],
        key=lambda s: s.season_id,
    )
    ta_seasons = [to_predictor_season(s) for s in ta_raw]
    rk_map = {id(ps): raw.raid_key for raw, ps in zip(ta_raw, ta_seasons)}
    if len(ta_seasons) < 3:
        raise RuntimeError(f"백테스트할 마감 TA 시즌이 부족합니다: {len(ta_seasons)}개")

    print(f"[데이터 로드 완료] 총력전 마감 시즌 {len(ta_seasons)}개: {[rk_map[id(s)] for s in ta_seasons]}")

    # -------------------------------------------------------------------------
    # PART A. 사전 예측(Pre-season) 롤링 백테스트 (Walk-Forward: t = 1 .. N-1)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print(" [PART A] 사전 예측(스냅샷 없음) 롤링 백테스트 (Walk-Forward: 과거 시즌만 학습 -> 다음 시즌 예측)")
    print("=" * 112)
    hdr = (
        f"{'Season':<7} | {'Boss':<13} | {'Actual 12k (Seg)':<20} | "
        f"{'Fix0.6 MAE/Cut':<17} | {'EWMA MAE/Cut':<17} | {'Naive MAE/Cut':<17} | {'Adapt MAE/Cut':<17}"
    )
    print(hdr)
    print("-" * len(hdr))

    part_a_rows: List[Dict[str, Any]] = []
    wf_models: Dict[str, AdaptiveRaidPredictor] = {}

    for t in range(1, len(ta_seasons)):
        hist = ta_seasons[:t]
        target = ta_seasons[t]
        curves = build_curves(target)

        res_fix = evaluate_model_on_target(target, None, curves, fixed_alpha=0.60)

        def safe_fit_eval(fn) -> Optional[Tuple[AdaptiveRaidPredictor, Dict[str, Any]]]:
            try:
                m = fn()
                return m, evaluate_model_on_target(target, m, curves)
            except Exception:
                return None

        ewma_out = safe_fit_eval(lambda: fit_global_ewma(hist, target))
        naive_out = safe_fit_eval(lambda: fit_naive_mixed(hist, target, recent_k=args.recent_k, same_boss_k=args.same_boss_k))
        adapt_out = safe_fit_eval(
            lambda: AdaptiveRaidPredictor(recent_k=args.recent_k, same_boss_k=args.same_boss_k).fit_for_target(hist, target)
        )
        if adapt_out is not None:
            wf_models[rk_map[id(target)]] = adapt_out[0]

        def fmt_cell(res: Optional[Dict[str, Any]]) -> str:
            if res is None:
                return "N/A"
            mark = "" if res["seg_hit"] else "!"
            return f"{res['plat_mae']:5.0f}/{res['cut_sec_err']:4.1f}s{mark}"

        act_str = f"{res_fix['actual_12k']:,.0f}({res_fix['actual_seg'][:3]})"
        print(
            f"{rk_map[id(target)]:<7} | {target.boss_name[:12]:<13} | {act_str:<20} | "
            f"{fmt_cell(res_fix):<17} | "
            f"{fmt_cell(ewma_out[1] if ewma_out else None):<17} | "
            f"{fmt_cell(naive_out[1] if naive_out else None):<17} | "
            f"{fmt_cell(adapt_out[1] if adapt_out else None):<17}"
        )

        row_rec: Dict[str, Any] = {
            "raid_key": rk_map[id(target)],
            "boss": target.boss_name,
            "n_hist": len(hist),
            "actual_seg": res_fix["actual_seg"],
            "actual_12k": res_fix["actual_12k"],
        }
        for tag, rdict in [
            ("fix06", res_fix),
            ("ewma", ewma_out[1] if ewma_out else None),
            ("naive", naive_out[1] if naive_out else None),
            ("adapt", adapt_out[1] if adapt_out else None),
        ]:
            if rdict is not None:
                row_rec[f"{tag}_plat_mae"] = round(rdict["plat_mae"], 1)
                row_rec[f"{tag}_12k_rank_err"] = round(rdict["rank_err_at_12k"], 1)
                row_rec[f"{tag}_cut_pt_err"] = round(rdict["cut_pt_err"], 0)
                row_rec[f"{tag}_cut_sec_err"] = round(rdict["cut_sec_err"], 2)
                row_rec[f"{tag}_seg_hit"] = rdict["seg_hit"]
        part_a_rows.append(row_rec)

    df_a = pd.DataFrame(part_a_rows)
    print("-" * len(hdr))
    print("  * 표기: 플래구간(5k~18k) 순위 MAE / 12,000위 컷 시간오차(초), '!'는 난이도 불일치")
    for tag, label in [("fix06", "Fix 0.60"), ("ewma", "Global EWMA"), ("naive", "Naive Mixed"), ("adapt", "Adaptive")]:
        col_mae = f"{tag}_plat_mae"
        col_r12 = f"{tag}_12k_rank_err"
        col_sec = f"{tag}_cut_sec_err"
        col_hit = f"{tag}_seg_hit"
        if col_mae in df_a.columns:
            print(
                f"  [평균 - {label:<11}] 플래구간 MAE: {df_a[col_mae].mean():6.0f}위 | "
                f"12k지점 등수오차: {df_a[col_r12].mean():6.0f}위 | "
                f"12k 컷 오차: {df_a[col_sec].mean():5.1f}초 (중앙값 {df_a[col_sec].median():4.1f}초) | "
                f"난이도 적중: {int(df_a[col_hit].sum())}/{len(df_a)}"
            )

    # -------------------------------------------------------------------------
    # PART B. 한섭 진행률 곡선 실측 + 실시간 스냅샷 보정(Live Calibration) 백테스트
    # -------------------------------------------------------------------------
    all_obs: List[Dict[str, Any]] = []
    for s in ta_seasons:
        all_obs.extend(extract_season_progress_obs(s, raw_docs[rk_map[id(s)]]))

    print("\n" + "=" * 112)
    print(" [PART B-1] KR Progress Curves p(h) = live_rank / final_rank (Top <=3k vs Plat 3k~20k)")
    print("=" * 112)
    for h in HOURS_GRID:
        bs = fit_banded_progress_stats(all_obs, h)
        top_s = f"{bs['top'][0]*100:5.1f}% (+/-{(math.exp(bs['top'][1])-1)*100:4.1f}%, n={bs['top'][2]})" if "top" in bs else "-"
        plat_s = f"{bs['plat'][0]*100:5.1f}% (+/-{(math.exp(bs['plat'][1])-1)*100:4.1f}%, n={bs['plat'][2]})" if "plat" in bs else "-"
        print(f"  -{h:2.0f}h | Top(<=3k): {top_s:<28} | Plat(3k~20k): {plat_s}")

    print("\n" + "=" * 112)
    print(" [PART B-2] Live Calibration Out-of-Sample Backtest (LOO Banded p(h) + Walk-Forward Prior)")
    print("=" * 112)

    live_rows: List[Dict[str, Any]] = []
    for target in ta_seasons[1:]:
        prior_m = wf_models.get(rk_map[id(target)])
        if prior_m is None:
            continue
        curves = build_curves(target)
        train_obs = [o for o in all_obs if o["raid_key"] != rk_map[id(target)]]

        base_res = evaluate_model_on_target(target, prior_m, curves, rank_scale=1.0)
        live_rows.append(
            {
                "raid_key": rk_map[id(target)],
                "boss": target.boss_name,
                "hours_left": 999.0,
                "scale": 1.0,
                "eb_w": 0.0,
                "plat_mae": base_res["plat_mae"],
                "rank_err_12k": base_res["rank_err_at_12k"],
                "cut_abs_pt": base_res["cut_abs_pt"],
                "cut_sec_err": base_res["cut_sec_err"],
                "seg_hit": base_res["seg_hit"],
                "pred_seg": base_res["pred_seg"],
                "actual_seg": base_res["actual_seg"],
            }
        )

        for h in HOURS_GRID:
            bs = fit_banded_progress_stats(train_obs, h)
            if not bs:
                continue
            est = estimate_live_rank_scale(
                target, raw_docs[rk_map[id(target)]], prior_m, curves, h, bs
            )
            if est is None:
                continue
            scale_by_seg, default_scale, eb_w, _, seg_obs_meta = est
            cal_res = evaluate_model_on_target(
                target,
                prior_m,
                curves,
                rank_scale=default_scale,
                scale_by_seg=scale_by_seg,
                seg_obs_meta=seg_obs_meta,
            )
            scale_factor = float(scale_by_seg.get(cal_res["actual_seg"], default_scale))
            live_rows.append(
                {
                    "raid_key": rk_map[id(target)],
                    "boss": target.boss_name,
                    "hours_left": h,
                    "scale": scale_factor,
                    "eb_w": eb_w,
                    "plat_mae": cal_res["plat_mae"],
                    "rank_err_12k": cal_res["rank_err_at_12k"],
                    "cut_abs_pt": cal_res["cut_abs_pt"],
                    "cut_sec_err": cal_res["cut_sec_err"],
                    "seg_hit": cal_res["seg_hit"],
                    "pred_seg": cal_res["pred_seg"],
                    "actual_seg": cal_res["actual_seg"],
                }
            )

    df_live = pd.DataFrame(live_rows)
    print(
        f"{'시점':<11} | {'표본':<4} | {'평균 EB가중':<10} | {'플래구간 MAE':<12} | "
        f"{'12k 등수오차':<12} | {'12k 컷 오차(초)':<16} | {'난이도 적중'}"
    )
    print("-" * 92)
    for h in [999.0] + HOURS_GRID:
        sub = df_live[df_live["hours_left"] == h]
        if sub.empty:
            continue
        lbl = "사전(스냅X)" if h == 999.0 else f"마감 {h:2.0f}h 전"
        print(
            f"{lbl:<11} | {len(sub):<4} | {sub['eb_w'].mean():8.2f}   | "
            f"{sub['plat_mae'].mean():8.0f}위   | {sub['rank_err_12k'].mean():8.0f}위   | "
            f"{sub['cut_sec_err'].mean():5.1f}s (중앙 {sub['cut_sec_err'].median():4.1f}s) | "
            f"{int(sub['seg_hit'].sum())}/{len(sub)}"
        )

    # 절벽 케이스(TA_083 비나) 시간대별 추적 상세 출력
    sub_binah = df_live[df_live["raid_key"] == "TA_083"]
    if not sub_binah.empty:
        print("\n[절벽 케이스 상세 추적: TA_083 비나 (실제 KR 12k = Torment 39,500,561 / JP 20k = Lunatic 52,667,385)]")
        for r in sub_binah.itertuples(index=False):
            lbl = "사전(스냅X)" if r.hours_left == 999.0 else f"마감 {r.hours_left:2.0f}h 전"
            hit_str = "OK" if r.seg_hit else f"MISS({r.pred_seg})"
            print(
                f"  {lbl:<11} | 보정배수 x{r.scale:.3f} (w={r.eb_w:.2f}) | "
                f"플래 MAE {r.plat_mae:5.0f}위 | 12k 등수오차 {r.rank_err_12k:5.0f}위 | "
                f"12k 컷 오차 {r.cut_abs_pt:>9,.0f}pt ({r.cut_sec_err:6.1f}s) | 난이도: {hit_str}"
            )

    # 리포트 저장
    print("\n[Per-Season Live Calibration: pre / 48h / 24h / 12h / 1h]")
    for rk_s, grp in df_live.groupby("raid_key"):
        parts = []
        for hh in (999.0, 48.0, 24.0, 12.0, 1.0):
            sub = grp[grp["hours_left"] == hh]
            lbl = "pre" if hh == 999.0 else f"{int(hh):>2}h"
            if sub.empty:
                parts.append(f"{lbl}: -")
            else:
                rr = sub.iloc[0]
                flg = "" if bool(rr["seg_hit"]) else f"!({str(rr['pred_seg'])[:3]})"
                parts.append(f"{lbl}: r12={rr['rank_err_12k']:4.0f} ({rr['cut_sec_err']:4.1f}s{flg})")
        print(f"  {rk_s} | " + " | ".join(parts))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_a.to_csv(args.out_dir / "part_a_preseason_rolling.csv", index=False, encoding="utf-8-sig")
    df_live.to_csv(args.out_dir / "part_b_live_calibration.csv", index=False, encoding="utf-8-sig")
    print(f"\n[리포트 저장 완료] {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()