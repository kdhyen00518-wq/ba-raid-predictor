from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares


# =============================================================================
# 1. 총력전·대결전 통합 데이터 구조
# =============================================================================
@dataclass(frozen=True)
class TierMeta:
    floor_score: float
    score_per_sec: float
    max_score: float


@dataclass(frozen=True)
class SegmentMeta:
    """
    총력전: segment_key="Torment", tier_counts={"Torment": 1}
    대결전: segment_key="T1_I2",   tier_counts={"Torment": 1, "Insane": 2}
    """
    segment_key: str
    tier_counts: Dict[str, int]
    floor_score: float

    def compute_delta_score(
        self,
        delta_t_by_tier: Dict[str, float],
        default_dt: float,
        tier_meta: Dict[str, TierMeta],
    ) -> float:
        return float(
            sum(
                cnt * delta_t_by_tier.get(t, default_dt) * tier_meta[t].score_per_sec
                for t, cnt in self.tier_counts.items()
            )
        )


@dataclass
class RaidSeasonData:
    season_id: int
    mode: str                                 # "TA"(총력전) 또는 "GA"(대결전)
    boss_name: str                            # 예: "비나", "호드", "고즈"
    armor_signature: str                      # TA: "중장갑" / GA: "T:경장갑" 등
    terrain: Optional[str]                    # "야외", "실내", "시가" (선택)
    tier_meta: Dict[str, TierMeta]
    segment_meta: Dict[str, SegmentMeta]
    jp_df: pd.DataFrame                       # columns: ["segment", "score", "rank"]
    kr_df: Optional[pd.DataFrame] = None      # 진행 중 타겟 시즌은 None 가능

    @property
    def ordered_segments(self) -> List[str]:
        return sorted(
            self.segment_meta.keys(),
            key=lambda k: self.segment_meta[k].floor_score,
            reverse=True,
        )


@dataclass(frozen=True)
class SelectedSeasonInfo:
    season_id: int
    boss_name: str
    armor_signature: str
    terrain: Optional[str]
    pool_role: str          # "RECENT_5", "SAME_BOSS_2", "BOTH"
    w_macro: float          # 1단계(alpha, beta) 가중치
    w_dt: float             # 2단계(delta_t) 가중치
    era_alpha: float        # 2단계에서 이 시즌에 고정 적용된 시대별 alpha
    era_beta: float         # 2단계에서 이 시즌에 고정 적용된 시대별 beta


# =============================================================================
# 2. 세그먼트별 로그-순위 PCHIP 보간기
# =============================================================================
class SegmentCurve:
    def __init__(
        self,
        scores: np.ndarray,
        ranks: np.ndarray,
        min_allowed_rank: float = 1.0,
    ) -> None:
        df = (
            pd.DataFrame({"score": scores, "rank": ranks})
            .groupby("score", as_index=False)["rank"]
            .max()
            .sort_values("score", ascending=True)
        )
        s = df["score"].to_numpy(dtype=float)
        r = np.minimum.accumulate(np.maximum(df["rank"].to_numpy(dtype=float), 1.0))

        self.scores = s
        self.ranks = r
        self.log_ranks = np.log(r)
        self.min_score = float(s[0])
        self.max_score = float(s[-1])
        self.worst_rank = float(r[0])
        self.best_rank = float(r[-1])
        self.min_allowed_rank = max(1.0, float(min_allowed_rank))

        if len(s) >= 2:
            self._pchip: Optional[PchipInterpolator] = PchipInterpolator(
                self.scores, self.log_ranks, extrapolate=False
            )
            self._right_slope = min(float(self._pchip.derivative()(self.max_score)), 0.0)
        else:
            self._pchip = None
            self._right_slope = 0.0

    def eval_log_rank(self, score: float) -> float:
        if self._pchip is None:
            return float(np.log(self.best_rank))
        if score <= self.min_score:
            return float(self.log_ranks[0])
        if score >= self.max_score:
            eff_best = max(self.min_allowed_rank, self.best_rank)
            if eff_best <= self.min_allowed_rank:
                return float(np.log(eff_best))
            log_floor = float(np.log(self.min_allowed_rank))
            return max(log_floor, float(np.log(eff_best) + self._right_slope * (score - self.max_score)))
        return max(0.0, float(self._pchip(score)))

    def eval_rank(self, score: float) -> float:
        return max(1.0, float(np.exp(self.eval_log_rank(score))))


def build_curves(season: RaidSeasonData) -> Dict[str, SegmentCurve]:
    grouped = {str(seg): grp for seg, grp in season.jp_df.groupby("segment")}
    ordered = [s for s in season.ordered_segments if s in grouped]
    for s in grouped:
        if s not in ordered:
            ordered.append(s)
    curves: Dict[str, SegmentCurve] = {}
    prev_worst: Optional[float] = None
    for seg in ordered:
        grp = grouped[seg]
        min_allowed = 1.0 if prev_worst is None else (prev_worst + 1.0)
        c = SegmentCurve(
            grp["score"].to_numpy(),
            grp["rank"].to_numpy(),
            min_allowed_rank=min_allowed,
        )
        curves[seg] = c
        prev_worst = c.worst_rank
    return curves


# =============================================================================
# 3. 타겟 맞춤형 2단계 분리 가중 예측기 (최근 5시즌 + 동일 보스·속성 최대 2시즌)
# =============================================================================
class AdaptiveRaidPredictor:
    def __init__(
        self,
        recent_k: int = 5,
        same_boss_k: int = 2,
        recent_decay: float = 0.80,
        same_boss_base_weight: float = 2.2,
        same_boss_decay: float = 0.65,
        terrain_match_bonus: float = 1.25,
        plat_focus_range: Tuple[float, float] = (5000.0, 18000.0),
        plat_focus_weight: float = 2.5,
        reg_beta: float = 0.08,
        reg_dt_to_meta: float = 0.12,
    ) -> None:
        self.recent_k = recent_k
        self.same_boss_k = same_boss_k
        self.recent_decay = recent_decay
        self.same_boss_base_weight = same_boss_base_weight
        self.same_boss_decay = same_boss_decay
        self.terrain_match_bonus = terrain_match_bonus
        self.plat_focus_range = plat_focus_range
        self.plat_focus_weight = plat_focus_weight
        self.reg_beta = reg_beta
        self.reg_dt_to_meta = reg_dt_to_meta

        # 학습 결과 파라미터
        self.alpha: float = 0.5
        self.beta: float = 1.0
        self.delta_t_by_tier: Dict[str, float] = {}
        self.meta_delta_t_by_tier: Dict[str, float] = {}
        self.default_delta_t: float = 0.0
        self.selected_info: List[SelectedSeasonInfo] = []

    def _fit_joint_subset(
        self,
        weighted_seasons: List[Tuple[RaidSeasonData, float]],
    ) -> Tuple[float, float, Dict[str, float]]:
        """주어진 (시즌, 가중치) 리스트로 (alpha, beta, delta_t_by_tier) 공동 추정."""
        seen_tiers = sorted(
            {
                t
                for s, _ in weighted_seasons
                if s.kr_df is not None
                for seg in s.kr_df["segment"].unique()
                if seg in s.segment_meta and seg in set(s.jp_df["segment"].unique())
                for t in s.segment_meta[seg].tier_counts.keys()
            }
        )
        tier_to_idx = {t: i for i, t in enumerate(seen_tiers)}
        n_tiers = len(seen_tiers)

        obs = []
        lo, hi = self.plat_focus_range
        for season, s_weight in weighted_seasons:
            if season.kr_df is None or s_weight <= 0.0:
                continue
            curves = build_curves(season)
            for row in season.kr_df.itertuples(index=False):
                seg = str(row.segment)
                if seg not in curves or seg not in season.segment_meta:
                    continue
                s_meta = season.segment_meta[seg]
                w_vec = np.zeros(n_tiers, dtype=float)
                for t, cnt in s_meta.tier_counts.items():
                    if t in tier_to_idx:
                        w_vec[tier_to_idx[t]] = cnt * season.tier_meta[t].score_per_sec

                kr_r = float(row.rank)
                rank_w = self.plat_focus_weight if (lo <= kr_r <= hi) else 1.0
                obs.append(
                    (
                        curves[seg],
                        w_vec,
                        float(row.score),
                        float(np.log(max(kr_r, 1.0))),
                        float(np.sqrt(s_weight * rank_w)),
                    )
                )

        if not obs:
            return 0.5, 1.0, {}

        tier_w_sum = np.zeros(n_tiers, dtype=float)
        for _, w_vec, _, _, sqrt_w in obs:
            w2 = sqrt_w * sqrt_w
            for j in range(n_tiers):
                if w_vec[j] > 0.0:
                    tier_w_sum[j] += w2

        x0 = np.array([np.log(0.5), 0.95] + [2.0] * n_tiers, dtype=float)
        lb = np.array([np.log(0.01), 0.55] + [-8.0] * n_tiers, dtype=float)
        ub = np.array([np.log(50.0), 1.45] + [15.0] * n_tiers, dtype=float)

        def residuals(params: np.ndarray) -> np.ndarray:
            log_a, b, dts = params[0], params[1], params[2:]
            res = np.empty(len(obs) + 1 + n_tiers, dtype=float)
            for i, (curve, w_vec, score, log_kr_r, sqrt_w) in enumerate(obs):
                jp_log_r = curve.eval_log_rank(score - float(np.dot(dts, w_vec)))
                res[i] = sqrt_w * ((log_a + b * jp_log_r) - log_kr_r)
            off = len(obs)
            res[off] = np.sqrt(self.reg_beta) * (b - 1.0)
            for j, dt in enumerate(dts):
                reg_w = max(0.02, 0.03 * tier_w_sum[j])
                res[off + 1 + j] = np.sqrt(reg_w) * (dt / 10.0)
            return res

        opt = least_squares(residuals, x0=x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.10)
        alpha = float(np.exp(opt.x[0]))
        beta = float(opt.x[1])
        dt_map = {t: float(opt.x[2 + i]) for i, t in enumerate(seen_tiers)}
        return alpha, beta, dt_map

    def _estimate_era_macro(
        self,
        mode_history: List[RaidSeasonData],
        target_idx: int,
    ) -> Tuple[float, float]:
        """
        과거 동일 보스 시즌(target_idx)이 열렸던 당시 시대의 (alpha_era, beta_era) 추정.
        자기 자신(target_idx)을 제외한 가장 가까운 주변 recent_k개 과거 시즌만 사용해
        미래 데이터 누수와 공선성을 모두 방지합니다.
        """
        neighbors = [
            (abs(j - target_idx), j, s)
            for j, s in enumerate(mode_history)
            if j != target_idx and s.kr_df is not None
        ]
        neighbors.sort(key=lambda x: (x[0], -x[1]))
        picked = neighbors[: self.recent_k]

        if not picked:
            return self.alpha, self.beta

        weighted_neighbors = [
            (s, self.recent_decay ** max(dist - 1, 0))
            for dist, _, s in picked
        ]
        era_alpha, era_beta, _ = self._fit_joint_subset(weighted_neighbors)
        return era_alpha, era_beta

    def fit_for_target(
        self,
        history: List[RaidSeasonData],
        target_season: RaidSeasonData,
    ) -> "AdaptiveRaidPredictor":
        """
        타겟 시즌에 맞춰:
        1) 동일 모드 최근 5시즌으로 (alpha_now, beta_now, dt_meta) 추정
        2) 동일 (보스, 속성) 최근 최대 2시즌에 시대별 (alpha_era, beta_era)를 고정해
           보스 특화 delta_t를 정밀 업데이트
        """
        # 동일 모드(TA 또는 GA) & KR 결과가 존재하는 과거 시즌만 시간순 정렬
        mode_history = sorted(
            [s for s in history if s.mode == target_season.mode and s.kr_df is not None],
            key=lambda s: s.season_id,
        )
        if not mode_history:
            raise ValueError(f"모드 '{target_season.mode}'의 학습 가능한 과거 시즌 데이터가 없습니다.")

        id_to_idx = {s.season_id: idx for idx, s in enumerate(mode_history)}

        # --- 풀 A: 최근 5개 시즌 (최신순 가중 감쇠) ---
        recent_seasons = mode_history[-self.recent_k :]
        recent_weights: Dict[int, float] = {}
        n_rec = len(recent_seasons)
        for i, s in enumerate(recent_seasons):
            age = n_rec - 1 - i  # 가장 최근 시즌 age=0 -> weight=1.0
            recent_weights[s.season_id] = float(self.recent_decay ** age)

        # --- 풀 B: 동일 (보스, 속성) 최근 최대 2개 시즌 ---
        same_boss_all = [
            s
            for s in mode_history
            if s.boss_name == target_season.boss_name
            and s.armor_signature == target_season.armor_signature
        ]
        same_boss_seasons = same_boss_all[-self.same_boss_k :]
        same_boss_weights: Dict[int, float] = {}
        n_same = len(same_boss_seasons)
        for i, s in enumerate(same_boss_seasons):
            recency_rank = n_same - 1 - i  # 가장 최근 동일 보스 = 0, 그 이전 = 1
            w = self.same_boss_base_weight * (self.same_boss_decay ** recency_rank)
            # 지형까지 일치하면 추가 가중치 부여
            if (
                target_season.terrain is not None
                and s.terrain is not None
                and s.terrain == target_season.terrain
            ):
                w *= self.terrain_match_bonus
            same_boss_weights[s.season_id] = float(w)

        # === 1단계: 최근 5시즌으로 현재 시대의 거시 파라미터 (alpha_now, beta_now, dt_meta) 추정 ===
        alpha_now, beta_now, dt_meta = self._fit_joint_subset(
            [(s, recent_weights[s.season_id]) for s in recent_seasons]
        )
        self.alpha = alpha_now
        self.beta = beta_now
        self.meta_delta_t_by_tier = dict(dt_meta)

        # === 2단계: 최근 5시즌 + 시대 보정된 동일 보스 2시즌으로 delta_t 정밀 추정 ===
        union_ids = sorted(set(recent_weights.keys()) | set(same_boss_weights.keys()))
        id_to_season = {s.season_id: s for s in mode_history}

        stage2_items = []
        selected_logs: List[SelectedSeasonInfo] = []

        for sid in union_ids:
            s = id_to_season[sid]
            in_rec = sid in recent_weights
            in_same = sid in same_boss_weights

            w_macro = recent_weights.get(sid, 0.0)
            w_dt = recent_weights.get(sid, 0.0) + same_boss_weights.get(sid, 0.0)

            # 최근 5시즌 안에 포함되면 현재 시대 (alpha_now, beta_now) 사용
            # 오래된 동일 보스 시즌이면 그 시즌이 열렸던 당시 시대의 (alpha_era, beta_era) 사용
            if in_rec:
                era_a, era_b = alpha_now, beta_now
            else:
                era_a, era_b = self._estimate_era_macro(mode_history, id_to_idx[sid])

            role = "BOTH" if (in_rec and in_same) else ("RECENT_5" if in_rec else "SAME_BOSS_2")
            stage2_items.append((s, w_dt, era_a, era_b))
            selected_logs.append(
                SelectedSeasonInfo(
                    season_id=s.season_id,
                    boss_name=s.boss_name,
                    armor_signature=s.armor_signature,
                    terrain=s.terrain,
                    pool_role=role,
                    w_macro=round(w_macro, 3),
                    w_dt=round(w_dt, 3),
                    era_alpha=round(era_a, 3),
                    era_beta=round(era_b, 3),
                )
            )

        self.selected_info = selected_logs

        # 동일 보스 매칭이 아예 없으면 1단계 결과를 그대로 사용
        if not same_boss_seasons:
            self.delta_t_by_tier = dict(dt_meta)
            self.default_delta_t = float(np.mean(list(dt_meta.values()))) if dt_meta else 0.0
            return self

        # 2단계에서 추정할 난이도 목록 (최근 5 + 동일 보스 2 합집합)
        seen_tiers = sorted(
            {
                t
                for s, _, _, _ in stage2_items
                for seg in s.kr_df["segment"].unique()
                if seg in s.segment_meta and seg in set(s.jp_df["segment"].unique())
                for t in s.segment_meta[seg].tier_counts.keys()
            }
        )
        tier_to_idx = {t: i for i, t in enumerate(seen_tiers)}
        n_tiers = len(seen_tiers)
        meta_default = float(np.mean(list(dt_meta.values()))) if dt_meta else 5.0
        dt_prior_vec = np.array([dt_meta.get(t, meta_default) for t in seen_tiers], dtype=float)

        obs2 = []
        lo, hi = self.plat_focus_range
        for s, w_dt, era_a, era_b in stage2_items:
            curves = build_curves(s)
            log_era_a = float(np.log(era_a))
            for row in s.kr_df.itertuples(index=False):
                seg = str(row.segment)
                if seg not in curves or seg not in s.segment_meta:
                    continue
                s_meta = s.segment_meta[seg]
                w_vec = np.zeros(n_tiers, dtype=float)
                for t, cnt in s_meta.tier_counts.items():
                    if t in tier_to_idx:
                        w_vec[tier_to_idx[t]] = cnt * s.tier_meta[t].score_per_sec

                kr_r = float(row.rank)
                rank_w = self.plat_focus_weight if (lo <= kr_r <= hi) else 1.0
                obs2.append(
                    (
                        curves[seg],
                        w_vec,
                        float(row.score),
                        float(np.log(max(kr_r, 1.0))),
                        log_era_a,
                        era_b,
                        float(np.sqrt(w_dt * rank_w)),
                    )
                )

        tier_w_sum2 = np.zeros(n_tiers, dtype=float)
        for _, w_vec, _, _, _, _, sqrt_w in obs2:
            w2 = sqrt_w * sqrt_w
            for j in range(n_tiers):
                if w_vec[j] > 0.0:
                    tier_w_sum2[j] += w2

        dt_prior_clipped = np.clip(dt_prior_vec, -8.0, 15.0)

        def residuals_stage2(dts: np.ndarray) -> np.ndarray:
            res = np.empty(len(obs2) + n_tiers, dtype=float)
            for i, (curve, w_vec, score, log_kr_r, log_era_a, era_b, sqrt_w) in enumerate(obs2):
                jp_log_r = curve.eval_log_rank(score - float(np.dot(dts, w_vec)))
                res[i] = sqrt_w * ((log_era_a + era_b * jp_log_r) - log_kr_r)
            # 1단계 메타 평균 dt_meta 방향으로의 관측량 비례 수축(과적합·폭주 방지)
            for j in range(n_tiers):
                reg_w = max(self.reg_dt_to_meta, 0.03 * tier_w_sum2[j])
                res[len(obs2) + j] = np.sqrt(reg_w) * ((dts[j] - dt_prior_clipped[j]) / 10.0)
            return res

        opt2 = least_squares(
            residuals_stage2,
            x0=dt_prior_clipped,
            bounds=(np.full(n_tiers, -8.0), np.full(n_tiers, 15.0)),
            loss="soft_l1",
            f_scale=0.10,
        )

        self.delta_t_by_tier = {t: float(opt2.x[i]) for i, t in enumerate(seen_tiers)}
        self.default_delta_t = float(np.mean(opt2.x)) if n_tiers else meta_default
        return self

    def explain_selected_weights(self) -> pd.DataFrame:
        """어떤 과거 시즌이 어떤 가중치와 시대별 alpha로 반영되었는지 표로 반환."""
        return pd.DataFrame([vars(x) for x in self.selected_info])

    def infer_segment(self, season: RaidSeasonData, score: float) -> str:
        for seg in season.ordered_segments:
            if score >= season.segment_meta[seg].floor_score:
                return seg
        return season.ordered_segments[-1]

    def predict_rank(
        self,
        season: RaidSeasonData,
        score: float,
        segment: Optional[str] = None,
        curves: Optional[Dict[str, SegmentCurve]] = None,
    ) -> float:
        c_map = curves if curves is not None else build_curves(season)
        seg = segment if segment is not None else self.infer_segment(season, score)
        s_meta = season.segment_meta[seg]
        delta_s = s_meta.compute_delta_score(self.delta_t_by_tier, self.default_delta_t, season.tier_meta)
        jp_r = c_map[seg].eval_rank(score - delta_s)
        return max(1.0, float(self.alpha * (jp_r ** self.beta)))

    def predict_cutoff_score(
        self,
        season: RaidSeasonData,
        target_rank: float = 12000.0,
    ) -> Tuple[str, float]:
        c_map = build_curves(season)
        segs = [s for s in season.ordered_segments if s in c_map]
        prev_seg: Optional[str] = None

        for seg in segs:
            curve = c_map[seg]
            s_meta = season.segment_meta[seg]
            delta_s = s_meta.compute_delta_score(self.delta_t_by_tier, self.default_delta_t, season.tier_meta)
            p_sum = sum(cnt * season.tier_meta[t].score_per_sec for t, cnt in s_meta.tier_counts.items())

            low_s = max(s_meta.floor_score, curve.min_score + delta_s)
            high_s = curve.max_score + max(0.0, delta_s) + 30.0 * p_sum

            r_low = self.predict_rank(season, low_s, segment=seg, curves=c_map)
            r_high = self.predict_rank(season, high_s, segment=seg, curves=c_map)

            if target_rank < r_high and prev_seg is not None:
                return prev_seg, season.segment_meta[prev_seg].floor_score

            if r_high <= target_rank <= r_low:
                if abs(r_low - target_rank) < 1e-6:
                    return seg, low_s
                if abs(r_high - target_rank) < 1e-6:
                    return seg, high_s
                cut_s = brentq(
                    lambda sc: self.predict_rank(season, sc, segment=seg, curves=c_map) - target_rank,
                    low_s,
                    high_s,
                )
                return seg, float(cut_s)
            prev_seg = seg

        last_seg = segs[-1]
        return last_seg, season.segment_meta[last_seg].floor_score


# =============================================================================
# 4. 비교용 모델 2종 (① 전체 EWMA / ② 단순 가중 혼합) + 롤링 백테스트
# =============================================================================
def fit_naive_mixed(
    history: List[RaidSeasonData],
    target_season: RaidSeasonData,
    recent_k: int = 5,
    same_boss_k: int = 2,
) -> AdaptiveRaidPredictor:
    """
    [비교군 ②] 시대 분리 없이 최근 5시즌과 오래된 동일 보스 2시즌을
    단일 공동 최적화(alpha, beta, dt 동시 학습)에 섞었을 때의 부작용 확인용.
    """
    model = AdaptiveRaidPredictor(recent_k=recent_k, same_boss_k=same_boss_k)
    mode_hist = sorted(
        [s for s in history if s.mode == target_season.mode and s.kr_df is not None],
        key=lambda s: s.season_id,
    )
    rec = mode_hist[-recent_k:]
    same = [
        s
        for s in mode_hist
        if s.boss_name == target_season.boss_name and s.armor_signature == target_season.armor_signature
    ][-same_boss_k:]

    weights: Dict[int, float] = {}
    for i, s in enumerate(rec):
        weights[s.season_id] = weights.get(s.season_id, 0.0) + (0.80 ** (len(rec) - 1 - i))
    for i, s in enumerate(same):
        weights[s.season_id] = weights.get(s.season_id, 0.0) + 2.2 * (0.65 ** (len(same) - 1 - i))

    id_to_s = {s.season_id: s for s in mode_hist}
    a, b, dts = model._fit_joint_subset([(id_to_s[sid], w) for sid, w in weights.items()])
    model.alpha, model.beta, model.delta_t_by_tier = a, b, dts
    model.default_delta_t = float(np.mean(list(dts.values()))) if dts else 0.0
    return model


def fit_global_ewma(history: List[RaidSeasonData], target_season: RaidSeasonData) -> AdaptiveRaidPredictor:
    """[비교군 ①] 보스 구분 없이 전체 과거 시즌에 일괄 EWMA 적용."""
    model = AdaptiveRaidPredictor()
    mode_hist = sorted(
        [s for s in history if s.mode == target_season.mode and s.kr_df is not None],
        key=lambda s: s.season_id,
    )
    n = len(mode_hist)
    weighted = [(s, 0.82 ** (n - 1 - i)) for i, s in enumerate(mode_hist)]
    a, b, dts = model._fit_joint_subset(weighted)
    model.alpha, model.beta, model.delta_t_by_tier = a, b, dts
    model.default_delta_t = float(np.mean(list(dts.values()))) if dts else 0.0
    return model


def generate_drifting_meta_seasons(n_seasons: int = 18, seed: int = 2026) -> List[RaidSeasonData]:
    """
    현실적인 18개 총력전 시즌 시뮬레이션:
    - 시간이 지남에 따라 KR/JP 인구 비율(alpha)이 0.42 -> 0.64로 크게 변동(중간 페스 유입 점프 포함)
    - 보스·속성별로 고유한 미래시 단축 시간(delta_t) 편차가 존재
      (예: 크리 리트형 비나 +14.5초 vs 기믹 수행형 호드 +2.5초)
    """
    rng = np.random.default_rng(seed)
    boss_pool = [
        ("비나", "중장갑", "야외", 14.5, 9.0),
        ("호드", "중장갑", "시가", 2.5, 2.0),
        ("고즈", "특수장갑", "실내", 6.0, 4.0),
        ("예로니무스", "경장갑", "시가", 11.5, 7.0),
        ("시로쿠로", "특수장갑", "시가", 13.0, 8.0),
        ("헤세드", "중장갑", "야외", 4.5, 3.0),
    ]

    seasons: List[RaidSeasonData] = []
    for i in range(n_seasons):
        sid = 65 + i
        boss, armor, base_terrain, boss_dt_tor, boss_dt_ins = boss_pool[i % len(boss_pool)]
        terrain = base_terrain if (i % 12 < 6) else ("실내" if base_terrain == "야외" else base_terrain)

        p_tor = 2880.0 if boss in ("비나", "예로니무스", "시로쿠로") else 5760.0
        p_ins = p_tor * (2.0 / 3.0)

        tier_meta = {
            "Torment": TierMeta(38_176_000.0, p_tor, 40_000_000.0),
            "Insane": TierMeta(25_856_000.0, p_ins, 27_800_000.0),
        }
        seg_meta = {
            "Torment": SegmentMeta("Torment", {"Torment": 1}, 38_176_000.0),
            "Insane": SegmentMeta("Insane", {"Insane": 1}, 25_856_000.0),
        }

        jp_tor_clear = int(rng.integers(20000, 32000))
        jp_tor_r = np.array([1, 50, 300, 1000, 3000, 6000, 10000, 15000, 20000, jp_tor_clear])
        jp_tor_r = np.unique(jp_tor_r[jp_tor_r <= jp_tor_clear])
        tor_t = 140.0 + 170.0 * ((jp_tor_r / jp_tor_clear) ** 1.40)
        jp_tor_s = 39_950_000.0 - tor_t * p_tor

        jp_ins_r = np.array([jp_tor_clear + 1, 40000, 65000, 95000])
        jp_ins_r = jp_ins_r[jp_ins_r > jp_tor_clear]
        ins_t = 95.0 + 150.0 * (((jp_ins_r - jp_tor_clear) / (95000 - jp_tor_clear)) ** 1.25)
        jp_ins_s = 27_800_000.0 - ins_t * p_ins

        jp_df = pd.DataFrame(
            {
                "segment": ["Torment"] * len(jp_tor_r) + ["Insane"] * len(jp_ins_r),
                "score": np.concatenate([jp_tor_s, jp_ins_s]),
                "rank": np.concatenate([jp_tor_r, jp_ins_r]),
            }
        )

        # 시대에 따른 서버 인구 변화 (9시즌 이후 페스 유입으로 KR 비중 점프)
        fes_jump = 0.09 if i >= 9 else 0.0
        true_alpha = 0.42 + 0.008 * i + fes_jump + rng.normal(0.0, 0.012)
        true_beta = 0.91
        true_dt = {
            "Torment": boss_dt_tor + rng.normal(0.0, 0.9),
            "Insane": boss_dt_ins + rng.normal(0.0, 0.7),
        }

        kr_rows = []
        for seg, jr_arr, js_arr, p_s in [
            ("Torment", jp_tor_r, jp_tor_s, p_tor),
            ("Insane", jp_ins_r, jp_ins_s, p_ins),
        ]:
            for jr in np.geomspace(jr_arr[0], jr_arr[-1], 8):
                kr_r = max(1.0, true_alpha * (jr ** true_beta) * np.exp(rng.normal(0.0, 0.018)))
                jp_s = float(np.interp(np.log(jr), np.log(jr_arr), js_arr))
                kr_rows.append({"segment": seg, "score": jp_s + true_dt[seg] * p_s, "rank": round(kr_r)})

        # 플래컷(12,000위) 정밀 검증 포인트 추가
        jr_12k = (12000.0 / true_alpha) ** (1.0 / true_beta)
        if jr_12k <= jp_tor_clear:
            jp_s_12k = float(np.interp(np.log(jr_12k), np.log(jp_tor_r), jp_tor_s))
            kr_rows.append({"segment": "Torment", "score": jp_s_12k + true_dt["Torment"] * p_tor, "rank": 12000})

        kr_df = pd.DataFrame(kr_rows).sort_values("rank").reset_index(drop=True)
        seasons.append(
            RaidSeasonData(
                season_id=sid,
                mode="TA",
                boss_name=boss,
                armor_signature=armor,
                terrain=terrain,
                tier_meta=tier_meta,
                segment_meta=seg_meta,
                jp_df=jp_df,
                kr_df=kr_df,
            )
        )
    return seasons


if __name__ == "__main__":
    seasons = generate_drifting_meta_seasons(n_seasons=18, seed=2026)

    # 시즌 12 ~ 18 구간(동일 보스 2회 이상 누적된 시점) 롤링 백테스트
    rows = []
    for t in range(12, len(seasons)):
        hist = seasons[:t]
        target = seasons[t]

        m_global = fit_global_ewma(hist, target)
        m_naive = fit_naive_mixed(hist, target, recent_k=5, same_boss_k=2)
        m_adapt = AdaptiveRaidPredictor(recent_k=5, same_boss_k=2).fit_for_target(hist, target)

        actual_12k = float(
            target.kr_df.iloc[(target.kr_df["rank"] - 12000.0).abs().argsort()[:1]]["score"].iloc[0]
        )
        p_tor = target.tier_meta["Torment"].score_per_sec

        def eval_err(m: AdaptiveRaidPredictor) -> Tuple[float, float]:
            curves = build_curves(target)
            preds = [
                m.predict_rank(target, float(r.score), segment=str(r.segment), curves=curves)
                for r in target.kr_df.itertuples(index=False)
            ]
            actuals = target.kr_df["rank"].to_numpy(dtype=float)
            preds_arr = np.array(preds)
            plat_mask = (actuals >= 5000) & (actuals <= 18000)
            plat_mae = float(np.mean(np.abs(preds_arr[plat_mask] - actuals[plat_mask])))
            _, pred_12k = m.predict_cutoff_score(target, 12000.0)
            cut_sec_err = abs(pred_12k - actual_12k) / p_tor
            return plat_mae, cut_sec_err

        g_mae, g_sec = eval_err(m_global)
        n_mae, n_sec = eval_err(m_naive)
        a_mae, a_sec = eval_err(m_adapt)

        rows.append(
            {
                "season": target.season_id,
                "boss": f"{target.boss_name}({target.armor_signature})",
                "Global_PlatMAE": round(g_mae, 1),
                "NaiveMix_PlatMAE": round(n_mae, 1),
                "Decoupled_PlatMAE": round(a_mae, 1),
                "Global_Cut(s)": round(g_sec, 2),
                "NaiveMix_Cut(s)": round(n_sec, 2),
                "Decoupled_Cut(s)": round(a_sec, 2),
            }
        )

    bt = pd.DataFrame(rows)
    print("=== [1] 롤링 백테스트 비교 (인구 변동 + 보스별 단축 편차 환경) ===")
    print(bt.to_string(index=False))

    print("\n=== [2] 평균 오차 요약 ===")
    print(f"① 전체 EWMA           | 플래 MAE: {bt['Global_PlatMAE'].mean():6.1f}위 | 플래컷 오차: {bt['Global_Cut(s)'].mean():.2f}초")
    print(f"② 단순 혼합(5+2)      | 플래 MAE: {bt['NaiveMix_PlatMAE'].mean():6.1f}위 | 플래컷 오차: {bt['NaiveMix_Cut(s)'].mean():.2f}초")
    print(f"③ 2단계 분리(5+2)     | 플래 MAE: {bt['Decoupled_PlatMAE'].mean():6.1f}위 | 플래컷 오차: {bt['Decoupled_Cut(s)'].mean():.2f}초")

    # 마지막 시즌에 대해 실제 선택된 과거 시즌과 가중치·시대별 alpha 투명하게 확인
    last_target = seasons[-1]
    final_m = AdaptiveRaidPredictor(recent_k=5, same_boss_k=2).fit_for_target(seasons[:-1], last_target)
    print(f"\n=== [3] 타겟 시즌({last_target.season_id} {last_target.boss_name}-{last_target.armor_signature}) 선택 풀 내역 ===")
    print(final_m.explain_selected_weights().to_string(index=False))
    print(
        f"\n최종 추정 파라미터: alpha={final_m.alpha:.3f}, beta={final_m.beta:.3f}, "
        f"dt_meta={ {k: round(v, 2) for k, v in final_m.meta_delta_t_by_tier.items()} } "
        f"-> dt_boss={ {k: round(v, 2) for k, v in final_m.delta_t_by_tier.items()} }"
    )