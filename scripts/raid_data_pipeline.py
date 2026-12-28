from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import jsonschema  # 선택적 설치: pip install jsonschema
except ImportError:
    jsonschema = None

# adaptive_raid_predictor.py의 데이터 구조와 1:1 호환
TIER_PRIORITY = ["Lunatic", "Torment", "Insane", "Extreme", "Hardcore", "VeryHard", "Hard", "Normal"]
TIER_SHORT = {
    "Lunatic": "L", "Torment": "T", "Insane": "I", "Extreme": "E",
    "Hardcore": "Hc", "VeryHard": "Vh", "Hard": "H", "Normal": "N",
}
ARMOR_CANONICAL_ORDER = ["경장갑", "중장갑", "특수장갑", "탄력장갑"]
VALID_TERRAINS = {"야외", "실내", "시가"}


@dataclass(frozen=True)
class TierMeta:
    floor_score: float
    score_per_sec: float
    max_score: float


@dataclass(frozen=True)
class SegmentMeta:
    segment_key: str
    tier_counts: Dict[str, int]
    floor_score: float
    max_score: float


@dataclass
class RaidSeasonData:
    raid_key: str
    season_id: int
    mode: str
    boss_name: str
    armor_signature: str
    terrain: Optional[str]
    is_legacy_rules: bool
    kr_status: str
    tier_meta: Dict[str, TierMeta]
    segment_meta: Dict[str, SegmentMeta]
    jp_df: pd.DataFrame
    kr_df: Optional[pd.DataFrame] = None
    jp_sub_dfs: Optional[Dict[str, pd.DataFrame]] = None

    @property
    def ordered_segments(self) -> List[str]:
        return sorted(
            self.segment_meta.keys(),
            key=lambda k: self.segment_meta[k].floor_score,
            reverse=True,
        )


@dataclass(frozen=True)
class ValidationIssue:
    severity: str   # "ERROR" | "WARNING"
    file: str
    path: str
    message: str


# =============================================================================
# 1. 정규화 유틸리티
# =============================================================================
def canonical_armor_signature(mode: str, armor_config: Dict[str, str]) -> str:
    """
    AdaptiveRaidPredictor의 동일 보스·속성 매칭이 오타로 깨지지 않도록
    표준 armor_signature 문자열 생성.
    - TA: "중장갑"
    - GA: 최고 개방 난이도 기준으로 "T:경장갑+중장갑" (ARMOR_CANONICAL_ORDER 고정 정렬)
    """
    if mode == "TA":
        return next(iter(armor_config.keys()))

    best_tier_idx = min(TIER_PRIORITY.index(t) for t in armor_config.values())
    best_tier = TIER_PRIORITY[best_tier_idx]
    top_armors = [
        a for a in ARMOR_CANONICAL_ORDER
        if armor_config.get(a) == best_tier
    ]
    return f"{TIER_SHORT[best_tier]}:{'+'.join(top_armors)}"


def resolve_tier_meta(
    boss_entry: Dict[str, Any],
    tier_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, TierMeta]:
    merged = dict(boss_entry.get("default_tiers", {}))
    if tier_overrides:
        merged.update(tier_overrides)
    return {
        t: TierMeta(
            floor_score=float(v["floor_score"]),
            score_per_sec=float(v["score_per_sec"]),
            max_score=float(v["max_score"]),
        )
        for t, v in merged.items()
    }


def resolve_segment_meta(
    raw_segments: Dict[str, Any],
    tier_meta: Dict[str, TierMeta],
) -> Dict[str, SegmentMeta]:
    out: Dict[str, SegmentMeta] = {}
    for seg_key, spec in raw_segments.items():
        tc: Dict[str, int] = {str(k): int(v) for k, v in spec["tier_counts"].items()}
        calc_floor = sum(cnt * tier_meta[t].floor_score for t, cnt in tc.items())
        calc_max = sum(cnt * tier_meta[t].max_score for t, cnt in tc.items())
        out[seg_key] = SegmentMeta(
            segment_key=seg_key,
            tier_counts=tc,
            floor_score=float(spec.get("floor_score", calc_floor)),
            max_score=float(spec.get("max_score", calc_max)),
        )
    return out


# =============================================================================
# 2. 데이터 무결성 검증 엔진
# =============================================================================
class RaidDataValidator:
    def __init__(
        self,
        bosses_path: Path,
        seasons_dir: Path,
        schemas_dir: Optional[Path] = None,
        min_pchip_points: int = 6,
        banwave_warn_pct: float = 0.03,
    ) -> None:
        self.bosses_path = bosses_path
        self.seasons_dir = seasons_dir
        self.schemas_dir = schemas_dir
        self.min_pchip_points = min_pchip_points
        self.banwave_warn_pct = banwave_warn_pct
        self.issues: List[ValidationIssue] = []

    def _add(self, severity: str, file: str, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(severity, file, path, message))

    def _run_jsonschema(self, instance: Any, schema_name: str, file_label: str) -> None:
        if jsonschema is None or self.schemas_dir is None:
            return
        schema_file = self.schemas_dir / schema_name
        if not schema_file.exists():
            return
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(schema)
        for err in validator.iter_errors(instance):
            loc = ".".join(str(p) for p in err.absolute_path) or "$"
            self._add("ERROR", file_label, loc, f"[Schema] {err.message}")

    def validate_all(self) -> List[ValidationIssue]:
        self.issues.clear()

        if not self.bosses_path.exists():
            self._add("ERROR", str(self.bosses_path), "$", "bosses.json 파일이 존재하지 않습니다.")
            return self.issues

        bosses_doc = json.loads(self.bosses_path.read_text(encoding="utf-8"))
        self._run_jsonschema(bosses_doc, "bosses.schema.json", self.bosses_path.name)
        bosses_map: Dict[str, Any] = bosses_doc.get("bosses", {})
        self._validate_bosses(bosses_map)

        seen_mode_season: Dict[Tuple[str, int], str] = {}
        seen_raid_keys: Dict[str, str] = {}

        for fpath in sorted(self.seasons_dir.glob("*.json")):
            doc = json.loads(fpath.read_text(encoding="utf-8"))
            self._run_jsonschema(doc, "season.schema.json", fpath.name)
            self._validate_season_doc(doc, fpath.name, bosses_map, seen_mode_season, seen_raid_keys)

        return self.issues

    def _validate_bosses(self, bosses_map: Dict[str, Any]) -> None:
        fname = self.bosses_path.name
        for boss_id, b in bosses_map.items():
            tiers = b.get("default_tiers", {})
            prev_floor = None
            prev_tier = None
            for t in TIER_PRIORITY:
                if t not in tiers:
                    continue
                tm = tiers[t]
                fl, ps, mx = float(tm["floor_score"]), float(tm["score_per_sec"]), float(tm["max_score"])
                if not (0 <= fl < mx):
                    self._add("ERROR", fname, f"bosses.{boss_id}.{t}", f"floor_score({fl})는 max_score({mx})보다 작아야 합니다.")
                if ps <= 0:
                    self._add("ERROR", fname, f"bosses.{boss_id}.{t}", "score_per_sec는 양수여야 합니다.")
                if prev_floor is not None and fl >= prev_floor:
                    self._add(
                        "ERROR", fname, f"bosses.{boss_id}.{t}",
                        f"하위 난이도({t}) floor_score({fl})가 상위 난이도({prev_tier})({prev_floor}) 이상입니다.",
                    )
                prev_floor, prev_tier = fl, t

    def _validate_season_doc(
        self,
        doc: Dict[str, Any],
        fname: str,
        bosses_map: Dict[str, Any],
        seen_mode_season: Dict[Tuple[str, int], str],
        seen_raid_keys: Dict[str, str],
    ) -> None:
        # 1) 기본 메타 & 중복 키 검사
        mode = doc.get("mode")
        sid = doc.get("season_id")
        rkey = doc.get("raid_key", "")
        boss_id = doc.get("boss_id")

        if mode not in ("TA", "GA"):
            self._add("ERROR", fname, "mode", f"mode는 'TA' 또는 'GA'여야 합니다: {mode}")
            return

        if (mode, sid) in seen_mode_season:
            self._add("ERROR", fname, "season_id", f"중복 시즌 ({mode}, {sid}) - 기존 파일: {seen_mode_season[(mode, sid)]}")
        else:
            seen_mode_season[(mode, sid)] = fname

        if rkey in seen_raid_keys:
            self._add("ERROR", fname, "raid_key", f"중복 raid_key '{rkey}' - 기존 파일: {seen_raid_keys[rkey]}")
        else:
            seen_raid_keys[rkey] = fname

        if boss_id not in bosses_map:
            self._add("ERROR", fname, "boss_id", f"bosses.json에 등록되지 않은 boss_id: '{boss_id}'")
            return

        if doc.get("terrain") not in VALID_TERRAINS:
            self._add("ERROR", fname, "terrain", f"유효하지 않은 지형 값: {doc.get('terrain')}")

        # 2) armor_config & armor_signature 정합성 검사
        armor_cfg: Dict[str, str] = doc.get("armor_config", {})
        expected_n = 1 if mode == "TA" else 3
        if len(armor_cfg) != expected_n:
            self._add("ERROR", fname, "armor_config", f"{mode} 모드는 정확히 {expected_n}개 속성이 필요합니다 (현재 {len(armor_cfg)}개).")
        else:
            canon_sig = canonical_armor_signature(mode, armor_cfg)
            if doc.get("armor_signature") != canon_sig:
                self._add(
                    "WARNING", fname, "armor_signature",
                    f"비표준 표기 '{doc.get('armor_signature')}' 감지 -> 권장 표준값: '{canon_sig}' (동일 보스 매칭 누락 주의)",
                )

        # 3) tier_meta & segments 정합성 검사
        tier_meta = resolve_tier_meta(bosses_map[boss_id], doc.get("tier_overrides"))
        raw_segments: Dict[str, Any] = doc.get("segments", {})
        expected_clear_cnt = 1 if mode == "TA" else 3

        for seg_key, spec in raw_segments.items():
            tc = spec.get("tier_counts", {})
            if sum(tc.values()) != expected_clear_cnt:
                self._add(
                    "ERROR", fname, f"segments.{seg_key}",
                    f"{mode} 세그먼트 '{seg_key}'의 클리어 횟수 합이 {expected_clear_cnt}이 아닙니다: {tc}",
                )
            for t in tc:
                if t not in tier_meta:
                    self._add("ERROR", fname, f"segments.{seg_key}", f"점수표(tier_meta)에 없는 난이도 '{t}' 참조")
                    return

        seg_meta = resolve_segment_meta(raw_segments, tier_meta)

        # 4) 일정 상태 vs KR 데이터 존재 여부 검사
        kr_status = doc.get("schedule", {}).get("kr_status")
        rankings = doc.get("rankings", {})
        jp_pts = rankings.get("jp") or []
        kr_pts = rankings.get("kr")

        if kr_status == "finished" and not kr_pts:
            self._add("ERROR", fname, "rankings.kr", "kr_status가 'finished'인데 KR 랭킹 데이터가 비어 있습니다.")
        elif kr_status == "upcoming" and kr_pts:
            self._add("WARNING", fname, "rankings.kr", "kr_status가 'upcoming'인데 KR 랭킹 데이터가 들어 있습니다.")

        # 5) JP / KR 랭킹 단조성·경계·절벽·밀도 검사
        self._validate_ranking_list(jp_pts, seg_meta, fname, "rankings.jp", check_density=True)
        if kr_pts:
            self._validate_ranking_list(kr_pts, seg_meta, fname, "rankings.kr", check_density=False)

        # 6) 대결전 개별 속성(sub_raids) 검사
        sub_jp = (doc.get("sub_raids") or {}).get("jp") or {}
        for armor, pts in sub_jp.items():
            if armor not in armor_cfg:
                self._add("ERROR", fname, f"sub_raids.jp.{armor}", f"armor_config에 없는 속성 '{armor}'")
                continue
            max_open_idx = TIER_PRIORITY.index(armor_cfg[armor])
            self._validate_sub_ranking_list(pts, tier_meta, max_open_idx, fname, f"sub_raids.jp.{armor}")

        # 7) 진행 중 KR 일차별 스냅샷 검증 (물리적 역행 + 시계열 단조성)
        snapshots = doc.get("kr_progress_snapshots") or []
        if snapshots:
            self._validate_snapshots(snapshots, kr_pts, seg_meta, fname)

    def _validate_ranking_list(
        self,
        points: List[Dict[str, Any]],
        seg_meta: Dict[str, SegmentMeta],
        fname: str,
        path_prefix: str,
        check_density: bool,
    ) -> None:
        if not points:
            self._add("ERROR", fname, path_prefix, "랭킹 포인트가 비어 있습니다.")
            return

        by_seg: Dict[str, List[Tuple[float, int]]] = {}
        all_pts: List[Tuple[float, int, str]] = []

        for idx, pt in enumerate(points):
            seg = pt["segment"]
            sc = float(pt["score"])
            rk = int(pt["rank"])
            if seg not in seg_meta:
                self._add("ERROR", fname, f"{path_prefix}[{idx}]", f"정의되지 않은 세그먼트 '{seg}'")
                continue
            sm = seg_meta[seg]
            if not (sm.floor_score <= sc <= sm.max_score):
                self._add(
                    "ERROR", fname, f"{path_prefix}[{idx}]",
                    f"[{seg}] 점수 {sc:,.0f}가 이론 범위 [{sm.floor_score:,.0f}, {sm.max_score:,.0f}]를 벗어납니다.",
                )
            if rk < 1:
                self._add("ERROR", fname, f"{path_prefix}[{idx}]", f"순위는 1 이상이어야 합니다: {rk}")

            by_seg.setdefault(seg, []).append((sc, rk))
            all_pts.append((sc, rk, seg))

        # 전체 서버 기준 전역 단조성 (점수 내림차순 시 순위는 오름차순/비감소여야 함)
        all_pts.sort(key=lambda x: (-x[0], x[1]))
        for i in range(1, len(all_pts)):
            prev_s, prev_r, prev_seg = all_pts[i - 1]
            cur_s, cur_r, cur_seg = all_pts[i]
            if cur_s < prev_s and cur_r < prev_r:
                self._add(
                    "ERROR", fname, path_prefix,
                    f"전역 단조성 위반: ({prev_seg} {prev_s:,.0f}점 -> {prev_r}위)보다 낮은 점수 "
                    f"({cur_seg} {cur_s:,.0f}점 -> {cur_r}위)가 더 높은 순위입니다.",
                )

        # 세그먼트별 동점 중복 및 PCHIP 밀도 검사
        for seg, pairs in by_seg.items():
            score_counts: Dict[float, List[int]] = {}
            for sc, rk in pairs:
                score_counts.setdefault(sc, []).append(rk)
            for sc, rks in score_counts.items():
                if len(rks) > 1:
                    self._add(
                        "WARNING", fname, f"{path_prefix}.{seg}",
                        f"동점({sc:,.0f}점)에 복수 순위 {rks} 존재 -> 로더에서 최하위 순위({max(rks)}위)로 병합됩니다.",
                    )
            if check_density and len(score_counts) < self.min_pchip_points:
                self._add(
                    "WARNING", fname, f"{path_prefix}.{seg}",
                    f"PCHIP 보간 체크포인트 부족 ({len(score_counts)}개, 권장 최소 {self.min_pchip_points}개)",
                )

        # 절벽(비중첩) 세그먼트 간 순위 역전 검사
        ordered = sorted(seg_meta.values(), key=lambda m: m.floor_score, reverse=True)
        for i in range(len(ordered) - 1):
            hi_seg, lo_seg = ordered[i], ordered[i + 1]
            if hi_seg.floor_score > lo_seg.max_score:
                hi_pts = by_seg.get(hi_seg.segment_key, [])
                lo_pts = by_seg.get(lo_seg.segment_key, [])
                if hi_pts and lo_pts:
                    worst_hi_rank = max(r for _, r in hi_pts)
                    best_lo_rank = min(r for _, r in lo_pts)
                    if worst_hi_rank >= best_lo_rank:
                        self._add(
                            "ERROR", fname, path_prefix,
                            f"절벽 세그먼트 순위 역전: 상위 '{hi_seg.segment_key}' 최하위({worst_hi_rank}위) >= "
                            f"하위 '{lo_seg.segment_key}' 최상위({best_lo_rank}위)",
                        )

    def _validate_sub_ranking_list(
        self,
        points: List[Dict[str, Any]],
        tier_meta: Dict[str, TierMeta],
        max_open_idx: int,
        fname: str,
        path_prefix: str,
    ) -> None:
        by_tier: Dict[str, List[Tuple[float, int]]] = {}
        for idx, pt in enumerate(points):
            t = pt["tier"]
            sc, rk = float(pt["score"]), int(pt["rank"])
            if TIER_PRIORITY.index(t) < max_open_idx:
                self._add("ERROR", fname, f"{path_prefix}[{idx}]", f"개방되지 않은 상위 난이도 '{t}' 기록 포함")
                continue
            tm = tier_meta[t]
            if not (tm.floor_score <= sc <= tm.max_score):
                self._add("ERROR", fname, f"{path_prefix}[{idx}]", f"[{t}] 점수 {sc:,.0f}가 이론 범위 이탈")
            by_tier.setdefault(t, []).append((sc, rk))

        for t, pairs in by_tier.items():
            pairs.sort(key=lambda x: (-x[0], x[1]))
            for i in range(1, len(pairs)):
                if pairs[i][0] < pairs[i - 1][0] and pairs[i][1] < pairs[i - 1][1]:
                    self._add("ERROR", fname, f"{path_prefix}.{t}", "개별 속성 랭킹 단조성 위반")

    def _validate_snapshots(
        self,
        snapshots: List[Dict[str, Any]],
        final_kr_pts: Optional[List[Dict[str, Any]]],
        seg_meta: Dict[str, SegmentMeta],
        fname: str,
    ) -> None:
        # 최종 KR 데이터가 있으면 세그먼트별 (score -> final_rank) 보간 기준 준비
        final_by_seg: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if final_kr_pts:
            tmp: Dict[str, List[Tuple[float, float]]] = {}
            for pt in final_kr_pts:
                tmp.setdefault(pt["segment"], []).append((float(pt["score"]), float(pt["rank"])))
            for seg, pairs in tmp.items():
                df = pd.DataFrame(pairs, columns=["s", "r"]).groupby("s", as_index=False)["r"].max().sort_values("s")
                final_by_seg[seg] = (df["s"].to_numpy(), np.log(df["r"].to_numpy()))

        # 시계열 정렬(마감까지 많이 남은 시점 -> 적게 남은 시점)
        sorted_snaps = sorted(enumerate(snapshots), key=lambda x: -float(x[1]["hours_left"]))
        prev_cutoff_by_rank: Dict[int, Tuple[float, float]] = {}  # live_rank -> (prev_hours_left, prev_score)

        for orig_idx, snap in sorted_snaps:
            hrs = float(snap["hours_left"])
            pts = snap.get("points", [])
            loc = f"kr_progress_snapshots[{orig_idx}]"

            # 스냅샷 내부 단조성 검사
            norm_pts = []
            for p_idx, pt in enumerate(pts):
                seg = pt["segment"]
                sc = float(pt["score"])
                lr = int(pt["live_rank"])
                if seg not in seg_meta:
                    self._add("ERROR", fname, f"{loc}.points[{p_idx}]", f"정의되지 않은 세그먼트 '{seg}'")
                    continue
                sm = seg_meta[seg]
                if not (sm.floor_score <= sc <= sm.max_score):
                    self._add("ERROR", fname, f"{loc}.points[{p_idx}]", f"[{seg}] 스냅샷 점수 {sc:,.0f} 범위 이탈")
                norm_pts.append((sc, lr, seg))

                # 마감 완료 시즌이라면 물리적 하한 검증: 같은 점수의 최종 순위는 실시간 순위보다 크게 좋아질 수 없음
                if seg in final_by_seg:
                    f_scores, f_log_r = final_by_seg[seg]
                    if f_scores[0] <= sc <= f_scores[-1]:
                        est_final_r = float(np.exp(np.interp(sc, f_scores, f_log_r)))
                        banwave_err_limit = max(
                            est_final_r * (1.0 + self.banwave_warn_pct),
                            min(est_final_r * 1.10, est_final_r + 30.0),
                        )
                        if lr > banwave_err_limit:
                            self._add(
                                "ERROR", fname, f"{loc}.points[{p_idx}]",
                                f"스냅샷 역행 오류: {hrs}h 전 {sc:,.0f}점이 {lr}위였는데 마감 순위가 약 {est_final_r:,.0f}위로 크게 상승했습니다.",
                            )
                        elif lr > est_final_r:
                            self._add(
                                "WARNING", fname, f"{loc}.points[{p_idx}]",
                                f"미세 순위 상승 감지({lr}위 -> 마감 약 {est_final_r:,.0f}위): 핵 제재(밴 웨이브) 영향인지 확인 필요",
                            )

                # 동일 기준 등수(예: 12,000위)의 시계열 컷 점수 상승 확인
                if lr in prev_cutoff_by_rank:
                    prev_h, prev_s = prev_cutoff_by_rank[lr]
                    if hrs < prev_h and sc < prev_s:
                        self._add(
                            "WARNING", fname, f"{loc}.points[{p_idx}]",
                            f"{lr}위 컷 점수가 시간 경과에 따라 하락 ({prev_h}h 전 {prev_s:,.0f} -> {hrs}h 전 {sc:,.0f})",
                        )
                prev_cutoff_by_rank[lr] = (hrs, sc)

            norm_pts.sort(key=lambda x: (-x[0], x[1]))
            for i in range(1, len(norm_pts)):
                if norm_pts[i][0] < norm_pts[i - 1][0] and norm_pts[i][1] < norm_pts[i - 1][1]:
                    self._add("ERROR", fname, loc, "단일 스냅샷 내부 점수-순위 단조성 위반")


# =============================================================================
# 3. 검증 통과 데이터 로더 (AdaptiveRaidPredictor & ProgressProfile 직결)
# =============================================================================
def load_master_dataset(
    bosses_path: Path,
    seasons_dir: Path,
    schemas_dir: Optional[Path] = None,
    strict: bool = True,
    include_legacy: bool = False,
) -> Tuple[List[RaidSeasonData], pd.DataFrame, List[ValidationIssue]]:
    """
    마스터 JSON을 검증 후 로드하여 반환:
    1) seasons: AdaptiveRaidPredictor.fit_for_target()에 바로 넣는 RaidSeasonData 리스트
    2) snapshots_df: ProgressProfile.fit_from_snapshots()용 DataFrame
    3) issues: 검증 과정에서 발생한 ERROR/WARNING 목록
    """
    validator = RaidDataValidator(bosses_path, seasons_dir, schemas_dir)
    issues = validator.validate_all()
    errors = [x for x in issues if x.severity == "ERROR"]

    if strict and errors:
        summary = "\n".join(f"  - [{e.file} @ {e.path}] {e.message}" for e in errors)
        raise ValueError(f"데이터 무결성 ERROR {len(errors)}건 발견으로 로드를 중단합니다:\n{summary}")

    bosses_map = json.loads(bosses_path.read_text(encoding="utf-8"))["bosses"]
    seasons: List[RaidSeasonData] = []
    snapshot_rows: List[Dict[str, Any]] = []

    for fpath in sorted(seasons_dir.glob("*.json")):
        doc = json.loads(fpath.read_text(encoding="utf-8"))
        if doc.get("is_legacy_rules", False) and not include_legacy:
            continue

        boss_entry = bosses_map[doc["boss_id"]]
        tier_meta = resolve_tier_meta(boss_entry, doc.get("tier_overrides"))
        seg_meta = resolve_segment_meta(doc["segments"], tier_meta)

        jp_df = pd.DataFrame(doc["rankings"]["jp"])[["segment", "score", "rank"]]
        kr_raw = doc["rankings"].get("kr")
        kr_df = pd.DataFrame(kr_raw)[["segment", "score", "rank"]] if kr_raw else None

        sub_jp_raw = (doc.get("sub_raids") or {}).get("jp")
        jp_sub_dfs = (
            {armor: pd.DataFrame(pts)[["tier", "score", "rank"]] for armor, pts in sub_jp_raw.items() if pts}
            if sub_jp_raw
            else None
        )

        seasons.append(
            RaidSeasonData(
                raid_key=doc["raid_key"],
                season_id=int(doc["season_id"]),
                mode=doc["mode"],
                boss_name=boss_entry["name_kr"],
                armor_signature=doc["armor_signature"],
                terrain=doc.get("terrain"),
                is_legacy_rules=bool(doc.get("is_legacy_rules", False)),
                kr_status=doc["schedule"]["kr_status"],
                tier_meta=tier_meta,
                segment_meta=seg_meta,
                jp_df=jp_df,
                kr_df=kr_df,
                jp_sub_dfs=jp_sub_dfs,
            )
        )

        for snap in doc.get("kr_progress_snapshots") or []:
            for pt in snap["points"]:
                snapshot_rows.append(
                    {
                        "raid_key": doc["raid_key"],
                        "mode": doc["mode"],
                        "season_id": int(doc["season_id"]),
                        "hours_left": float(snap["hours_left"]),
                        "segment": pt["segment"],
                        "score": float(pt["score"]),
                        "live_rank": int(pt["live_rank"]),
                    }
                )

    seasons.sort(key=lambda s: (s.mode, s.season_id))
    snapshots_df = pd.DataFrame(snapshot_rows)
    return seasons, snapshots_df, issues


def build_seasons_index(seasons: List[RaidSeasonData], out_path: Path) -> None:
    """정적 웹앱 초기 로딩용 경량 seasons_index.json 자동 생성."""
    index_data = {
        "schema_version": "1.0.0",
        "seasons": [
            {
                "raid_key": s.raid_key,
                "mode": s.mode,
                "season_id": s.season_id,
                "boss_name": s.boss_name,
                "armor_signature": s.armor_signature,
                "terrain": s.terrain,
                "kr_status": s.kr_status,
                "segments": s.ordered_segments,
            }
            for s in seasons
        ],
    }
    out_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")


# =============================================================================
# 4. 자가 테스트 (정상 파일 + 의도적 오류 주입 검증 시연)
# =============================================================================
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        s_dir = root / "seasons"
        s_dir.mkdir()

        bosses_sample = {
            "schema_version": "1.0.0",
            "bosses": {
                "binah": {
                    "name_kr": "비나",
                    "time_limit_sec": 180,
                    "default_tiers": {
                        "Torment": {"floor_score": 38176000, "score_per_sec": 2880, "max_score": 40000000},
                        "Insane":  {"floor_score": 25856000, "score_per_sec": 1920, "max_score": 27800000},
                    },
                }
            },
        }
        (root / "bosses.json").write_text(json.dumps(bosses_sample, ensure_ascii=False, indent=2), encoding="utf-8")

        # 1) 정상 총력전 시즌 파일
        valid_ta = {
            "schema_version": "1.0.0",
            "raid_key": "TA_074",
            "season_id": 74,
            "mode": "TA",
            "boss_id": "binah",
            "terrain": "야외",
            "armor_signature": "중장갑",
            "armor_config": {"중장갑": "Torment"},
            "schedule": {"kr_status": "finished"},
            "segments": {
                "Torment": {"tier_counts": {"Torment": 1}},
                "Insane":  {"tier_counts": {"Insane": 1}},
            },
            "rankings": {
                "jp": [
                    {"segment": "Torment", "score": 39550000, "rank": 1},
                    {"segment": "Torment", "score": 39480000, "rank": 500},
                    {"segment": "Torment", "score": 39350000, "rank": 3000},
                    {"segment": "Torment", "score": 39200000, "rank": 10000},
                    {"segment": "Torment", "score": 38950000, "rank": 18000},
                    {"segment": "Torment", "score": 38500000, "rank": 24000},
                    {"segment": "Insane",  "score": 27650000, "rank": 24001},
                ],
                "kr": [
                    {"segment": "Torment", "score": 39580000, "rank": 1},
                    {"segment": "Torment", "score": 39180000, "rank": 12000},
                    {"segment": "Torment", "score": 38600000, "rank": 16500},
                ],
            },
            "kr_progress_snapshots": [
                {
                    "captured_at": "2026-04-12T04:00:00+09:00",
                    "hours_left": 48.0,
                    "source": "plana",
                    "points": [{"segment": "Torment", "score": 39180000, "live_rank": 7800}],
                }
            ],
        }
        (s_dir / "TA_074_binah.json").write_text(json.dumps(valid_ta, ensure_ascii=False, indent=2), encoding="utf-8")

        # 2) 의도적으로 오류 3종을 심은 파일 (단조성 위반 + 이론 만점 초과 + 스냅샷 물리 역행)
        broken_ta = json.loads(json.dumps(valid_ta))
        broken_ta["raid_key"] = "TA_075"
        broken_ta["season_id"] = 75
        broken_ta["rankings"]["jp"][2]["rank"] = 100          # 500위보다 낮은 점수인데 100위로 역전!
        broken_ta["rankings"]["kr"][0]["score"] = 41000000    # Torment 이론 만점(40,000,000) 초과!
        broken_ta["kr_progress_snapshots"][0]["points"][0]["live_rank"] = 14500  # 마감 12,000위 점수가 48h 전엔 14,500위?!
        (s_dir / "TA_075_broken.json").write_text(json.dumps(broken_ta, ensure_ascii=False, indent=2), encoding="utf-8")

        print("=== [1] 오류 주입 파일 검증 리포트 ===")
        validator = RaidDataValidator(root / "bosses.json", s_dir)
        for iss in validator.validate_all():
            print(f"[{iss.severity:7s}] {iss.file} @ {iss.path} :: {iss.message}")

        # 오류 파일 제거 후 정상 로드 & 인덱스 빌드 확인
        (s_dir / "TA_075_broken.json").unlink()
        seasons, snap_df, clean_issues = load_master_dataset(root / "bosses.json", s_dir, strict=True)
        build_seasons_index(seasons, root / "seasons_index.json")

        print(f"\n=== [2] 정상 로드 결과 ===")
        print(f"로드된 시즌 수: {len(seasons)} ({seasons[0].raid_key} {seasons[0].boss_name}-{seasons[0].armor_signature})")
        print(f"스냅샷 행 수  : {len(snap_df)} | 남은 경고 수: {len(clean_issues)}")