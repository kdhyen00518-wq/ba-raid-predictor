from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl

KST = timezone(timedelta(hours=9))

HARD_TO_SEGMENT = {
    "LU": "Lunatic",
    "TM": "Torment",
    "IN": "Insane",
    "INS": "Insane",
    "EX": "Extreme",
    "HC": "Hardcore",
    "VH": "VeryHard",
    "H": "Hard",
    "N": "Normal",
}

SEGMENT_ORDER = ["Lunatic", "Torment", "Insane", "Extreme", "Hardcore", "VeryHard", "Hard", "Normal"]

TERRAIN_MAP = {
    "Outdoor": "야외",
    "Indoor": "실내",
    "Street": "시가",
    "야외": "야외",
    "실내": "실내",
    "시가": "시가",
}

# 한국어 보스명 -> 영문 boss_id 기본 매핑 (bosses 시트에 이미 등록된 이름은 시트 값 우선)
DEFAULT_BOSS_ID_MAP = {
    "비나": "binah",
    "헤세드": "chesed",
    "시로&쿠로": "shirokuro",
    "시로쿠로": "shirokuro",
    "예로니무스": "hieronymus",
    "카이텐": "kaiten",
    "카이텐 FX Mk.0": "kaiten",
    "페로로지라": "perorodzilla",
    "호드": "hod",
    "고즈": "goz",
    "그레고리오": "gregorius",
    "호버크래프트": "wakamo_hovercraft",
    "와카모(호버크래프트)": "wakamo_hovercraft",
    "쿠로카게": "kurokage",
    "게부라": "geburah",
    "호크마": "chokmah",
    "티페레트": "tiphareth",
    "예소드": "yesod",
    "말쿠트": "malkuth",
    "드럼통 게": "drum_crab",
}

SNAPSHOT_HOURS_TARGETS = [144.0, 120.0, 96.0, 72.0, 48.0, 24.0, 12.0, 6.0, 3.0, 1.0]
SNAPSHOT_RANKS = [100, 500, 1000, 3000, 5000, 10000, 12000]


def load_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_dt_kst(text: str) -> Optional[datetime]:
    s = str(text or "").strip()
    for n, fmt in ((19, "%Y-%m-%d %H:%M:%S"), (16, "%Y-%m-%d %H:%M"), (10, "%Y-%m-%d")):
        try:
            return datetime.strptime(s[:n], fmt).replace(tzinfo=timezone(timedelta(hours=8))).astimezone(KST)
        except ValueError:
            continue
    return None


def map_terrain(raw_map: Any) -> str:
    if isinstance(raw_map, dict):
        key = str(raw_map.get("key") or raw_map.get("value") or "")
    else:
        key = str(raw_map or "")
    return TERRAIN_MAP.get(key, key)


def load_existing_boss_map(xlsx_path: Path) -> Dict[str, str]:
    mapping = dict(DEFAULT_BOSS_ID_MAP)
    if not xlsx_path.exists():
        return mapping
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    if "bosses" not in wb.sheetnames:
        wb.close()
        return mapping

    ws = wb["bosses"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    if not rows:
        return mapping

    headers = [str(h).strip() if h is not None else "" for h in rows[0]]
    id_idx = next((i for i, h in enumerate(headers) if h in ("boss_id", "id")), None)
    name_idxs = [i for i, h in enumerate(headers) if any(k in h.lower() for k in ("name", "kr", "label", "alias"))]
    if id_idx is None:
        return mapping

    for r in rows[1:]:
        bid = str(r[id_idx]).strip() if id_idx < len(r) and r[id_idx] is not None else ""
        if not bid:
            continue
        for ni in name_idxs:
            if ni < len(r) and r[ni] is not None:
                nm = str(r[ni]).strip()
                if nm:
                    mapping[nm] = bid
    return mapping


def resolve_boss_id(boss_name: str, boss_id_num: Any, boss_map: Dict[str, str]) -> str:
    name = str(boss_name or "").strip()
    if name in boss_map:
        return boss_map[name]
    for k, v in boss_map.items():
        if k and (k in name or name in k):
            return v
    return f"boss_{boss_id_num}"


# =============================================================================
# 1. 분포표 + 난이도 경계 + 트로피 컷 + 컷 추이 결합 -> 단조 곡선 복원
# =============================================================================
def infer_ta_segment_from_score(score: int) -> str:
    if score >= 42_000_000:
        return "Lunatic"
    if score >= 30_000_000:
        return "Torment"
    if score >= 18_000_000:
        return "Insane"
    if score >= 9_500_000:
        return "Extreme"
    if score >= 4_500_000:
        return "Hardcore"
    if score >= 2_200_000:
        return "VeryHard"
    if score >= 1_050_000:
        return "Hard"
    return "Normal"


def infer_segment_by_bounds(rank: int, bounds_sorted: List[Tuple[int, str]]) -> str:
    for max_r, seg in bounds_sorted:
        if rank <= max_r:
            return seg
    return bounds_sorted[-1][1] if bounds_sorted else "Torment"


def build_histogram_curve(
    buckets: List[Dict[str, Any]],
    use_lower_edge: bool = True,
) -> List[Tuple[int, int, str]]:
    """
    10초 단위 점수 분포 버킷을 점수 내림차순 누적합해 (rank, score, segment) 리스트 생성.
    use_lower_edge=True: 버킷 하단(다음 버킷 점수)을 해당 누적 등수 점수로 매핑.
    """
    valid = []
    for b in buckets:
        sc = int(b.get("score") or 0)
        num = int(b.get("number") or 0)
        hard = str(b.get("hard") or "").strip().upper()
        seg = HARD_TO_SEGMENT.get(hard, hard or "Torment")
        if sc > 0:
            valid.append((sc, num, seg))

    valid.sort(key=lambda x: -x[0])  # 점수 내림차순

    pts: List[Tuple[int, int, str]] = []
    cum = 0
    prev_seg = None
    n = len(valid)
    for i, (sc, num, seg) in enumerate(valid):
        if num <= 0:
            continue
        prev_cum = cum
        cum += num
        # 같은 난이도의 다음 버킷이 있으면 하단 경계 점수를 사용
        if use_lower_edge and i + 1 < n and valid[i + 1][2] == seg:
            rep_score = valid[i + 1][0]
        else:
            rep_score = sc
        # 난이도 시작 첫 1위(또는 구간 첫 점)도 보존
        if (prev_cum == 0 or seg != prev_seg) and num > 1:
            pts.append((prev_cum + 1, sc, seg))
        prev_seg = seg
        pts.append((cum, rep_score, seg))
    return pts


def interp_score_at_rank(curve: List[Tuple[int, int, str]], target_rank: int) -> Optional[int]:
    if not curve:
        return None
    if target_rank < curve[0][0] or target_rank > curve[-1][0]:
        return None
    for i, (r, s, _) in enumerate(curve):
        if r == target_rank:
            return s
        if r > target_rank and i > 0:
            r0, s0, _ = curve[i - 1]
            frac = (target_rank - r0) / float(r - r0)
            return int(round(s0 + frac * (s - s0)))
    return None


def interp_rank_at_score(curve: List[Tuple[int, int, str]], target_score: int) -> Optional[float]:
    if not curve:
        return None
    if target_score >= curve[0][1]:
        return float(curve[0][0])
    if target_score <= curve[-1][1]:
        return float(curve[-1][0])
    for i in range(1, len(curve)):
        r0, s0, _ = curve[i - 1]
        r1, s1, _ = curve[i]
        if s0 >= target_score >= s1:
            if s0 == s1:
                return float(r1)
            frac = (s0 - target_score) / float(s0 - s1)
            return r0 + frac * (r1 - r0)
    return None


def thin_histogram_points(pts: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    """
    곡선 형태를 유지하면서 과도한 밀집 행만 경량화 (약 50~90개 체크포인트 유지).
    각 난이도 시작/끝점은 무조건 보존.
    """
    if len(pts) <= 60:
        return pts

    kept: List[Tuple[int, int, str]] = []
    last_r = -999999
    last_seg = None
    n = len(pts)
    for i, (r, s, seg) in enumerate(pts):
        is_seg_edge = (
            i == 0
            or i == n - 1
            or seg != last_seg
            or (i + 1 < n and pts[i + 1][2] != seg)
        )
        min_gap = max(1, int(r * 0.045))
        if is_seg_edge or (r - last_r) >= min_gap:
            kept.append((r, s, seg))
            last_r = r
            last_seg = seg
    return kept


def reconstruct_season_curve(
    season_dir: Path,
    use_score_seg: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    한 서버의 단일 시즌 폴더에서 4종 JSON을 결합해 최종 (segment, score, rank) 곡선과 진단 정보 반환.
    """
    dist = load_json(season_dir / "score_distribute.json")
    bounds = load_json(season_dir / "difficulty_bounds.json")
    trophy = load_json(season_dir / "trophy_cuts.json")
    cutoffs = load_json(season_dir / "rank_cutoffs.json")

    # 1) 난이도 경계 정렬 (rank 오름차순)
    bounds_sorted: List[Tuple[int, str]] = []
    exact_anchors: Dict[int, Tuple[int, str]] = {}

    if isinstance(bounds, list):
        for row in bounds:
            r = int(row.get("rank") or 0)
            s = int(row.get("bestRankingPoint") or 0)
            hard = str(row.get("hard") or "").strip().upper()
            seg = HARD_TO_SEGMENT.get(hard, hard)
            if r > 0 and s > 0 and seg:
                bounds_sorted.append((r, seg))
                exact_anchors[r] = (s, seg)
    bounds_sorted.sort(key=lambda x: x[0])

    # 2) 트로피 컷 (최우선 실측 앵커)
    trophy_map: Dict[int, int] = {}
    if isinstance(trophy, list):
        for row in trophy:
            r = int(row.get("rank") or 0)
            s = int(row.get("bestRankingPoint") or 0)
            hard = str(row.get("hard") or "").strip().upper()
            seg = infer_ta_segment_from_score(s) if use_score_seg else (HARD_TO_SEGMENT.get(hard, "") or infer_segment_by_bounds(r, bounds_sorted))
            if r > 0 and s > 0:
                exact_anchors[r] = (s, seg)
                trophy_map[r] = s

    # 3) rank_cutoffs 최신 시점 앵커 (JP: 1~240,000, KR: 12,000~100,000)
    if isinstance(cutoffs, dict) and cutoffs.get("time") and isinstance(cutoffs.get("data"), dict):
        times = cutoffs["time"]
        latest_idx = max(range(len(times)), key=lambda i: times[i])
        for rk_str, arr in cutoffs["data"].items():
            if not str(rk_str).isdigit() or not isinstance(arr, list) or latest_idx >= len(arr):
                continue
            r = int(rk_str)
            val = arr[latest_idx]
            if val is None:
                continue
            s = int(val)
            if r > 0 and s > 0 and r not in exact_anchors:
                seg = infer_ta_segment_from_score(s) if use_score_seg else infer_segment_by_bounds(r, bounds_sorted)
                exact_anchors[r] = (s, seg)

    # 3-b) fine_curve.json 상시 병합 (score_distribute에 없는 Insane/Extreme 최상단·중간점 복원)
    # trophy_cuts와 10,000pt 이상 괴리 있는 구시즌(예: S077)은 자동 제외
    fc = load_json(season_dir / "fine_curve.json")
    fc_merged_cnt = 0
    if isinstance(fc, dict) and isinstance(fc.get("points"), list):
        raw_fc = [
            x for x in fc["points"]
            if x.get("rank") and x.get("score") and int(x["rank"]) > 0 and int(x["score"]) > 0
        ]
        fc_check_map = {int(x["rank"]): int(x["score"]) for x in raw_fc}
        trophy_ok = all(
            abs(fc_check_map[tr] - ts) <= 10000
            for tr, ts in trophy_map.items()
            if tr in fc_check_map
        )
        if trophy_ok and raw_fc:
            def _fc_seg(row: Dict[str, Any], r: int, s: int) -> str:
                hd = str(row.get("hard") or "").strip().upper()
                if hd and hd in HARD_TO_SEGMENT:
                    return HARD_TO_SEGMENT[hd]
                return infer_ta_segment_from_score(s) if use_score_seg else infer_segment_by_bounds(r, bounds_sorted)

            # type1(정밀 앵커) 우선, 이후 type2(경계·정시 컷) 순으로 단조성 검증하며 exact_anchors에 병합
            t1_rows = sorted(
                [x for x in raw_fc if str(x.get("source", "")).startswith("type1")],
                key=lambda x: int(x["rank"]),
            )
            t2_rows = sorted(
                [x for x in raw_fc if not str(x.get("source", "")).startswith("type1")],
                key=lambda x: int(x["rank"]),
            )
            for row in t1_rows + t2_rows:
                r, s = int(row["rank"]), int(row["score"])
                if r in exact_anchors:
                    continue
                lo_ranks = [ar for ar in exact_anchors if ar < r]
                hi_ranks = [ar for ar in exact_anchors if ar > r]
                if lo_ranks and s > exact_anchors[max(lo_ranks)][0]:
                    continue
                if hi_ranks and s < exact_anchors[min(hi_ranks)][0]:
                    continue
                exact_anchors[r] = (s, _fc_seg(row, r, s))
                fc_merged_cnt += 1

    # 4) score_distribute 최신 시점 누적합 곡선 + 버킷 정렬(upper vs lower) 자동 오차 검증
    hist_pts: List[Tuple[int, int, str]] = []
    hist_err_info = None
    if isinstance(dist, dict) and dist.get("recordTime") and dist.get("scoreDistributeViews"):
        times = dist["recordTime"]
        views = dist["scoreDistributeViews"]
        latest_idx = max(range(len(times)), key=lambda i: times[i])
        buckets = views[latest_idx]

        curve_lower = build_histogram_curve(buckets, use_lower_edge=True)
        curve_upper = build_histogram_curve(buckets, use_lower_edge=False)

        # 실측 앵커(트로피 컷 등) 대비 upper vs lower 오차 비교해 더 정확한 쪽 선택
        def avg_err(curve: List[Tuple[int, int, str]]) -> Tuple[float, int]:
            errs = []
            for ar, (asc, _) in exact_anchors.items():
                est = interp_score_at_rank(curve, ar)
                if est is not None:
                    errs.append(abs(est - asc))
            return (sum(errs) / len(errs), len(errs)) if errs else (float("inf"), 0)

        err_lo, n_lo = avg_err(curve_lower)
        err_hi, n_hi = avg_err(curve_upper)
        if n_hi > 0 and err_hi < err_lo:
            chosen = curve_upper
            hist_err_info = {"edge": "upper", "mae_pts": round(err_hi, 1), "n_check": n_hi}
        else:
            chosen = curve_lower
            hist_err_info = {"edge": "lower", "mae_pts": round(err_lo, 1) if n_lo else None, "n_check": n_lo}

        hist_pts = thin_histogram_points(chosen)


    # 5) 실측 앵커 우선 병합 + 엄격 단조 비증가 필터
    # 먼저 실측 앵커 자체를 등수 오름차순으로 정렬해 단조성 확보
    sorted_anchors = sorted(exact_anchors.items(), key=lambda x: x[0])
    clean_anchors: List[Tuple[int, int, str]] = []
    for r, (s, seg) in sorted_anchors:
        if clean_anchors and s > clean_anchors[-1][1]:
            # 동일/하위 등수인데 점수가 미세하게 높다면 앵커 충돌 방지
            continue
        clean_anchors.append((r, s, seg))

    anchor_ranks = {r for r, _, _ in clean_anchors}
    merged: List[Tuple[int, int, str, int]] = [(r, s, seg, 2) for r, s, seg in clean_anchors]

    # 히스토그램 점들은 인접 실측 앵커의 점수 범위를 만족하는 것만 추가
    for r, s, seg in hist_pts:
        if r in anchor_ranks:
            continue
        # r 직전/직후 실측 앵커 찾기
        upper_bound_score = None
        lower_bound_score = None
        for ar, asc, _ in clean_anchors:
            if ar < r:
                upper_bound_score = asc
            elif ar > r and lower_bound_score is None:
                lower_bound_score = asc
                break
        if upper_bound_score is not None and s > upper_bound_score:
            continue
        if lower_bound_score is not None and s < lower_bound_score:
            continue
        merged.append((r, s, seg, 1))

    merged.sort(key=lambda x: x[0])

    # 최종 순회하며 단조 비증가 100% 보장 (우선순위 2인 앵커 보호)
    final_pts: List[Tuple[int, int, str]] = []
    for r, s, seg, prio in merged:
        if not final_pts:
            final_pts.append((r, s, seg))
            continue
        prev_r, prev_s, _ = final_pts[-1]
        if r == prev_r:
            continue
        if s <= prev_s:
            final_pts.append((r, s, seg))
        elif prio == 2:
            # 직전 히스토그램 점 때문에 앵커가 역전되면 직전 히스토그램 점을 제거하고 앵커 유지
            while final_pts and final_pts[-1][1] < s:
                final_pts.pop()
            final_pts.append((r, s, seg))

    rows = [{"segment": seg, "score": int(s), "rank": int(r)} for r, s, seg in final_pts]
    highest_seg = next(
        (seg for seg in SEGMENT_ORDER if any(x["segment"] == seg for x in rows)),
        "Torment",
    )
    diag = {
        "n_points": len(rows),
        "n_anchors": len(clean_anchors),
        "highest_segment": highest_seg,
        "trophy_cuts": trophy_map,
        "bounds": bounds_sorted,
        "hist_check": hist_err_info,
    }
    return rows, diag


# =============================================================================
# 2. KR 시계열(score_distribute + rank_cutoffs) -> progress snapshots 추출
# =============================================================================
def extract_kr_snapshots(
    season_dir: Path,
    raid_key: str,
    end_dt_kst: datetime,
    bounds_sorted: List[Tuple[int, str]],
) -> List[Dict[str, Any]]:
    dist = load_json(season_dir / "score_distribute.json")
    cutoffs = load_json(season_dir / "rank_cutoffs.json")

    dist_times = (dist.get("recordTime") or []) if isinstance(dist, dict) else []
    dist_views = (dist.get("scoreDistributeViews") or []) if isinstance(dist, dict) else []

    cut_times = (cutoffs.get("time") or []) if isinstance(cutoffs, dict) else []
    cut_data = (cutoffs.get("data") or {}) if isinstance(cutoffs, dict) else {}

    snaps: List[Dict[str, Any]] = []

    targets = list(SNAPSHOT_HOURS_TARGETS)
    latest_ms_cands = []
    if cut_times:
        latest_ms_cands.append(max(cut_times))
    if dist_times:
        latest_ms_cands.append(max(dist_times))
    if latest_ms_cands:
        latest_h = (end_dt_kst.timestamp() * 1000.0 - max(latest_ms_cands)) / 3_600_000.0
        if 0.05 <= latest_h <= 165.0 and all(abs(latest_h - th) > 1.0 for th in targets):
            targets.append(round(latest_h, 2))
            targets.sort(reverse=True)

    for target_h in targets:
        target_dt = end_dt_kst - timedelta(hours=target_h)
        target_ms = target_dt.timestamp() * 1000.0
        rows_at_t: Dict[int, Tuple[int, str, datetime]] = {}

        # A) rank_cutoffs에서 가장 가까운 시점(±1.5시간 이내)의 12,000위 등 추출
        if cut_times:
            best_ci = min(range(len(cut_times)), key=lambda i: abs(cut_times[i] - target_ms))
            diff_h = abs(cut_times[best_ci] - target_ms) / 3_600_000.0
            if diff_h <= 1.5:
                dt_c = datetime.fromtimestamp(cut_times[best_ci] / 1000.0, KST)
                for rk_str in ("12000", "20000", "55000"):
                    arr = cut_data.get(rk_str)
                    if isinstance(arr, list) and best_ci < len(arr) and arr[best_ci]:
                        sc = int(arr[best_ci])
                        if sc > 0:
                            r = int(rk_str)
                            rows_at_t[r] = (sc, infer_ta_segment_from_score(sc), dt_c)

        # B) score_distribute에서 가장 가까운 시점(±1.5시간 이내)의 상·중위권 등수 추출
        if dist_times and dist_views:
            best_di = min(range(len(dist_times)), key=lambda i: abs(dist_times[i] - target_ms))
            diff_h = abs(dist_times[best_di] - target_ms) / 3_600_000.0
            if diff_h <= 1.5 and best_di < len(dist_views):
                dt_d = datetime.fromtimestamp(dist_times[best_di] / 1000.0, KST)
                valid_b = sorted(
                    [
                        (int(b.get("score") or 0), int(b.get("number") or 0), str(b.get("hard") or "").strip().upper())
                        for b in dist_views[best_di]
                        if int(b.get("score") or 0) > 0 and int(b.get("number") or 0) > 0
                    ],
                    key=lambda x: -x[0],
                )
                bin_spans = []
                cum_b = 0
                for b_sc, b_num, b_hard in valid_b:
                    bin_spans.append((cum_b, cum_b + b_num, b_sc, b_num, b_hard))
                    cum_b += b_num
                curve = build_histogram_curve(dist_views[best_di], use_lower_edge=False)
                for r in SNAPSHOT_RANKS:
                    if r in rows_at_t:
                        continue
                    idx_sp = next((i for i, sp in enumerate(bin_spans) if sp[0] < r <= sp[1]), None)
                    if idx_sp is None:
                        continue
                    sp = bin_spans[idx_sp]
                    if sp[3] > max(250, int(0.12 * r)):
                        continue
                    if idx_sp > 0 and bin_spans[idx_sp - 1][4] == sp[4] and (bin_spans[idx_sp - 1][2] - sp[2]) > 45000:
                        continue
                    sc = interp_score_at_rank(curve, r)
                    if sc is not None and sc > 0:
                        seg = infer_ta_segment_from_score(sc)
                        rows_at_t[r] = (sc, seg, dt_d)

        # 단조성 유지하며 기록
        if not rows_at_t:
            continue
        dt_slot = rows_at_t[12000][2] if 12000 in rows_at_t else max(v[2] for v in rows_at_t.values())
        slot_h_left = round(max(0.1, (end_dt_kst - dt_slot).total_seconds() / 3600.0), 2)
        slot_cap_at = dt_slot.strftime("%Y-%m-%dT%H:%M:%S+09:00")
        prev_sc = None
        for r in sorted(rows_at_t.keys()):
            sc, seg, _ = rows_at_t[r]
            if prev_sc is not None and sc > prev_sc:
                continue
            prev_sc = sc
            snaps.append(
                {
                    "raid_key": raid_key,
                    "captured_at": slot_cap_at,
                    "hours_left": slot_h_left,
                    "source": "arona_icu",
                    "segment": seg,
                    "score": sc,
                    "live_rank": r,
                }
            )
    return snaps


# =============================================================================
# 3. JP-KR 시즌 자동 1:1 매칭
# =============================================================================
def pair_ta_seasons(
    arona_root: Path,
    kr_srv: str = "srv_7",
    jp_srv: str = "srv_3",
) -> List[Dict[str, Any]]:
    kr_dir = arona_root / "TA" / kr_srv
    jp_dir = arona_root / "TA" / jp_srv

    kr_list_raw = load_json(kr_dir / "season_list.json")
    jp_list_raw = load_json(jp_dir / "season_list.json")
    if not kr_list_raw or not jp_list_raw:
        raise FileNotFoundError(
            f"TA season_list.json을 찾을 수 없습니다: {kr_dir} / {jp_dir}"
        )

    kr_meta = {int(x["season"]): x for x in kr_list_raw["data"]}
    jp_meta = {int(x["season"]): x for x in jp_list_raw["data"]}

    existing_kr = sorted(
        int(p.name[1:]) for p in kr_dir.glob("S[0-9]*") if p.is_dir() and p.name[1:].isdigit()
    )
    min_kr = min(existing_kr) if existing_kr else 0
    kr_seasons = sorted(set(existing_kr) | {s for s in kr_meta.keys() if s >= min_kr})
    jp_seasons = sorted(
        int(p.name[1:])
        for p in jp_dir.glob("S[0-9]*")
        if p.is_dir()
        and p.name[1:].isdigit()
        and any((p / fn).is_file() for fn in ("score_distribute.json", "trophy_cuts.json", "rank_cutoffs.json"))
    )

    pairs: List[Dict[str, Any]] = []
    for kr_s in kr_seasons:
        km = kr_meta.get(kr_s)
        if not km:
            continue
        k_dt = parse_dt_kst(km.get("startTime", ""))
        k_boss = km.get("bossId")
        k_map = map_terrain(km.get("map"))

        # (bossId, map) 일치 + 일섭이 45~250일 선행하는 시즌 매칭
        matched_jp_s = None
        best_gap = 999999
        for jp_s in jp_seasons:
            jm = jp_meta.get(jp_s)
            if not jm:
                continue
            if jm.get("bossId") != k_boss or map_terrain(jm.get("map")) != k_map:
                continue
            j_dt = parse_dt_kst(jm.get("startTime", ""))
            if k_dt and j_dt:
                gap_days = (k_dt - j_dt).days
                if 45 <= gap_days <= 250 and abs(gap_days - 120) < best_gap:
                    best_gap = abs(gap_days - 120)
                    matched_jp_s = jp_s

        if matched_jp_s is not None:
            pairs.append(
                {
                    "mode": "TA",
                    "raid_key": f"TA_{kr_s:03d}",
                    "kr_season": kr_s,
                    "jp_season": matched_jp_s,
                    "kr_meta": km,
                    "jp_meta": jp_meta[matched_jp_s],
                    "kr_dir": kr_dir / f"S{kr_s:03d}",
                    "jp_dir": jp_dir / f"S{matched_jp_s:03d}",
                }
            )
    return pairs



# =============================================================================
# 3-B. 대결전(GA) 3속성 조합 매핑 · 곡선 복원 · 스냅샷 추출 · 페어링
# =============================================================================
GA_ARMOR_CODE = {0: "경장갑", 1: "중장갑", 2: "특수장갑", 5: "탄력장갑"}
GA_DIFF_CODE = {
    0: "Normal", 1: "Hard", 2: "VeryHard", 3: "Hardcore",
    4: "Extreme", 5: "Insane", 6: "Torment", 7: "Lunatic",
}
GA_DIFF_KR = {
    "Lunatic": "루나틱", "Torment": "토먼트", "Insane": "인세인",
    "Extreme": "익스트림", "Hardcore": "하드코어", "VeryHard": "베리하드",
    "Hard": "하드", "Normal": "노말",
}
GA_TIER_PRIO = ["Lunatic", "Torment", "Insane", "Extreme", "Hardcore", "VeryHard", "Hard", "Normal"]
GA_TIER_SHORT = {
    "Lunatic": "L", "Torment": "T", "Insane": "I", "Extreme": "E",
    "Hardcore": "Hc", "VeryHard": "Vh", "Hard": "H", "Normal": "N",
}
GA_BOSS_ID_BY_NUM = {
    1: "binah", 2: "chesed", 3: "shirokuro", 4: "hieronymus",
    5: "kaiten_fx_mk0", 6: "perorodzilla", 7: "hod", 8: "goz",
    9: "gregorius", 10: "hovercraft", 11: "kurokage", 12: "geburah",
    13: "yesod", 14: "drum_can_crab",
}


def load_boss_tiers_map() -> Dict[str, Dict[str, Dict[str, float]]]:
    bp = Path(__file__).resolve().parents[1] / "data" / "bosses.json"
    doc = load_json(bp) or {}
    raw = doc.get("bosses", doc)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    if isinstance(raw, dict):
        for bid, bval in raw.items():
            if isinstance(bval, dict) and isinstance(bval.get("default_tiers"), dict):
                out[bid] = bval["default_tiers"]
    return out


def build_ga_combo_ranges(
    boss_id: str,
    armor_max_tiers: List[str],
    boss_tiers_map: Dict[str, Dict[str, Dict[str, float]]],
) -> Dict[str, Tuple[float, float, int, int]]:
    import itertools
    from collections import Counter

    tm = boss_tiers_map.get(boss_id) or {}
    opts = []
    for mt in armor_max_tiers:
        mi = GA_TIER_PRIO.index(mt) if mt in GA_TIER_PRIO else 1
        opts.append([t for t in GA_TIER_PRIO[mi:] if t in tm])
    combos: Dict[str, Tuple[float, float, int, int]] = {}
    for triple in itertools.product(*opts):
        cnt = Counter(triple)
        ck = "_".join(f"{GA_TIER_SHORT[t]}{cnt[t]}" for t in GA_TIER_PRIO if cnt.get(t, 0) > 0)
        if ck in combos:
            continue
        fl = sum(c * float(tm[t]["floor_score"]) for t, c in cnt.items())
        mx = sum(c * float(tm[t]["max_score"]) for t, c in cnt.items())
        idxs = [GA_TIER_PRIO.index(t) for t in cnt.keys()]
        combos[ck] = (fl, mx, max(idxs) - min(idxs), len(cnt))
    return combos


def infer_ga_combo(score: float, combos: Dict[str, Tuple[float, float, int, int]]) -> Optional[str]:
    hits = [
        (0 if sp <= 1 else sp, mx - score, sp, nd, ck)
        for ck, (fl, mx, sp, nd) in combos.items()
        if fl <= score <= mx
    ]
    if not hits:
        return None
    hits.sort()
    return hits[0][4]


def reconstruct_ga_curve(
    season_dir: Path,
    combos: Dict[str, Tuple[float, float, int, int]],
) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
    trophy = load_json(season_dir / "trophy_cuts.json") or []
    trophy_map: Dict[int, int] = {}
    if isinstance(trophy, list):
        for row in trophy:
            if isinstance(row, dict) and row.get("rank") and row.get("bestRankingPoint"):
                trophy_map[int(row["rank"])] = int(row["bestRankingPoint"])

    by_rank: Dict[int, int] = {}
    fc = load_json(season_dir / "fine_curve.json")
    if isinstance(fc, dict) and isinstance(fc.get("points"), list):
        # type1 우선, type2는 단조성 검증 후 병합
        t1 = sorted(
            [p for p in fc["points"] if str(p.get("source", "")).startswith("type1") and p.get("rank") and p.get("score")],
            key=lambda x: int(x["rank"]),
        )
        for p in t1:
            by_rank[int(p["rank"])] = int(p["score"])
        for p in fc["points"]:
            if not str(p.get("source", "")).startswith("type2"):
                continue
            r, s = int(p["rank"]), int(p["score"])
            if r in by_rank:
                continue
            lo = [a for a in t1 if int(a["rank"]) < r]
            hi = [a for a in t1 if int(a["rank"]) > r]
            if (lo and s > int(lo[-1]["score"])) or (hi and s < int(hi[0]["score"])):
                continue
            by_rank[r] = s
    else:
        rc = load_json(season_dir / "rank_cutoffs.json")
        if isinstance(rc, dict) and isinstance(rc.get("data"), dict):
            for rk_s, arr in rc["data"].items():
                if isinstance(arr, list) and arr and arr[-1]:
                    by_rank[int(rk_s)] = int(arr[-1])

    for r, s in trophy_map.items():
        by_rank.setdefault(r, s)

    # 단조성 강제 & 3속성 조합 매핑 (하한 미만 1~2속성 미완주 기록 제외)
    out: List[Dict[str, Any]] = []
    prev_sc: Optional[int] = None
    for r in sorted(by_rank.keys()):
        sc = by_rank[r]
        if sc <= 0:
            continue
        if prev_sc is not None and sc > prev_sc:
            continue
        seg = infer_ga_combo(float(sc), combos)
        if seg is None:
            continue
        prev_sc = sc
        out.append({"segment": seg, "score": sc, "rank": r})
    return out, trophy_map


def extract_ga_kr_snapshots(
    season_dir: Path,
    raid_key: str,
    end_dt_kst: datetime,
    combos: Dict[str, Tuple[float, float, int, int]],
    final_kr_curve: Optional[List[Dict[str, Any]]] = None,
    include_latest: bool = False,
) -> List[Dict[str, Any]]:
    cutoffs = load_json(season_dir / "rank_cutoffs.json")
    if not isinstance(cutoffs, dict):
        return []
    cut_times = cutoffs.get("time") or []
    cut_data = cutoffs.get("data") or {}
    if not cut_times:
        return []

    final_by_rank = {int(x["rank"]): int(x["score"]) for x in (final_kr_curve or [])}
    snaps: List[Dict[str, Any]] = []
    end_ms = end_dt_kst.timestamp() * 1000.0
    valid_indices = [i for i, t in enumerate(cut_times) if t <= end_ms]
    if not valid_indices:
        return []

    picked_indices: List[int] = []
    for target_h in SNAPSHOT_HOURS_TARGETS:
        target_ms = (end_dt_kst - timedelta(hours=target_h)).timestamp() * 1000.0
        best_i = min(valid_indices, key=lambda i: abs(cut_times[i] - target_ms))
        if abs(cut_times[best_i] - target_ms) / 3_600_000.0 > 1.5:
            continue
        if best_i not in picked_indices:
            picked_indices.append(best_i)

    if include_latest and valid_indices:
        latest_i = max(valid_indices, key=lambda i: cut_times[i])
        if all(abs(cut_times[latest_i] - cut_times[pi]) / 3_600_000.0 > 0.25 for pi in picked_indices):
            picked_indices.append(latest_i)

    picked_indices.sort(key=lambda i: cut_times[i])
    for best_i in picked_indices:
        dt_c = datetime.fromtimestamp(cut_times[best_i] / 1000.0, KST)
        h_left = round(max(0.1, (end_dt_kst - dt_c).total_seconds() / 3600.0), 2)
        cap_at = dt_c.strftime("%Y-%m-%dT%H:%M:%S+09:00")
        prev_sc: Optional[int] = None
        for rk_str in ("12000", "55000"):
            arr = cut_data.get(rk_str)
            if not (isinstance(arr, list) and best_i < len(arr) and arr[best_i]):
                continue
            sc = int(arr[best_i])
            r = int(rk_str)
            if sc <= 0:
                continue
            if r in final_by_rank and sc > final_by_rank[r]:
                sc = final_by_rank[r]
            seg = infer_ga_combo(float(sc), combos)
            if seg is None:
                continue
            if prev_sc is not None and sc > prev_sc:
                continue
            prev_sc = sc
            snaps.append(
                {
                    "raid_key": raid_key,
                    "captured_at": cap_at,
                    "hours_left": h_left,
                    "source": "arona_icu",
                    "segment": seg,
                    "score": sc,
                    "live_rank": r,
                }
            )
    return snaps


def build_ga_master_rows(
    arona_root: Path,
    kr_srv: str = "srv_7",
    jp_srv: str = "srv_3",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    ga_root = arona_root / "GA"
    kr_root = ga_root / kr_srv
    jp_root = ga_root / jp_srv
    if not jp_root.is_dir():
        return [], [], [], []

    kr_list_raw = (load_json(kr_root / "season_list.json") or {}).get("data") or []
    jp_list_raw = (load_json(jp_root / "season_list.json") or {}).get("data") or []
    kr_meta = {int(x["season"]): x for x in kr_list_raw if isinstance(x, dict) and x.get("season") is not None}
    jp_meta = {int(x["season"]): x for x in jp_list_raw if isinstance(x, dict) and x.get("season") is not None}
    boss_tiers_map = load_boss_tiers_map()

    jp_sids = sorted(
        int(p.name[1:])
        for p in jp_root.iterdir()
        if p.is_dir() and p.name.startswith("S") and p.name[1:].isdigit() and (p / "fine_curve.json").is_file()
    )

    ga_season_rows: List[Dict[str, Any]] = []
    ga_ranking_rows: List[Dict[str, Any]] = []
    ga_snapshot_rows: List[Dict[str, Any]] = []
    ga_summary: List[Dict[str, Any]] = []
    now_kst = datetime.now(KST)

    for sid in jp_sids:
        jm = jp_meta.get(sid)
        if not jm:
            continue
        km = kr_meta.get(sid)
        bi = (km or jm).get("bossInfo") or []
        if len(bi) != 3:
            continue
        boss_id = GA_BOSS_ID_BY_NUM.get(int(bi[0].get("id") or 0))
        if not boss_id or boss_id not in boss_tiers_map:
            continue
        boss_name = str(bi[0].get("name") or boss_id)
        terrain = map_terrain(bi[0].get("map"))
        armor_max_tiers = [GA_DIFF_CODE[int(b["maxDifficulty"])] for b in bi]
        armor_cfg_str = ", ".join(
            f"{GA_ARMOR_CODE[int(b['armorType'])]}:{GA_DIFF_KR[GA_DIFF_CODE[int(b['maxDifficulty'])]]}"
            for b in bi
        )
        combos = build_ga_combo_ranges(boss_id, armor_max_tiers, boss_tiers_map)

        jp_dir = jp_root / f"S{sid:03d}"
        kr_dir = kr_root / f"S{sid:03d}"
        has_kr = kr_dir.is_dir() and ((kr_dir / "fine_curve.json").is_file() or (kr_dir / "rank_cutoffs.json").is_file())

        jp_curve, jp_trophy = reconstruct_ga_curve(jp_dir, combos)
        kr_curve, kr_trophy = reconstruct_ga_curve(kr_dir, combos) if has_kr else ([], {})

        kr_start_dt = parse_dt_kst(km.get("startTime", "")) if km else None
        kr_end_dt = parse_dt_kst(km.get("endTime", "")) if km else None
        if km is None and sid == 37:
            kr_start_str, kr_end_str = "2026-12-29", "2027-01-05"
            kr_status = "upcoming"
        elif kr_end_dt and now_kst > kr_end_dt and has_kr:
            kr_start_str, kr_end_str = str(km.get("startTime", ""))[:10], str(km.get("endTime", ""))[:10]
            kr_status = "finished"
        elif kr_start_dt and now_kst < kr_start_dt:
            kr_start_str, kr_end_str = str(km.get("startTime", ""))[:10], str(km.get("endTime", ""))[:10]
            kr_status = "upcoming"
        elif has_kr:
            kr_start_str, kr_end_str = str(km.get("startTime", ""))[:10], str(km.get("endTime", ""))[:10]
            kr_status = "live"
        else:
            jp_st = parse_dt_kst(jm.get("startTime", ""))
            kr_start_str = (jp_st + timedelta(days=104)).strftime("%Y-%m-%d") if jp_st else ""
            kr_end_str = (jp_st + timedelta(days=111)).strftime("%Y-%m-%d") if jp_st else ""
            kr_status = "upcoming"

        rk = f"GA_{sid:03d}"
        ga_season_rows.append(
            {
                "raid_key": rk,
                "season_id": sid,
                "jp_season_id": sid,
                "mode": "GA",
                "boss_id": boss_id,
                "terrain": terrain,
                "armor_config": armor_cfg_str,
                "jp_start": str(jm.get("startTime", ""))[:10],
                "jp_end": str(jm.get("endTime", ""))[:10],
                "kr_start": kr_start_str,
                "kr_end": kr_end_str,
                "kr_status": kr_status,
            }
        )

        if kr_status == "finished":
            for row in kr_curve:
                ga_ranking_rows.append({"raid_key": rk, "server": "KR", **row})
        for row in jp_curve:
            ga_ranking_rows.append({"raid_key": rk, "server": "JP", **row})

        if kr_end_dt and has_kr:
            ga_snapshot_rows.extend(
                extract_ga_kr_snapshots(
                    kr_dir,
                    rk,
                    kr_end_dt,
                    combos,
                    kr_curve if kr_status == "finished" else None,
                    include_latest=(kr_status == "live"),
                )
            )

        kr_12k = kr_trophy.get(12000)
        jp_20k = jp_trophy.get(20000)
        jp_pts = [(x["rank"], x["score"], x["segment"]) for x in jp_curve]
        jp_eq = interp_rank_at_score(jp_pts, kr_12k) if (kr_12k and jp_pts) else None
        alpha_est = (12000.0 / jp_eq) if (jp_eq and jp_eq > 0) else None
        ga_summary.append(
            {
                "raid_key": rk,
                "season": sid,
                "boss_name": boss_name,
                "boss_id": boss_id,
                "terrain": terrain,
                "kr_status": kr_status,
                "kr_12k": kr_12k,
                "jp_20k": jp_20k,
                "jp_eq_rank": round(jp_eq, 1) if jp_eq else None,
                "alpha_12k": round(alpha_est, 4) if alpha_est else None,
                "kr_pts": len(kr_curve),
                "jp_pts": len(jp_curve),
            }
        )

    return ga_season_rows, ga_ranking_rows, ga_snapshot_rows, ga_summary


def inspect_ga_pairs(arona_root: Path, kr_srv: str = "srv_7", jp_srv: str = "srv_3") -> List[Dict[str, Any]]:
    kr_dir = arona_root / "GA" / kr_srv
    jp_dir = arona_root / "GA" / jp_srv
    if not kr_dir.exists() or not jp_dir.exists():
        return []

    kr_seasons = {int(p.name[1:]) for p in kr_dir.glob("S[0-9]*") if p.is_dir() and p.name[1:].isdigit()}
    jp_seasons = {int(p.name[1:]) for p in jp_dir.glob("S[0-9]*") if p.is_dir() and p.name[1:].isdigit()}
    common = sorted(kr_seasons & jp_seasons)

    rows = []
    for s in common:
        kr_curve, kr_diag = reconstruct_season_curve(kr_dir / f"S{s:03d}", use_score_seg=False)
        jp_curve, jp_diag = reconstruct_season_curve(jp_dir / f"S{s:03d}", use_score_seg=False)
        kr_12k = kr_diag["trophy_cuts"].get(12000)
        jp_20k = jp_diag["trophy_cuts"].get(20000)
        jp_eq_rank = None
        if kr_12k and jp_curve:
            jp_pts = [(x["rank"], x["score"], x["segment"]) for x in jp_curve]
            jp_eq_rank = interp_rank_at_score(jp_pts, kr_12k)
        rows.append(
            {
                "season": s,
                "kr_12k": kr_12k,
                "jp_20k": jp_20k,
                "jp_eq_rank": round(jp_eq_rank, 0) if jp_eq_rank else None,
                "alpha_12k": round(12000.0 / jp_eq_rank, 3) if jp_eq_rank and jp_eq_rank > 0 else None,
                "kr_pts": len(kr_curve),
                "jp_pts": len(jp_curve),
            }
        )
    return rows


# =============================================================================
# 4. raid_master_input.xlsx 유연 업서트 (기존 시트 헤더 자동 유지)
# =============================================================================
def upsert_excel_sheet(
    xlsx_path: Path,
    sheet_name: str,
    new_rows: List[Dict[str, Any]],
    key_cols: List[str],
    sort_keys: Optional[List[Tuple[str, bool]]] = None,
) -> Tuple[int, int]:
    wb = openpyxl.load_workbook(xlsx_path)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"엑셀 파일에 '{sheet_name}' 시트가 없습니다.")

    ws = wb[sheet_name]
    all_vals = list(ws.iter_rows(values_only=True))
    if not all_vals:
        wb.close()
        raise ValueError(f"'{sheet_name}' 시트에 헤더 행이 없습니다.")

    headers = [str(h).strip() if h is not None else "" for h in all_vals[0]]
    existing: List[Dict[str, Any]] = []
    for r in all_vals[1:]:
        if all(v is None or str(v).strip() == "" for v in r):
            continue
        existing.append({headers[i]: (r[i] if i < len(r) else None) for i in range(len(headers))})

    def make_key(d: Dict[str, Any]) -> Tuple[str, ...]:
        return tuple(str(d.get(k, "")).strip() for k in key_cols)

    index_by_key = {make_key(row): idx for idx, row in enumerate(existing)}
    added = 0
    updated = 0

    for nr in new_rows:
        filtered = {h: nr.get(h, None) for h in headers}
        k = make_key(filtered)
        if k in index_by_key:
            idx = index_by_key[k]
            # 기존에 값이 있는데 새 값이 None인 컬럼(예: armor_config)은 기존 값 보존
            merged = dict(existing[idx])
            for h, v in filtered.items():
                if v is not None:
                    merged[h] = v
            existing[idx] = merged
            updated += 1
        else:
            index_by_key[k] = len(existing)
            existing.append(filtered)
            added += 1

    if sort_keys:
        for col, asc in reversed(sort_keys):
            if col in headers:
                def _sk(row: Dict[str, Any], c: str = col):
                    v = row.get(c)
                    if v is None or str(v).strip() == "":
                        return (2, 0.0, "")
                    try:
                        return (0, float(v), "")
                    except (TypeError, ValueError):
                        return (1, 0.0, str(v))
                existing.sort(key=_sk, reverse=not asc)

    # 시트 데이터 재기록 (헤더 스타일 유지)
    if ws.max_row > 1:
        ws.delete_rows(2, ws.max_row - 1)
    for row in existing:
        ws.append([row.get(h) for h in headers])

    wb.save(xlsx_path)
    wb.close()
    return added, updated


# =============================================================================
# 5. 메인 CLI
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="arona_data -> raid_master_input.xlsx 자동 변환·검증기")
    parser.add_argument("--arona-dir", type=Path, default=Path("arona_data"), help="수집 루트 폴더")
    parser.add_argument("--xlsx", type=Path, default=Path("raid_master_input.xlsx"), help="마스터 엑셀 경로")
    parser.add_argument("--kr-srv", type=str, default="srv_7", help="한섭 서버 폴더명 (기본 srv_7)")
    parser.add_argument("--jp-srv", type=str, default="srv_3", help="일섭 서버 폴더명 (기본 srv_3)")
    parser.add_argument("--merge-xlsx", action="store_true", help="검증된 TA 데이터를 raid_master_input.xlsx에 적재")
    parser.add_argument("--include-snapshots", action="store_true", help="KR 시계열 스냅샷도 snapshots 시트에 적재")
    args = parser.parse_args()

    boss_map = load_existing_boss_map(args.xlsx)
    ta_pairs = pair_ta_seasons(args.arona_dir, kr_srv=args.kr_srv, jp_srv=args.jp_srv)

    print(f"================ [총력전(TA) JP-KR 자동 매칭 결과: {len(ta_pairs)}시즌] ================")
    season_rows: List[Dict[str, Any]] = []
    ranking_rows: List[Dict[str, Any]] = []
    snapshot_rows: List[Dict[str, Any]] = []
    summary_export: List[Dict[str, Any]] = []

    header = (
        f"{'RaidKey':<7} | {'KR↔JP':<10} | {'보스(id)':<22} | {'지형':<3} | "
        f"{'KR 12k컷':>10} | {'JP 20k컷':>10} | {'JP대응등수':>9} | {'α(12k)':>6} | {'곡선점(KR/JP)':<11} | {'복원오차(KR)'}"
    )
    print(header)
    print("-" * len(header))

    for pair in ta_pairs:
        rk = pair["raid_key"]
        km, jm = pair["kr_meta"], pair["jp_meta"]
        boss_name = str(km.get("boss", ""))
        boss_id = resolve_boss_id(boss_name, km.get("bossId"), boss_map)
        terrain = map_terrain(km.get("map"))

        has_kr_data = pair["kr_dir"].is_dir() and any(
            (pair["kr_dir"] / fn).is_file()
            for fn in ("score_distribute.json", "trophy_cuts.json", "rank_cutoffs.json")
        )
        if has_kr_data:
            kr_curve, kr_diag = reconstruct_season_curve(pair["kr_dir"])
        else:
            kr_curve = []
            kr_diag = {"trophy_cuts": {}, "hist_check": None, "highest_segment": "", "bounds": []}
        jp_curve, jp_diag = reconstruct_season_curve(pair["jp_dir"])

        kr_12k = kr_diag["trophy_cuts"].get(12000)
        jp_20k = jp_diag["trophy_cuts"].get(20000)
        jp_pts = [(x["rank"], x["score"], x["segment"]) for x in jp_curve]
        jp_eq = interp_rank_at_score(jp_pts, kr_12k) if (kr_12k and jp_pts) else None
        alpha_est = (12000.0 / jp_eq) if (jp_eq and jp_eq > 0) else None

        kr_err = kr_diag["hist_check"]["mae_pts"] if kr_diag["hist_check"] else None
        err_str = f"{kr_err:,.0f}pt" if kr_err is not None else "-"

        print(
            f"{rk:<7} | S{pair['kr_season']:02d}↔S{pair['jp_season']:02d}    | "
            f"{f'{boss_name}({boss_id})':<22} | {terrain:<3} | "
            f"{(f'{kr_12k:,}' if kr_12k else '-'):>10} | "
            f"{(f'{jp_20k:,}' if jp_20k else '-'):>10} | "
            f"{(f'{jp_eq:,.0f}위' if jp_eq else '-'):>9} | "
            f"{(f'{alpha_est:.3f}' if alpha_est else '-'):>6} | "
            f"{len(kr_curve):>3}/{len(jp_curve):<7} | {err_str}"
        )

        # 시즌 메타데이터 행 (upcoming / live / finished 3상태 분리)
        kr_start_dt = parse_dt_kst(km.get("startTime", ""))
        kr_end_dt = parse_dt_kst(km.get("endTime", ""))
        now_kst = datetime.now(KST)
        if kr_end_dt and now_kst > kr_end_dt and has_kr_data:
            kr_status = "finished"
        elif kr_start_dt and now_kst < kr_start_dt:
            kr_status = "upcoming"
        elif has_kr_data:
            kr_status = "live"
        else:
            kr_status = "upcoming"
        top_seg = kr_diag.get("highest_segment") or jp_diag.get("highest_segment") or "Torment"
        max_tier_kr = {"Lunatic": "루나틱", "Torment": "토먼트", "Insane": "인세인"}.get(
            top_seg, top_seg
        )

        season_rows.append(
            {
                "raid_key": rk,
                "season_id": pair["kr_season"],
                "jp_season_id": pair["jp_season"],
                "mode": "TA",
                "boss_id": boss_id,
                "terrain": terrain,
                "armor_config": f"기본:{max_tier_kr}",
                "jp_start": str(jm.get("startTime", ""))[:10],
                "jp_end": str(jm.get("endTime", ""))[:10],
                "kr_start": str(km.get("startTime", ""))[:10],
                "kr_end": str(km.get("endTime", ""))[:10],
                "kr_status": kr_status,
            }
        )

        if kr_status == "finished":
            for row in kr_curve:
                ranking_rows.append({"raid_key": rk, "server": "KR", **row})
        for row in jp_curve:
            ranking_rows.append({"raid_key": rk, "server": "JP", **row})

        if kr_end_dt and has_kr_data:
            snaps = extract_kr_snapshots(pair["kr_dir"], rk, kr_end_dt, kr_diag["bounds"])
            snapshot_rows.extend(snaps)

        summary_export.append(
            {
                "raid_key": rk,
                "kr_season": pair["kr_season"],
                "jp_season": pair["jp_season"],
                "boss_name": boss_name,
                "boss_id": boss_id,
                "terrain": terrain,
                "kr_12k": kr_12k,
                "jp_20k": jp_20k,
                "jp_eq_rank_at_kr_12k": round(jp_eq, 1) if jp_eq else None,
                "alpha_at_12k": round(alpha_est, 4) if alpha_est else None,
                "kr_curve_points": len(kr_curve),
                "jp_curve_points": len(jp_curve),
                "kr_hist_check": kr_diag["hist_check"],
                "jp_hist_check": jp_diag["hist_check"],
            }
        )

    # 대결전(GA) 페어 변환 및 병합 대상 합류
    ga_s_rows, ga_r_rows, ga_sn_rows, ga_rows = build_ga_master_rows(
        args.arona_dir, kr_srv=args.kr_srv, jp_srv=args.jp_srv
    )
    if ga_rows:
        print(f"\n================ [대결전(GA) JP-KR 매칭·변환: {len(ga_rows)}시즌] ================")
        for g in ga_rows:
            k12 = f"{g['kr_12k']:,}" if g["kr_12k"] else "-"
            j20 = f"{g['jp_20k']:,}" if g["jp_20k"] else "-"
            jeq = f"{g['jp_eq_rank']:,.0f}위" if g["jp_eq_rank"] else "-"
            alp = f"{g['alpha_12k']:.3f}" if g["alpha_12k"] else "-"
            print(
                f"  {g['raid_key']} ({g['kr_status']:<8}) | {g['boss_name']}({g['terrain']}) | "
                f"KR 12k: {k12:>11} | JP 20k: {j20:>11} | JP대응: {jeq:>8} | α={alp} | 점(KR/JP): {g['kr_pts']}/{g['jp_pts']}"
            )
        season_rows.extend(ga_s_rows)
        ranking_rows.extend(ga_r_rows)
        snapshot_rows.extend(ga_sn_rows)

    # 요약 JSON 저장
    summary_path = args.arona_dir / "paired_summary.json"
    summary_path.write_text(
        json.dumps({"ta_pairs": summary_export, "ga_pairs": ga_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[요약 리포트 저장] {summary_path}")
    print(
        f"[변환 준비 완료] TA 시즌 {len(season_rows)}개 | rankings {len(ranking_rows):,}행 | "
        f"KR snapshots {len(snapshot_rows):,}행"
    )

    if not args.merge_xlsx:
        print("\n[미리보기 완료] 엑셀에 반영하려면 --merge-xlsx (스냅샷 포함 시 --include-snapshots) 옵션을 추가하세요.")
        return

    if not args.xlsx.exists():
        raise FileNotFoundError(f"대상 엑셀 파일을 찾을 수 없습니다: {args.xlsx}")

    s_add, s_upd = upsert_excel_sheet(
        args.xlsx, "seasons", season_rows, key_cols=["raid_key"], sort_keys=[("raid_key", True)]
    )
    r_add, r_upd = upsert_excel_sheet(
        args.xlsx,
        "rankings",
        ranking_rows,
        key_cols=["raid_key", "server", "rank"],
        sort_keys=[("raid_key", True), ("server", True), ("rank", True)],
    )
    print(f"\n[엑셀 병합 완료] {args.xlsx}")
    print(f"  - seasons  : 신규 {s_add}행, 갱신 {s_upd}행")
    print(f"  - rankings : 신규 {r_add}행, 갱신 {r_upd}행")

    if args.include_snapshots and snapshot_rows:
        sn_add, sn_upd = upsert_excel_sheet(
            args.xlsx,
            "snapshots",
            snapshot_rows,
            key_cols=["raid_key", "captured_at", "live_rank"],
            sort_keys=[("raid_key", True), ("hours_left", False), ("live_rank", True)],
        )
        print(f"  - snapshots: 신규 {sn_add}행, 갱신 {sn_upd}행")


if __name__ == "__main__":
    main()
