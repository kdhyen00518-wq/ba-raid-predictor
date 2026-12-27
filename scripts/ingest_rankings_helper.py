from __future__ import annotations

import argparse
import itertools
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
import pandas as pd

from raid_data_pipeline import TIER_PRIORITY, TIER_SHORT
from raid_excel_importer import (
    clean_float,
    clean_str,
    normalize_datetime_kst,
    normalize_tier,
    parse_armor_config,
    parse_segment_spec,
)

KST = timezone(timedelta(hours=9))
SHEET_ORDER = ["bosses", "seasons", "rankings", "sub_raids", "snapshots", "tier_overrides"]
VALID_SOURCES = {"plana", "yuzutrend", "mollulog", "manual"}

# 체크포인트 감사 기준 등수 및 스냅샷 시점
JP_TARGET_RANKS = [1, 100, 500, 1000, 3000, 5000, 8000, 10000, 12000, 16000, 20000]
KR_TARGET_RANKS = [1, 100, 1000, 5000, 10000, 12000, 15000, 20000]
SNAPSHOT_TARGET_HOURS = [72.0, 48.0, 24.0, 6.0]

TIER_KEYWORD_RE = re.compile(
    r"(?<![A-Za-z가-힣])(Lunatic|Torment|Insane|Extreme|Hardcore|Very\s?Hard|Hard|Normal|"
    r"루나틱|토먼트|인세인|익스트림|익스|하드코어|하코|베리하드|베하|하드|노말|노멀)(?![A-Za-z가-힣])",
    re.IGNORECASE,
)
GA_COMBO_RE = re.compile(
    r"(?<![A-Za-z가-힣0-9])((?:Hc|Vh|[LTIEHN])\d+(?:[_\-+](?:Hc|Vh|[LTIEHN])\d+)*)(?![A-Za-z가-힣0-9])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TierRange:
    floor_score: float
    score_per_sec: float
    max_score: float


@dataclass(frozen=True)
class SeasonContext:
    raid_key: str
    mode: str
    boss_id: str
    armor_config: Dict[str, str]
    tier_ranges: Dict[str, TierRange]
    ga_combo_ranges: Dict[str, Tuple[float, float, int]]  # combo -> (floor, max, tier_spread)


@dataclass(frozen=True)
class ParsedRow:
    rank: int
    score: float
    explicit_seg: Optional[str]
    raw_line: str


# =============================================================================
# 1. 마스터 엑셀에서 보스 점수표 & 시즌 컨텍스트 로드
# =============================================================================
def load_season_context(xlsx_path: Path, raid_key: str) -> SeasonContext:
    xl = pd.ExcelFile(xlsx_path, engine="openpyxl")
    bosses_df = xl.parse("bosses")
    seasons_df = xl.parse("seasons")
    bosses_df.columns = [str(c).strip().lower() for c in bosses_df.columns]
    seasons_df.columns = [str(c).strip().lower() for c in seasons_df.columns]

    s_match = seasons_df[seasons_df["raid_key"].astype(str).str.strip() == raid_key]
    if s_match.empty:
        raise ValueError(
            f"seasons 시트에 '{raid_key}'가 없습니다. 먼저 seasons 시트에 해당 시즌 행을 추가하세요."
        )
    s_row = s_match.iloc[0]
    mode = (clean_str(s_row.get("mode")) or "").upper()
    boss_id = clean_str(s_row.get("boss_id")) or ""
    armor_config = parse_armor_config(s_row.get("armor_config"))

    b_rows = bosses_df[bosses_df["boss_id"].astype(str).str.strip() == boss_id]
    if b_rows.empty:
        raise ValueError(f"bosses 시트에 boss_id '{boss_id}'가 없습니다.")

    tier_ranges: Dict[str, TierRange] = {}
    for _, r in b_rows.iterrows():
        t = normalize_tier(r["tier"])
        tier_ranges[t] = TierRange(
            floor_score=clean_float(r["floor_score"], "floor_score"),
            score_per_sec=clean_float(r["score_per_sec"], "score_per_sec"),
            max_score=clean_float(r["max_score"], "max_score"),
        )

    # tier_overrides 시트가 있고 해당 시즌 오버라이드가 존재하면 덮어쓰기
    if "tier_overrides" in xl.sheet_names:
        ovr_df = xl.parse("tier_overrides")
        ovr_df.columns = [str(c).strip().lower() for c in ovr_df.columns]
        if not ovr_df.empty and "raid_key" in ovr_df.columns:
            o_match = ovr_df[ovr_df["raid_key"].astype(str).str.strip() == raid_key]
            for _, r in o_match.iterrows():
                t = normalize_tier(r["tier"])
                tier_ranges[t] = TierRange(
                    floor_score=clean_float(r["floor_score"], "floor_score"),
                    score_per_sec=clean_float(r["score_per_sec"], "score_per_sec"),
                    max_score=clean_float(r["max_score"], "max_score"),
                )

    # GA 모드라면 armor_config 기준 가능한 3속성 조합 대역 사전 계산
    ga_combo_ranges: Dict[str, Tuple[float, float, int]] = {}
    if mode == "GA":
        # 각 속성별 개방 최고 난이도 ~ Hardcore까지 조합 생성
        per_armor_options: List[List[str]] = []
        for max_t in armor_config.values():
            max_idx = TIER_PRIORITY.index(max_t)
            opts = [t for t in TIER_PRIORITY[max_idx:5] if t in tier_ranges]  # Lunatic..Hardcore
            per_armor_options.append(opts)

        for triple in itertools.product(*per_armor_options):
            cnt = Counter(triple)
            c_key = "_".join(f"{TIER_SHORT[t]}{cnt[t]}" for t in TIER_PRIORITY if cnt.get(t, 0) > 0)
            if c_key in ga_combo_ranges:
                continue
            fl = sum(c * tier_ranges[t].floor_score for t, c in cnt.items())
            mx = sum(c * tier_ranges[t].max_score for t, c in cnt.items())
            idxs = [TIER_PRIORITY.index(t) for t in cnt.keys()]
            spread = max(idxs) - min(idxs)
            ga_combo_ranges[c_key] = (fl, mx, spread)

    return SeasonContext(
        raid_key=raid_key,
        mode=mode,
        boss_id=boss_id,
        armor_config=armor_config,
        tier_ranges=tier_ranges,
        ga_combo_ranges=ga_combo_ranges,
    )


# =============================================================================
# 2. 클립보드 / 파일 텍스트 및 CSV 유연 파서
# =============================================================================
def read_clipboard_text() -> str:
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    try:
        text = root.clipboard_get()
    except tk.TclError as exc:
        raise ValueError("클립보드가 비어 있거나 텍스트 형식이 아닙니다.") from exc
    finally:
        root.destroy()
    return text


def get_score_bounds(ctx: SeasonContext, target: str) -> Tuple[float, float]:
    """현재 작업(TA / GA 총점 / GA 개별 속성)의 이론상 최소·최대 점수 범위."""
    if ctx.mode == "GA" and target in ("rankings", "snapshots"):
        floors = [v[0] for v in ctx.ga_combo_ranges.values()]
        maxes = [v[1] for v in ctx.ga_combo_ranges.values()]
        return (min(floors) * 0.95, max(maxes) * 1.02)

    floors = [v.floor_score for v in ctx.tier_ranges.values()]
    maxes = [v.max_score for v in ctx.tier_ranges.values()]
    return (min(floors) * 0.95, max(maxes) * 1.02)


def try_parse_structured_csv(csv_path: Path) -> Optional[List[ParsedRow]]:
    """헤더가 명확한 CSV(rank/순위, score/점수)인 경우 직접 파싱."""
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception:
        return None
    if df.empty or len(df.columns) < 2:
        return None

    col_map = {str(c).strip().lower(): c for c in df.columns}
    rank_col = next(
        (col_map[k] for k in ("rank", "live_rank", "순위", "등수", "ranking", "pos") if k in col_map),
        None,
    )
    score_col = next(
        (col_map[k] for k in ("score", "total_score", "점수", "포인트", "pt", "pts") if k in col_map),
        None,
    )
    if not rank_col or not score_col:
        return None

    seg_col = next(
        (col_map[k] for k in ("segment", "tier", "difficulty", "난이도", "조합", "combo") if k in col_map),
        None,
    )

    rows: List[ParsedRow] = []
    for _, r in df.dropna(subset=[rank_col, score_col]).iterrows():
        try:
            rk = int(round(clean_float(r[rank_col], "rank")))
            sc = clean_float(r[score_col], "score")
        except ValueError:
            continue
        seg = clean_str(r[seg_col]) if seg_col else None
        rows.append(ParsedRow(rank=rk, score=sc, explicit_seg=seg, raw_line=f"{rk},{sc}"))
    return rows


def extract_explicit_segment(line: str, is_ga_total: bool) -> Tuple[Optional[str], str]:
    """행에서 난이도/조합 키워드를 추출하고 숫자 혼선 방지를 위해 제거."""
    if is_ga_total:
        m_combo = GA_COMBO_RE.search(line)
        if m_combo:
            token = m_combo.group(1)
            cleaned = line[: m_combo.start()] + " " + line[m_combo.end() :]
            return token, cleaned
    m_tier = TIER_KEYWORD_RE.search(line)
    if m_tier:
        token = m_tier.group(1)
        cleaned = line[: m_tier.start()] + " " + line[m_tier.end() :]
        return token, cleaned
    return None, line


def strip_non_rank_score_noise(line: str) -> str:
    """날짜, 클리어 타임(02:14.321), 퍼센트, 레벨, 파티 수 등 노이즈 숫자 제거."""
    s = re.sub(r"\b\d{4}[-./]\d{1,2}[-./]\d{1,2}\b", " ", line)
    s = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\b", " ", s)
    s = re.sub(r"\bLv\.?\s*\d+\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\d+(?:\.\d+)?\s*%", " ", s)
    s = re.sub(r"\d+\s*(?:파티|팟|부대|회|초|분|시간)", " ", s)
    return s


def parse_free_text(
    raw_text: str,
    ctx: SeasonContext,
    target: str,
) -> List[ParsedRow]:
    """Plana Stats · 유즈트렌드 · 몰루로그 복사 텍스트에서 (rank, score) 자동 추출."""
    is_ga_total = ctx.mode == "GA" and target in ("rankings", "snapshots")
    min_score, max_score = get_score_bounds(ctx, target)

    # 명시적 랭크 표기(#12,000 / 12,000위 / Top 100 / in 12000) 또는 일반 숫자 토큰 매칭
    token_re = re.compile(
        r"(?P<rpre>#|Top\s*|in\s*)?"
        r"(?<![A-Za-z가-힣0-9.])(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?![A-Za-z가-힣0-9.])"
        r"(?P<suf>\s*(?:위|등|st|nd|rd|th|점|pts?|pt))?",
        re.IGNORECASE,
    )

    results: List[ParsedRow] = []
    pending_rank: Optional[Tuple[int, Optional[str], str]] = None
    pending_score: Optional[Tuple[float, Optional[str], str]] = None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        explicit_seg, work = extract_explicit_segment(line, is_ga_total)
        work = strip_non_rank_score_noise(work)

        explicit_ranks: List[int] = []
        explicit_scores: List[float] = []
        cand_ranks: List[int] = []
        cand_scores: List[float] = []

        for m in token_re.finditer(work):
            val = int(m.group("num").replace(",", ""))
            rpre = (m.group("rpre") or "").strip()
            suf = (m.group("suf") or "").strip().lower()

            if rpre or suf in ("위", "등", "st", "nd", "rd", "th"):
                if 1 <= val <= 600_000:
                    explicit_ranks.append(val)
            elif suf in ("점", "pt", "pts"):
                if min_score <= val <= max_score:
                    explicit_scores.append(float(val))
            else:
                if min_score <= val <= max_score:
                    cand_scores.append(float(val))
                elif 1 <= val <= 450_000:
                    cand_ranks.append(val)

        rank_val = explicit_ranks[0] if explicit_ranks else (cand_ranks[0] if cand_ranks else None)
        score_val = explicit_scores[0] if explicit_scores else (cand_scores[0] if cand_scores else None)

        if rank_val is not None and score_val is not None:
            results.append(ParsedRow(rank=rank_val, score=score_val, explicit_seg=explicit_seg, raw_line=line))
            pending_rank = None
            pending_score = None
        elif rank_val is not None and score_val is None:
            if pending_score is not None:
                p_sc, p_seg, p_line = pending_score
                results.append(
                    ParsedRow(
                        rank=rank_val,
                        score=p_sc,
                        explicit_seg=explicit_seg or p_seg,
                        raw_line=f"{p_line} | {line}",
                    )
                )
                pending_score = None
            else:
                pending_rank = (rank_val, explicit_seg, line)
        elif score_val is not None and rank_val is None:
            if pending_rank is not None:
                p_rk, p_seg, p_line = pending_rank
                results.append(
                    ParsedRow(
                        rank=p_rk,
                        score=score_val,
                        explicit_seg=explicit_seg or p_seg,
                        raw_line=f"{p_line} | {line}",
                    )
                )
                pending_rank = None
            else:
                pending_score = (score_val, explicit_seg, line)

    return results


# =============================================================================
# 3. 세그먼트 / 난이도 자동 추정 & 사전 단조성 검증
# =============================================================================
def infer_segment_or_tier(
    ctx: SeasonContext,
    target: str,
    score: float,
    explicit_seg: Optional[str],
    forced_seg: Optional[str],
) -> Tuple[str, Optional[str]]:
    """
    점수로부터 세그먼트(또는 sub_raids의 tier)를 결정하고,
    모호한 중첩 조합이 있으면 알림 메시지를 함께 반환합니다.
    """
    is_ga_total = ctx.mode == "GA" and target in ("rankings", "snapshots")
    chosen_raw = forced_seg or explicit_seg

    if chosen_raw:
        if target == "sub_raids":
            return normalize_tier(chosen_raw), None
        seg_key, _ = parse_segment_spec(ctx.mode, chosen_raw)
        return seg_key, None

    if not is_ga_total:
        # TA 또는 GA 개별 속성: 난이도별 구간이 서로 분리되어 1:1 매핑
        for t in TIER_PRIORITY:
            if t not in ctx.tier_ranges:
                continue
            tr = ctx.tier_ranges[t]
            if tr.floor_score <= score <= tr.max_score:
                return t, None
        raise ValueError(f"점수 {score:,.0f}가 보스 '{ctx.boss_id}'의 어느 난이도 이론 범위에도 속하지 않습니다.")

    # GA 총점 조합 자동 추정
    matches: List[Tuple[int, float, str]] = []
    for c_key, (fl, mx, spread) in ctx.ga_combo_ranges.items():
        if fl <= score <= mx:
            matches.append((spread, -fl, c_key))

    if not matches:
        raise ValueError(
            f"GA 총점 {score:,.0f}가 시즌 {ctx.raid_key}의 개방 난이도 조합 범위를 벗어납니다. "
            f"--segment 옵션으로 직접 지정하거나 점수 오타를 확인하세요."
        )

    matches.sort()
    best_combo = matches[0][2]
    note = None
    if len(matches) > 1:
        others = ", ".join(m[2] for m in matches)
        note = f"점수 {score:,.0f} -> '{best_combo}' 자동 추정 (중첩 가능 조합: {others})"
    return best_combo, note


def check_batch_monotonicity(records: List[Dict[str, Any]], rank_field: str) -> List[str]:
    """엑셀에 기록하기 전 파싱된 묶음 자체의 점수-순위 역전 오류 검출."""
    errs: List[str] = []
    ordered = sorted(records, key=lambda x: (-float(x["score"]), int(x[rank_field])))
    for i in range(1, len(ordered)):
        prev_r, cur_r = ordered[i - 1], ordered[i]
        if float(cur_r["score"]) < float(prev_r["score"]) and int(cur_r[rank_field]) < int(prev_r[rank_field]):
            errs.append(
                f"단조성 위반: ({prev_r['score']:,.0f}점 / {prev_r[rank_field]}위)보다 낮은 점수 "
                f"({cur_r['score']:,.0f}점 / {cur_r[rank_field]}위)의 순위가 더 높습니다."
            )
    return errs


# =============================================================================
# 4. 엑셀 안전 병합 (Upsert + 시트 순서 보존)
# =============================================================================
def upsert_sheet_rows(
    xlsx_path: Path,
    sheet_name: str,
    new_rows: List[Dict[str, Any]],
    key_cols: List[str],
    sort_cols: List[Tuple[str, bool]],
    replace_filter: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    """기존 시트를 보존하며 키 기준 업서트(추가/갱신) 수행 -> (추가 수, 갱신 수) 반환."""
    xl = pd.ExcelFile(xlsx_path, engine="openpyxl")
    if sheet_name in xl.sheet_names:
        existing_df = xl.parse(sheet_name)
        existing_df.columns = [str(c).strip().lower() for c in existing_df.columns]
        existing_df = existing_df.dropna(how="all")
    else:
        existing_df = pd.DataFrame(columns=list(new_rows[0].keys()))

    new_df = pd.DataFrame(new_rows)
    if replace_filter and not existing_df.empty:
        mask = pd.Series(True, index=existing_df.index)
        for col, val in replace_filter.items():
            mask &= existing_df[col].astype(str).str.strip() == str(val).strip()
        existing_df = existing_df[~mask].copy()

    def make_key_series(df: pd.DataFrame) -> pd.Series:
        return df[key_cols].astype(str).agg("||".join, axis=1)

    if existing_df.empty:
        merged = new_df.copy()
        added, updated = len(new_df), 0
    else:
        old_keys = set(make_key_series(existing_df))
        new_keys = set(make_key_series(new_df))
        updated = len(old_keys & new_keys)
        added = len(new_keys - old_keys)

        kept = existing_df[~make_key_series(existing_df).isin(new_keys)]
        merged = pd.concat([kept, new_df], ignore_index=True)

    # 정렬 후 시트 교체
    by_cols = [c for c, _ in sort_cols if c in merged.columns]
    asc_flags = [asc for c, asc in sort_cols if c in merged.columns]
    if by_cols:
        merged = merged.sort_values(by=by_cols, ascending=asc_flags).reset_index(drop=True)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        merged.to_excel(writer, sheet_name=sheet_name, index=False)

    # 6개 시트 순서 고정 유지
    wb = openpyxl.load_workbook(xlsx_path)
    ordered_sheets = [wb[s] for s in SHEET_ORDER if s in wb.sheetnames]
    extra_sheets = [wb[s] for s in wb.sheetnames if s not in SHEET_ORDER]
    wb._sheets = ordered_sheets + extra_sheets
    wb.save(xlsx_path)
    return added, updated


# =============================================================================
# 5. 체크포인트 누락 & 경계 쌍 감사 리포트
# =============================================================================
def find_missing_checkpoints(observed_ranks: List[int], targets: List[int]) -> List[int]:
    """권장 체크포인트 등수 중 ±5%(최소 ±5위) 이내에 관측치가 없는 항목 반환."""
    if not observed_ranks:
        return list(targets)
    max_obs = max(observed_ranks)
    missing = []
    for t in targets:
        # 관측된 최하위 등수보다 훨씬 아래 목표치는 아직 미도달 구간일 수 있으나
        # 플래컷(12,000위)까지는 항상 검사
        if t > max_obs * 1.15 and t > 12000:
            continue
        tol = max(5.0, t * 0.05)
        if not any(abs(r - t) <= tol for r in observed_ranks):
            missing.append(t)
    return missing


def audit_season(xlsx_path: Path, raid_key: str) -> None:
    ctx = load_season_context(xlsx_path, raid_key)
    xl = pd.ExcelFile(xlsx_path, engine="openpyxl")

    print(f"\n================ [체크포인트 감사 리포트: {raid_key} ({ctx.mode} / {ctx.boss_id})] ================")

    # 1) rankings (JP / KR) 감사
    if "rankings" in xl.sheet_names:
        rdf = xl.parse("rankings")
        rdf.columns = [str(c).strip().lower() for c in rdf.columns]
        sub = rdf[rdf["raid_key"].astype(str).str.strip() == raid_key].copy()

        for srv, targets in [("JP", JP_TARGET_RANKS), ("KR", KR_TARGET_RANKS)]:
            s_df = sub[sub["server"].astype(str).str.strip().str.upper() == srv]
            if s_df.empty:
                print(f"  - [{srv} rankings] 데이터 없음")
                continue

            obs_ranks = [int(round(clean_float(x, "rank"))) for x in s_df["rank"]]
            missing = find_missing_checkpoints(obs_ranks, targets)
            print(f"  - [{srv} rankings] 총 {len(s_df)}개 포인트 (범위: {min(obs_ranks):,}위 ~ {max(obs_ranks):,}위)")

            # 세그먼트별 PCHIP 밀도 및 절벽 경계 검사
            seg_bounds: List[Tuple[float, str, int, int, int]] = []
            for seg_raw, grp in s_df.groupby("segment"):
                seg_key, _ = parse_segment_spec(ctx.mode, seg_raw)
                rks = sorted(int(round(clean_float(x, "rank"))) for x in grp["rank"])
                fl = (
                    ctx.ga_combo_ranges[seg_key][0]
                    if (ctx.mode == "GA" and seg_key in ctx.ga_combo_ranges)
                    else ctx.tier_ranges[seg_key].floor_score
                )
                seg_bounds.append((fl, seg_key, len(rks), rks[0], rks[-1]))
                density_flag = " [경고: PCHIP 권장 최소 6개 미만]" if (srv == "JP" and len(rks) < 6) else ""
                print(f"      · {seg_key:8s}: {len(rks):2d}개 ({rks[0]:,}위 ~ {rks[-1]:,}위){density_flag}")

            # 인접 세그먼트 절벽 경계 쌍(상위 최하위 + 하위 1위) 검사
            seg_bounds.sort(reverse=True)
            for i in range(len(seg_bounds) - 1):
                _, hi_seg, _, _, hi_worst = seg_bounds[i]
                _, lo_seg, _, lo_best, _ = seg_bounds[i + 1]
                gap = lo_best - hi_worst
                if gap <= 0:
                    print(f"      [오류] 절벽 순위 역전: {hi_seg} 최하위({hi_worst:,}위) >= {lo_seg} 최상위({lo_best:,}위)")
                elif gap > 50:
                    print(
                        f"      [누락 권장] 절벽 경계 공백({gap:,}명): {hi_seg} 최하위({hi_worst:,}위)와 "
                        f"{lo_seg} 최상위({lo_best:,}위) 사이 실제 난이도 컷 쌍 추가 권장"
                    )

            if missing:
                miss_str = ", ".join(f"{m:,}위" for m in missing)
                print(f"      [권장 체크포인트 누락] {miss_str}")
            else:
                print("      [양호] 핵심 체크포인트가 모두 확보되었습니다.")

    # 2) 대결전 개별 속성 sub_raids 감사
    if ctx.mode == "GA" and "sub_raids" in xl.sheet_names:
        sr_df = xl.parse("sub_raids")
        sr_df.columns = [str(c).strip().lower() for c in sr_df.columns]
        sr_sub = sr_df[sr_df["raid_key"].astype(str).str.strip() == raid_key]
        print("  - [GA sub_raids (속성별 JP 분포)]")
        for armor, max_t in ctx.armor_config.items():
            a_df = sr_sub[sr_sub["armor"].astype(str).str.strip() == armor]
            if a_df.empty:
                print(f"      · {armor}({max_t}): 미입력 (없어도 총점 예측은 가능, 속성별 가성비 분석 시 권장)")
            else:
                rks = sorted(int(round(clean_float(x, "rank"))) for x in a_df["rank"])
                flag = " [권장 5개 미만]" if len(rks) < 5 else ""
                print(f"      · {armor}({max_t}): {len(rks)}개 ({rks[0]:,}위 ~ {rks[-1]:,}위){flag}")

    # 3) 일차별 KR 스냅샷 감사
    if "snapshots" in xl.sheet_names:
        sn_df = xl.parse("snapshots")
        sn_df.columns = [str(c).strip().lower() for c in sn_df.columns]
        sn_sub = sn_df[sn_df["raid_key"].astype(str).str.strip() == raid_key]
        if sn_sub.empty:
            print("  - [KR snapshots] 미입력 (초기에는 기본 진행률 프로파일 사용)")
        else:
            hrs_list = sorted({round(clean_float(h, "hours_left"), 1) for h in sn_sub["hours_left"]}, reverse=True)
            miss_h = [h for h in SNAPSHOT_TARGET_HOURS if not any(abs(x - h) <= 3.0 for x in hrs_list)]
            print(f"  - [KR snapshots] 기록된 시점(hours_left): {hrs_list}")
            if miss_h:
                print(f"      [권장 시점 누락] {miss_h}h 전")


# =============================================================================
# 6. CLI 메인 실행부
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plana Stats·유즈트렌드·몰루로그 복사 텍스트/CSV -> raid_master_input.xlsx 정제·병합·감사 도우미"
    )
    parser.add_argument("--xlsx", type=Path, default=Path("raid_master_input.xlsx"), help="대상 마스터 엑셀 경로")
    parser.add_argument("--raid-key", type=str, default=None, help="대상 시즌 키 (예: TA_080, GA_028)")
    parser.add_argument(
        "--target",
        choices=["rankings", "sub_raids", "snapshots"],
        default="rankings",
        help="병합할 대상 시트 (기본: rankings)",
    )
    parser.add_argument("--server", choices=["JP", "KR"], default="JP", help="서버 구분 (rankings/sub_raids용)")
    parser.add_argument("--armor", type=str, default=None, help="대결전 sub_raids용 속성명 (예: 경장갑)")
    parser.add_argument("--segment", type=str, default=None, help="모든 입력 행에 강제 지정할 난이도/조합 (선택)")
    parser.add_argument("--hours-left", type=float, default=None, help="snapshots용 마감까지 남은 시간 (예: 48)")
    parser.add_argument("--captured-at", type=str, default=None, help="snapshots용 캡처 시각 (생략 시 현재 KST)")
    parser.add_argument("--source", choices=sorted(VALID_SOURCES), default="plana", help="snapshots 출처 태그")
    parser.add_argument("--input", type=Path, default=None, help="입력 .txt 또는 .csv 파일 경로")
    parser.add_argument("--clipboard", action="store_true", help="Windows 클립보드 텍스트에서 직접 읽기")
    parser.add_argument("--replace-season", action="store_true", help="해당 시즌·서버의 기존 행을 비우고 새로 대체")
    parser.add_argument("--dry-run", action="store_true", help="엑셀을 수정하지 않고 파싱·추정 결과만 미리 보기")
    parser.add_argument("--audit", action="store_true", help="입력 없이 현재 엑셀의 체크포인트 누락만 감사")

    args = parser.parse_args()

    if not args.xlsx.exists():
        raise FileNotFoundError(f"{args.xlsx} 파일이 없습니다.")

    # 감사 전용 모드
    if args.audit:
        if args.raid_key:
            audit_season(args.xlsx, args.raid_key)
        else:
            sdf = pd.read_excel(args.xlsx, sheet_name="seasons", engine="openpyxl")
            sdf.columns = [str(c).strip().lower() for c in sdf.columns]
            for rk in sdf["raid_key"].dropna().astype(str).str.strip().unique():
                audit_season(args.xlsx, rk)
        return

    if not args.raid_key:
        parser.error("--raid-key를 지정하세요 (예: --raid-key TA_080).")

    if not args.clipboard and not args.input:
        parser.error("--clipboard 또는 --input 파일 경로 중 하나를 지정하세요.")

    ctx = load_season_context(args.xlsx, args.raid_key)

    # 1) 원본 텍스트/CSV 파싱
    parsed: Optional[List[ParsedRow]] = None
    if args.input:
        if args.input.suffix.lower() == ".csv":
            parsed = try_parse_structured_csv(args.input)
        if parsed is None:
            raw_text = args.input.read_text(encoding="utf-8-sig")
            parsed = parse_free_text(raw_text, ctx, args.target)
    else:
        raw_text = read_clipboard_text()
        parsed = parse_free_text(raw_text, ctx, args.target)

    if not parsed:
        print("[실패] 입력에서 유효한 (순위, 점수) 쌍을 찾지 못했습니다. 복사한 텍스트 형식을 확인하세요.")
        sys.exit(1)

    # 2) 대상 시트 레코드 조립 + 세그먼트 자동 추정
    records: List[Dict[str, Any]] = []
    ambiguity_notes: List[str] = []

    if args.target == "sub_raids":
        if ctx.mode != "GA":
            raise ValueError("sub_raids 시트는 대결전(GA) 시즌에만 사용할 수 있습니다.")
        if not args.armor or args.armor not in ctx.armor_config:
            raise ValueError(f"--armor에 유효한 속성을 지정하세요: {list(ctx.armor_config.keys())}")
    elif args.target == "snapshots":
        if args.hours_left is None:
            raise ValueError("snapshots 입력 시 --hours-left (예: 48)가 필수입니다.")
        cap_at = (
            normalize_datetime_kst(args.captured_at)
            if args.captured_at
            else datetime.now(KST).strftime("%Y-%m-%dT%H:%M:%S+09:00")
        )

    for p in parsed:
        seg_or_tier, note = infer_segment_or_tier(ctx, args.target, p.score, p.explicit_seg, args.segment)
        if note:
            ambiguity_notes.append(note)

        if args.target == "rankings":
            records.append(
                {
                    "raid_key": args.raid_key,
                    "server": args.server,
                    "segment": seg_or_tier,
                    "score": int(round(p.score)),
                    "rank": int(p.rank),
                }
            )
        elif args.target == "sub_raids":
            records.append(
                {
                    "raid_key": args.raid_key,
                    "server": args.server,
                    "armor": args.armor,
                    "tier": seg_or_tier,
                    "score": int(round(p.score)),
                    "rank": int(p.rank),
                }
            )
        else:
            records.append(
                {
                    "raid_key": args.raid_key,
                    "captured_at": cap_at,
                    "hours_left": float(args.hours_left),
                    "source": args.source,
                    "segment": seg_or_tier,
                    "score": int(round(p.score)),
                    "live_rank": int(p.rank),
                }
            )

    # 3) 사전 단조성 검증 (역전 오타 즉시 차단)
    rank_col = "live_rank" if args.target == "snapshots" else "rank"
    mono_errs = check_batch_monotonicity(records, rank_field=rank_col)

    print(f"=== [파싱 결과 미리보기: {args.raid_key} -> {args.target} ({len(records)}행)] ===")
    print(pd.DataFrame(records).to_string(index=False))

    if ambiguity_notes:
        print("\n[조합 중첩 추정 참고]")
        for n in ambiguity_notes[:10]:
            print(f"  - {n}")

    if mono_errs:
        print("\n[중단] 단조성 오류가 감지되어 엑셀에 저장하지 않았습니다:")
        for e in mono_errs:
            print(f"  - {e}")
        sys.exit(1)

    if args.dry_run:
        print("\n[Dry-Run 완료] 엑셀 파일은 수정되지 않았습니다.")
        return

    # 4) 엑셀 안전 업서트
    if args.target == "rankings":
        added, updated = upsert_sheet_rows(
            args.xlsx,
            "rankings",
            records,
            key_cols=["raid_key", "server", "rank"],
            sort_cols=[("raid_key", True), ("server", True), ("rank", True), ("score", False)],
            replace_filter={"raid_key": args.raid_key, "server": args.server} if args.replace_season else None,
        )
    elif args.target == "sub_raids":
        added, updated = upsert_sheet_rows(
            args.xlsx,
            "sub_raids",
            records,
            key_cols=["raid_key", "server", "armor", "tier", "rank"],
            sort_cols=[("raid_key", True), ("server", True), ("armor", True), ("rank", True)],
            replace_filter=(
                {"raid_key": args.raid_key, "server": args.server, "armor": args.armor}
                if args.replace_season
                else None
            ),
        )
    else:
        added, updated = upsert_sheet_rows(
            args.xlsx,
            "snapshots",
            records,
            key_cols=["raid_key", "captured_at", "hours_left", "live_rank"],
            sort_cols=[("raid_key", True), ("hours_left", False), ("captured_at", True), ("live_rank", True)],
            replace_filter=None,
        )

    print(f"\n[엑셀 병합 완료] {args.xlsx} ({args.target} 시트) -> 신규 {added}행 추가, 기존 {updated}행 갱신")

    # 5) 병합 직후 해당 시즌 체크포인트 누락 감사 자동 출력
    audit_season(args.xlsx, args.raid_key)


if __name__ == "__main__":
    main()