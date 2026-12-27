from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from raid_data_pipeline import (
    TIER_PRIORITY,
    TIER_SHORT,
    RaidDataValidator,
    build_seasons_index,
    canonical_armor_signature,
    load_master_dataset,
)

SCHEMA_VERSION = "1.0.0"

# 한글·약어·대소문자 혼용 입력을 표준 난이도명으로 통일
TIER_ALIASES: Dict[str, str] = {
    "lunatic": "Lunatic", "루나틱": "Lunatic", "l": "Lunatic",
    "torment": "Torment", "토먼트": "Torment", "t": "Torment",
    "insane": "Insane", "인세인": "Insane", "i": "Insane",
    "extreme": "Extreme", "익스트림": "Extreme", "익스": "Extreme", "e": "Extreme",
    "hardcore": "Hardcore", "하드코어": "Hardcore", "하코": "Hardcore", "hc": "Hardcore",
    "veryhard": "VeryHard", "very hard": "VeryHard", "베리하드": "VeryHard", "베하": "VeryHard", "vh": "VeryHard",
    "hard": "Hard", "하드": "Hard", "h": "Hard",
    "normal": "Normal", "노말": "Normal", "노멀": "Normal", "n": "Normal",
}

SHORT_TO_TIER: Dict[str, str] = {v.upper(): k for k, v in TIER_SHORT.items()}
VALID_SOURCES = {"plana", "yuzutrend", "mollulog", "manual"}


# =============================================================================
# 1. 입력값 정제 및 파싱 유틸리티
# =============================================================================
def is_blank(val: Any) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(val, str) and val.strip() == ""


def clean_str(val: Any) -> Optional[str]:
    if is_blank(val):
        return None
    return str(val).strip()


def clean_float(val: Any, field_name: str) -> float:
    if is_blank(val):
        raise ValueError(f"필수 숫자 필드 '{field_name}'가 비어 있습니다.")
    if isinstance(val, (int, float)):
        return float(val)
    text = re.sub(r"[\s,점위%]+", "", str(val).strip())
    return float(text)


def clean_int(val: Any, field_name: str) -> int:
    return int(round(clean_float(val, field_name)))


def clean_bool(val: Any, default: bool = False) -> bool:
    if is_blank(val):
        return default
    if isinstance(val, bool):
        return val
    text = str(val).strip().lower()
    if text in ("true", "1", "y", "yes", "t", "o"):
        return True
    if text in ("false", "0", "n", "no", "f", "x"):
        return False
    return default


def normalize_tier(raw: Any) -> str:
    s = clean_str(raw)
    if not s:
        raise ValueError("난이도(tier) 값이 비어 있습니다.")
    key = re.sub(r"[\s_-]+", "", s).lower()
    if key in TIER_ALIASES:
        return TIER_ALIASES[key]
    raise ValueError(f"인식할 수 없는 난이도명입니다: '{s}'")


def normalize_date_str(val: Any) -> Optional[str]:
    """엑셀 날짜 셀 또는 문자열('2026.04.07', '2026/4/7') -> 'YYYY-MM-DD'."""
    if is_blank(val):
        return None
    if isinstance(val, (pd.Timestamp, datetime)):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, date):
        return val.isoformat()
    text = str(val).strip().replace(".", "-").replace("/", "-")
    dt = pd.to_datetime(text)
    return dt.strftime("%Y-%m-%d")


def normalize_datetime_kst(val: Any) -> str:
    """스냅샷 시각 -> ISO-8601 date-time (타임존 없으면 KST +09:00 부여)."""
    if is_blank(val):
        raise ValueError("스냅샷의 captured_at 값이 비어 있습니다.")
    if isinstance(val, (pd.Timestamp, datetime)):
        ts = pd.Timestamp(val)
    else:
        text = str(val).strip().replace(".", "-").replace("/", "-")
        ts = pd.to_datetime(text)
    if ts.tzinfo is None:
        return ts.strftime("%Y-%m-%dT%H:%M:%S+09:00")
    return ts.isoformat()


def parse_armor_config(raw: Any) -> Dict[str, str]:
    """예: '경장갑:토먼트, 중장갑:토먼트, 특수장갑:인세인' -> {'경장갑': 'Torment', ...}."""
    s = clean_str(raw)
    if not s:
        raise ValueError("armor_config가 비어 있습니다.")
    result: Dict[str, str] = {}
    for token in re.split(r"[,;\n]+", s):
        token = token.strip()
        if not token:
            continue
        if ":" not in token and "=" not in token:
            raise ValueError(f"armor_config 항목 '{token}'은 '속성:난이도' 형식이어야 합니다.")
        armor, tier = re.split(r"[:=]", token, maxsplit=1)
        result[armor.strip()] = normalize_tier(tier)
    return result


def parse_segment_spec(mode: str, raw_segment: Any) -> Tuple[str, Dict[str, int]]:
    """
    세그먼트 키를 정규화하고 tier_counts를 자동 역산합니다.
    - TA: '토먼트' / 'Torment' -> ('Torment', {'Torment': 1})
    - GA: 'T2_I1' / 'I3' -> ('T2_I1', {'Torment': 2, 'Insane': 1})
    """
    seg = clean_str(raw_segment)
    if not seg:
        raise ValueError("segment 값이 비어 있습니다.")

    if mode == "TA":
        norm_t = normalize_tier(seg)
        return norm_t, {norm_t: 1}

    # GA 조합 코드 파싱 (예: T2_I1, L1_T1_I1, I3, T1_I1_E1)
    tier_counts: Dict[str, int] = {}
    parts = [p.strip() for p in re.split(r"[_\-+]+", seg) if p.strip()]
    for part in parts:
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", part)
        if not m:
            raise ValueError(
                f"GA 세그먼트 '{seg}'를 파싱할 수 없습니다. 'T1_I2', 'T2_I1', 'I3' 형식을 사용하세요."
            )
        code, cnt_str = m.group(1).upper(), m.group(2)
        if code not in SHORT_TO_TIER:
            raise ValueError(f"알 수 없는 난이도 약어 '{code}' (세그먼트 '{seg}')")
        t_name = SHORT_TO_TIER[code]
        tier_counts[t_name] = tier_counts.get(t_name, 0) + int(cnt_str)

    # 표준 키로 재정렬 (상위 난이도 우선)
    canon_key = "_".join(
        f"{TIER_SHORT[t]}{tier_counts[t]}"
        for t in TIER_PRIORITY
        if tier_counts.get(t, 0) > 0
    )
    return canon_key, tier_counts


def normalize_df_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    # 완전 공백 행 제거
    return df.dropna(how="all").reset_index(drop=True)


# =============================================================================
# 2. 소스 로더 (.xlsx 통합 파일 또는 CSV 폴더)
# =============================================================================
def read_tables(input_path: Path) -> Dict[str, pd.DataFrame]:
    required_names = ["bosses", "seasons", "rankings"]
    optional_names = ["sub_raids", "snapshots", "tier_overrides"]
    tables: Dict[str, pd.DataFrame] = {}

    if input_path.is_file() and input_path.suffix.lower() in (".xlsx", ".xlsm"):
        xl = pd.ExcelFile(input_path, engine="openpyxl")
        sheet_lookup = {s.strip().lower(): s for s in xl.sheet_names}
        for name in required_names + optional_names:
            if name in sheet_lookup:
                tables[name] = normalize_df_columns(xl.parse(sheet_lookup[name]))
    elif input_path.is_dir():
        for name in required_names + optional_names:
            csv_file = input_path / f"{name}.csv"
            if csv_file.exists():
                # UTF-8-SIG로 엑셀에서 저장한 한글 CSV BOM 자동 처리
                tables[name] = normalize_df_columns(pd.read_csv(csv_file, encoding="utf-8-sig"))
    else:
        raise ValueError(f"지원하지 않는 입력 경로입니다 (.xlsx 파일 또는 CSV 디렉터리 필요): {input_path}")

    missing = [r for r in required_names if r not in tables or tables[r].empty]
    if missing:
        raise ValueError(f"필수 시트/CSV가 누락되었거나 비어 있습니다: {missing}")

    return tables


# =============================================================================
# 3. 마스터 JSON 변환 로직
# =============================================================================
def build_bosses_doc(bosses_df: pd.DataFrame) -> Dict[str, Any]:
    bosses_map: Dict[str, Dict[str, Any]] = {}

    for idx, row in bosses_df.iterrows():
        row_no = idx + 2
        boss_id = clean_str(row.get("boss_id"))
        if not boss_id:
            raise ValueError(f"[bosses {row_no}행] boss_id가 비어 있습니다.")

        name_kr = clean_str(row.get("name_kr"))
        if not name_kr:
            raise ValueError(f"[bosses {row_no}행] name_kr이 비어 있습니다.")

        time_limit = clean_int(row.get("time_limit_sec"), f"bosses[{row_no}].time_limit_sec")
        tier = normalize_tier(row.get("tier"))

        entry = bosses_map.setdefault(
            boss_id,
            {
                "name_kr": name_kr,
                "time_limit_sec": time_limit,
                "default_tiers": {},
            },
        )
        name_jp = clean_str(row.get("name_jp"))
        if name_jp and "name_jp" not in entry:
            entry["name_jp"] = name_jp

        if entry["time_limit_sec"] != time_limit:
            raise ValueError(
                f"[bosses {row_no}행] '{boss_id}'의 time_limit_sec가 행마다 불일치합니다 "
                f"({entry['time_limit_sec']} vs {time_limit})."
            )

        entry["default_tiers"][tier] = {
            "floor_score": clean_float(row.get("floor_score"), f"bosses[{row_no}].floor_score"),
            "score_per_sec": clean_float(row.get("score_per_sec"), f"bosses[{row_no}].score_per_sec"),
            "max_score": clean_float(row.get("max_score"), f"bosses[{row_no}].max_score"),
        }

    # 난이도 키를 상위 난이도 순으로 정렬해 JSON 가독성 유지
    for b in bosses_map.values():
        b["default_tiers"] = {
            t: b["default_tiers"][t]
            for t in TIER_PRIORITY
            if t in b["default_tiers"]
        }

    return {"schema_version": SCHEMA_VERSION, "bosses": bosses_map}


def build_season_docs(tables: Dict[str, pd.DataFrame]) -> List[Tuple[str, Dict[str, Any]]]:
    seasons_df = tables["seasons"]
    rankings_df = tables["rankings"]
    sub_raids_df = tables.get("sub_raids")
    snapshots_df = tables.get("snapshots")
    overrides_df = tables.get("tier_overrides")

    # raid_key별 빠른 조회용 그룹화
    rank_groups = {
        str(k).strip(): g for k, g in rankings_df.groupby("raid_key")
    }
    sub_groups = (
        {str(k).strip(): g for k, g in sub_raids_df.groupby("raid_key")}
        if sub_raids_df is not None and not sub_raids_df.empty
        else {}
    )
    snap_groups = (
        {str(k).strip(): g for k, g in snapshots_df.groupby("raid_key")}
        if snapshots_df is not None and not snapshots_df.empty
        else {}
    )
    ovr_groups = (
        {str(k).strip(): g for k, g in overrides_df.groupby("raid_key")}
        if overrides_df is not None and not overrides_df.empty
        else {}
    )

    outputs: List[Tuple[str, Dict[str, Any]]] = []

    for idx, row in seasons_df.iterrows():
        row_no = idx + 2
        raid_key = clean_str(row.get("raid_key"))
        if not raid_key:
            raise ValueError(f"[seasons {row_no}행] raid_key가 비어 있습니다.")

        mode = (clean_str(row.get("mode")) or "").upper()
        if mode not in ("TA", "GA"):
            raise ValueError(f"[seasons {row_no}행] mode는 'TA' 또는 'GA'여야 합니다: '{mode}'")

        season_id = clean_int(row.get("season_id"), f"seasons[{row_no}].season_id")
        boss_id = clean_str(row.get("boss_id"))
        terrain = clean_str(row.get("terrain"))
        if not boss_id or not terrain:
            raise ValueError(f"[seasons {row_no}행] boss_id와 terrain은 필수입니다.")

        armor_cfg = parse_armor_config(row.get("armor_config"))
        raw_sig = clean_str(row.get("armor_signature"))
        armor_sig = raw_sig if raw_sig else canonical_armor_signature(mode, armor_cfg)

        # 1) rankings 파싱 & segments 자동 수집
        segments: Dict[str, Dict[str, Any]] = {}
        jp_points: List[Dict[str, Any]] = []
        kr_points: List[Dict[str, Any]] = []

        r_grp = rank_groups.get(raid_key)
        if r_grp is not None:
            for r_idx, r_row in r_grp.iterrows():
                server = (clean_str(r_row.get("server")) or "").upper()
                if server not in ("JP", "KR"):
                    raise ValueError(f"[rankings {raid_key}] server는 'JP' 또는 'KR'여야 합니다: '{server}'")
                seg_key, tier_counts = parse_segment_spec(mode, r_row.get("segment"))
                segments.setdefault(seg_key, {"tier_counts": tier_counts})

                pt = {
                    "segment": seg_key,
                    "score": clean_float(r_row.get("score"), f"rankings[{raid_key}].score"),
                    "rank": clean_int(r_row.get("rank"), f"rankings[{raid_key}].rank"),
                }
                if server == "JP":
                    jp_points.append(pt)
                else:
                    kr_points.append(pt)

        # 순위 오름차순, 동순위 점수 내림차순 정렬 (Git diff 안정화)
        jp_points.sort(key=lambda x: (x["rank"], -x["score"]))
        kr_points.sort(key=lambda x: (x["rank"], -x["score"]))

        # 2) kr_progress_snapshots 파싱
        snapshots_out: List[Dict[str, Any]] = []
        s_grp = snap_groups.get(raid_key)
        if s_grp is not None:
            grouped_snaps: Dict[Tuple[str, float, str], List[Dict[str, Any]]] = {}
            for _, s_row in s_grp.iterrows():
                cap_at = normalize_datetime_kst(s_row.get("captured_at"))
                hrs = clean_float(s_row.get("hours_left"), f"snapshots[{raid_key}].hours_left")
                src_raw = (clean_str(s_row.get("source")) or "manual").lower()
                src = src_raw if src_raw in VALID_SOURCES else "manual"

                seg_key, tier_counts = parse_segment_spec(mode, s_row.get("segment"))
                segments.setdefault(seg_key, {"tier_counts": tier_counts})

                grouped_snaps.setdefault((cap_at, hrs, src), []).append(
                    {
                        "segment": seg_key,
                        "score": clean_float(s_row.get("score"), f"snapshots[{raid_key}].score"),
                        "live_rank": clean_int(s_row.get("live_rank"), f"snapshots[{raid_key}].live_rank"),
                    }
                )

            for (cap_at, hrs, src), pts in sorted(grouped_snaps.items(), key=lambda x: (-x[0][1], x[0][0])):
                pts.sort(key=lambda p: (p["live_rank"], -p["score"]))
                snapshots_out.append(
                    {
                        "captured_at": cap_at,
                        "hours_left": hrs,
                        "source": src,
                        "points": pts,
                    }
                )

        # 3) schedule 구성 (schema의 non-nullable 필드는 값이 있을 때만 포함)
        raw_status = (clean_str(row.get("kr_status")) or "").lower()
        if raw_status in ("upcoming", "live", "finished"):
            kr_status = raw_status
        elif kr_points:
            kr_status = "finished"
        elif snapshots_out:
            kr_status = "live"
        else:
            kr_status = "upcoming"

        schedule: Dict[str, Any] = {"kr_status": kr_status}
        jp_start = normalize_date_str(row.get("jp_start"))
        jp_end = normalize_date_str(row.get("jp_end"))
        kr_start = normalize_date_str(row.get("kr_start"))
        kr_end = normalize_date_str(row.get("kr_end"))
        if jp_start:
            schedule["jp_start"] = jp_start
        if jp_end:
            schedule["jp_end"] = jp_end
        if kr_start is not None:
            schedule["kr_start"] = kr_start
        if kr_end is not None:
            schedule["kr_end"] = kr_end

        # 4) 시즌 JSON 조립
        doc: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "raid_key": raid_key,
            "season_id": season_id,
            "mode": mode,
            "boss_id": boss_id,
            "terrain": terrain,
            "armor_signature": armor_sig,
            "armor_config": armor_cfg,
            "is_legacy_rules": clean_bool(row.get("is_legacy_rules"), default=False),
            "schedule": schedule,
            "segments": segments,
            "rankings": {
                "jp": jp_points,
                "kr": kr_points if kr_points else None,
            },
        }

        notes = clean_str(row.get("notes"))
        if notes:
            doc["notes"] = notes

        # 5) 선택적 tier_overrides
        o_grp = ovr_groups.get(raid_key)
        if o_grp is not None:
            overrides: Dict[str, Any] = {}
            for _, o_row in o_grp.iterrows():
                t = normalize_tier(o_row.get("tier"))
                overrides[t] = {
                    "floor_score": clean_float(o_row.get("floor_score"), f"tier_overrides[{raid_key}].floor_score"),
                    "score_per_sec": clean_float(o_row.get("score_per_sec"), f"tier_overrides[{raid_key}].score_per_sec"),
                    "max_score": clean_float(o_row.get("max_score"), f"tier_overrides[{raid_key}].max_score"),
                }
            if overrides:
                doc["tier_overrides"] = overrides

        # 6) 선택적 대결전 개별 속성 sub_raids
        sub_grp = sub_groups.get(raid_key)
        if sub_grp is not None:
            sub_jp: Dict[str, List[Dict[str, Any]]] = {}
            for _, sr_row in sub_grp.iterrows():
                srv = (clean_str(sr_row.get("server")) or "JP").upper()
                if srv != "JP":
                    continue
                armor = clean_str(sr_row.get("armor"))
                if not armor:
                    raise ValueError(f"[sub_raids {raid_key}] armor가 비어 있습니다.")
                sub_jp.setdefault(armor, []).append(
                    {
                        "tier": normalize_tier(sr_row.get("tier")),
                        "score": clean_float(sr_row.get("score"), f"sub_raids[{raid_key}].score"),
                        "rank": clean_int(sr_row.get("rank"), f"sub_raids[{raid_key}].rank"),
                    }
                )
            for pts in sub_jp.values():
                pts.sort(key=lambda x: (TIER_PRIORITY.index(x["tier"]), x["rank"], -x["score"]))
            if sub_jp:
                doc["sub_raids"] = {"jp": sub_jp}

        if snapshots_out:
            doc["kr_progress_snapshots"] = snapshots_out

        filename = f"{raid_key}_{boss_id}.json"
        outputs.append((filename, doc))

    return outputs


# =============================================================================
# 4. 스테이징 변환 -> 즉시 RaidDataValidator 검증 -> 최종 반영
# =============================================================================
def run_import_and_validate(
    input_path: Path,
    out_dir: Path,
    schemas_dir: Optional[Path] = None,
    force_write_on_error: bool = False,
    clean_seasons_dir: bool = False,
) -> int:
    tables = read_tables(input_path)
    bosses_doc = build_bosses_doc(tables["bosses"])
    season_docs = build_season_docs(tables)

    with tempfile.TemporaryDirectory() as tmp:
        stage_root = Path(tmp)
        stage_seasons = stage_root / "seasons"
        stage_seasons.mkdir(parents=True)

        stage_bosses_path = stage_root / "bosses.json"
        stage_bosses_path.write_text(
            json.dumps(bosses_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for fname, doc in season_docs:
            (stage_seasons / fname).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        # 즉시 RaidDataValidator 검증 실행
        validator = RaidDataValidator(
            bosses_path=stage_bosses_path,
            seasons_dir=stage_seasons,
            schemas_dir=schemas_dir,
        )
        issues = validator.validate_all()
        errors = [i for i in issues if i.severity == "ERROR"]
        warnings = [i for i in issues if i.severity == "WARNING"]

        print(f"=== 변환 완료: 보스 {len(bosses_doc['bosses'])}종, 시즌 {len(season_docs)}개 ===")
        print(f"=== 검증 결과: ERROR {len(errors)}건 / WARNING {len(warnings)}건 ===")
        for iss in issues:
            print(f"[{iss.severity:7s}] {iss.file} @ {iss.path} :: {iss.message}")

        if errors and not force_write_on_error:
            print("\n[중단] ERROR가 발견되어 실제 출력 폴더를 수정하지 않았습니다. 위 항목을 수정 후 재실행하세요.")
            return 1

        # 검증 통과 시(또는 --force) 실제 out_dir에 반영
        out_seasons = out_dir / "seasons"
        out_seasons.mkdir(parents=True, exist_ok=True)
        if clean_seasons_dir:
            for old_file in out_seasons.glob("*.json"):
                old_file.unlink()

        shutil.copy2(stage_bosses_path, out_dir / "bosses.json")
        for fname, _ in season_docs:
            shutil.copy2(stage_seasons / fname, out_seasons / fname)

        # 로더 최종 확인 + seasons_index.json 자동 갱신
        if not errors:
            loaded_seasons, snap_df, _ = load_master_dataset(
                bosses_path=out_dir / "bosses.json",
                seasons_dir=out_seasons,
                schemas_dir=schemas_dir,
                strict=True,
                include_legacy=True,
            )
            build_seasons_index(loaded_seasons, out_dir / "seasons_index.json")
            print(
                f"\n[성공] '{out_dir}'에 저장 및 seasons_index.json 생성 완료 "
                f"(시즌 {len(loaded_seasons)}개, 스냅샷 포인트 {len(snap_df)}건)"
            )
        else:
            print(f"\n[강제 저장] --force 옵션으로 '{out_dir}'에 저장했습니다 (ERROR {len(errors)}건 미해결).")
        return 0 if not errors else 1


# =============================================================================
# 5. 바로 입력 가능한 샘플 엑셀 템플릿 생성기 (--init-template)
# =============================================================================
def create_sample_template(xlsx_path: Path) -> None:
    bosses_rows = [
        {"boss_id": "binah", "name_kr": "비나", "name_jp": "ビナー", "time_limit_sec": 180, "tier": "Torment", "floor_score": 38176000, "score_per_sec": 2880, "max_score": 40000000},
        {"boss_id": "binah", "name_kr": "비나", "name_jp": "ビナー", "time_limit_sec": 180, "tier": "Insane", "floor_score": 25856000, "score_per_sec": 1920, "max_score": 27800000},
        {"boss_id": "kaiten_fx_mk0", "name_kr": "카이텐저", "name_jp": "KAITEN FX Mk.0", "time_limit_sec": 240, "tier": "Torment", "floor_score": 38176000, "score_per_sec": 2880, "max_score": 40000000},
        {"boss_id": "kaiten_fx_mk0", "name_kr": "카이텐저", "name_jp": "KAITEN FX Mk.0", "time_limit_sec": 240, "tier": "Insane", "floor_score": 25856000, "score_per_sec": 1920, "max_score": 27800000},
    ]

    seasons_rows = [
        {
            "raid_key": "TA_074", "season_id": 74, "mode": "TA", "boss_id": "binah", "terrain": "야외",
            "armor_config": "중장갑:토먼트", "armor_signature": "",
            "jp_start": "2025-10-01", "jp_end": "2025-10-08",
            "kr_start": "2026-04-01", "kr_end": "2026-04-08",
            "kr_status": "finished", "is_legacy_rules": False, "notes": "총력전 샘플",
        },
        {
            "raid_key": "GA_021", "season_id": 21, "mode": "GA", "boss_id": "kaiten_fx_mk0", "terrain": "야외",
            "armor_config": "경장갑:토먼트, 중장갑:토먼트, 특수장갑:인세인", "armor_signature": "",
            "jp_start": "2025-10-15", "jp_end": "2025-10-22",
            "kr_start": "2026-04-15", "kr_end": "2026-04-22",
            "kr_status": "finished", "is_legacy_rules": False, "notes": "대결전 2토먼트 샘플",
        },
    ]

    rankings_rows = [
        # TA_074 JP (PCHIP 최소 6포인트 충족)
        {"raid_key": "TA_074", "server": "JP", "segment": "토먼트", "score": "39,550,000", "rank": 1},
        {"raid_key": "TA_074", "server": "JP", "segment": "토먼트", "score": "39,480,000", "rank": 500},
        {"raid_key": "TA_074", "server": "JP", "segment": "토먼트", "score": "39,350,000", "rank": 3000},
        {"raid_key": "TA_074", "server": "JP", "segment": "토먼트", "score": "39,200,000", "rank": 10000},
        {"raid_key": "TA_074", "server": "JP", "segment": "토먼트", "score": "38,950,000", "rank": 18000},
        {"raid_key": "TA_074", "server": "JP", "segment": "토먼트", "score": "38,500,000", "rank": 24000},
        {"raid_key": "TA_074", "server": "JP", "segment": "인세인", "score": "27,650,000", "rank": 24001},
        {"raid_key": "TA_074", "server": "JP", "segment": "인세인", "score": "27,500,000", "rank": 35000},
        {"raid_key": "TA_074", "server": "JP", "segment": "인세인", "score": "27,300,000", "rank": 50000},
        {"raid_key": "TA_074", "server": "JP", "segment": "인세인", "score": "27,100,000", "rank": 65000},
        {"raid_key": "TA_074", "server": "JP", "segment": "인세인", "score": "26,800,000", "rank": 80000},
        {"raid_key": "TA_074", "server": "JP", "segment": "인세인", "score": "26,400,000", "rank": 95000},
        # TA_074 KR
        {"raid_key": "TA_074", "server": "KR", "segment": "토먼트", "score": "39,580,000", "rank": 1},
        {"raid_key": "TA_074", "server": "KR", "segment": "토먼트", "score": "39,180,000", "rank": 12000},
        {"raid_key": "TA_074", "server": "KR", "segment": "토먼트", "score": "38,600,000", "rank": 16500},
        # GA_021 JP
        {"raid_key": "GA_021", "server": "JP", "segment": "T2_I1", "score": 106850000, "rank": 1},
        {"raid_key": "GA_021", "server": "JP", "segment": "T2_I1", "score": 106400000, "rank": 500},
        {"raid_key": "GA_021", "server": "JP", "segment": "T2_I1", "score": 105900000, "rank": 2000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T2_I1", "score": 105100000, "rank": 5000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T2_I1", "score": 104300000, "rank": 9000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T2_I1", "score": 103200000, "rank": 14000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T1_I2", "score": 94200000, "rank": 14001},
        {"raid_key": "GA_021", "server": "JP", "segment": "T1_I2", "score": 93800000, "rank": 17000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T1_I2", "score": 93300000, "rank": 20000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T1_I2", "score": 92800000, "rank": 23000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T1_I2", "score": 92300000, "rank": 26000},
        {"raid_key": "GA_021", "server": "JP", "segment": "T1_I2", "score": 91800000, "rank": 28000},
        # GA_021 KR
        {"raid_key": "GA_021", "server": "KR", "segment": "T2_I1", "score": 106980000, "rank": 1},
        {"raid_key": "GA_021", "server": "KR", "segment": "T1_I2", "score": 93900000, "rank": 12000},
    ]

    sub_raids_rows = [
        {"raid_key": "GA_021", "server": "JP", "armor": "경장갑", "tier": "토먼트", "score": 39580000, "rank": 1},
        {"raid_key": "GA_021", "server": "JP", "armor": "경장갑", "tier": "토먼트", "score": 38900000, "rank": 15000},
        {"raid_key": "GA_021", "server": "JP", "armor": "중장갑", "tier": "토먼트", "score": 39450000, "rank": 1},
        {"raid_key": "GA_021", "server": "JP", "armor": "특수장갑", "tier": "인세인", "score": 27690000, "rank": 1},
    ]

    snapshots_rows = [
        {"raid_key": "TA_074", "captured_at": "2026-04-06 04:00:00", "hours_left": 48.0, "source": "plana", "segment": "토먼트", "score": "39,180,000", "live_rank": "7,800위"},
        {"raid_key": "GA_021", "captured_at": "2026-04-20 04:00:00", "hours_left": 48.0, "source": "plana", "segment": "T1_I2", "score": 93900000, "live_rank": 7400},
    ]

    overrides_cols = ["raid_key", "tier", "floor_score", "score_per_sec", "max_score"]

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame(bosses_rows).to_excel(writer, sheet_name="bosses", index=False)
        pd.DataFrame(seasons_rows).to_excel(writer, sheet_name="seasons", index=False)
        pd.DataFrame(rankings_rows).to_excel(writer, sheet_name="rankings", index=False)
        pd.DataFrame(sub_raids_rows).to_excel(writer, sheet_name="sub_raids", index=False)
        pd.DataFrame(snapshots_rows).to_excel(writer, sheet_name="snapshots", index=False)
        pd.DataFrame(columns=overrides_cols).to_excel(writer, sheet_name="tier_overrides", index=False)

    print(f"[템플릿 생성 완료] {xlsx_path}")


# =============================================================================
# 6. CLI 진입점
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="블루 아카이브 총력전·대결전 엑셀/CSV -> 마스터 JSON 변환 및 즉시 검증기"
    )
    parser.add_argument(
        "--init-template",
        type=Path,
        default=None,
        help="바로 입력 가능한 샘플 엑셀(.xlsx) 템플릿을 생성합니다.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="입력 .xlsx 파일 경로 또는 CSV 파일들이 들어 있는 폴더 경로",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="마스터 JSON을 저장할 출력 루트 폴더 (기본값: ./data)",
    )
    parser.add_argument(
        "--schemas-dir",
        type=Path,
        default=None,
        help="Draft 2020-12 JSON 스키마 폴더 경로 (선택, 예: ./data/schemas)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="변환 성공 시 기존 seasons/*.json 파일을 정리하고 새 결과로 교체합니다.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="검증 ERROR가 있어도 디버깅용으로 출력 폴더에 강제 저장합니다.",
    )

    args = parser.parse_args()

    if args.init_template:
        create_sample_template(args.init_template)
        return

    if not args.input:
        parser.error("--input 또는 --init-template 중 하나를 지정해야 합니다.")

    exit_code = run_import_and_validate(
        input_path=args.input,
        out_dir=args.out_dir,
        schemas_dir=args.schemas_dir,
        force_write_on_error=args.force,
        clean_seasons_dir=args.clean,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()