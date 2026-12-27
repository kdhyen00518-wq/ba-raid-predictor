from __future__ import annotations

import json
from pathlib import Path

import openpyxl
import pandas as pd

# 난이도별 (Clear Score, score_per_sec)
TIER_COMMON = {
    "Lunatic":  (17_710_000, 2880),
    "Torment":  (12_200_000, 2400),
    "Insane":   (6_800_000,  1920),
    "Extreme":  (4_000_000,  1440),
    "Hardcore": (2_000_000,   960),
    "VeryHard": (1_000_000,   480),
    "Hard":     (500_000,     240),
    "Normal":   (250_000,     120),
}

# 제한시간(180 / 240 / 270초)별 체력 점수 (HP Score)
HP_SCORES = {
    180: {
        "Lunatic":  25_525_000,
        "Torment":  18_876_000,
        "Insane":   12_449_600,
        "Extreme":   5_392_000,
        "Hardcore":  1_832_000,
        "VeryHard":    916_000,
        "Hard":        458_000,
        "Normal":      229_000,
    },
    240: {
        "Lunatic":  26_315_000,
        "Torment":  19_508_000,
        "Insane":   14_216_600,
        "Extreme":   6_160_000,
        "Hardcore":  2_216_000,
        "VeryHard":  1_108_000,
        "Hard":        554_000,
        "Normal":      277_000,
    },
    270: {
        "Lunatic":  26_954_000,
        "Torment":  20_302_000,
        "Insane":   14_941_016,
        "Extreme":   6_578_880,
        "Hardcore":  2_437_600,
        "VeryHard":  1_218_800,
        "Hard":        609_400,
        "Normal":      304_700,
    },
}

# 주요 총력전·대결전 보스 14종 마스터 목록
BOSSES = [
    ("binah",         "비나",          "ビナー",           180),
    ("kaiten_fx_mk0", "카이텐저",       "KAITEN FX Mk.0",  180),
    ("chesed",        "헤세드",         "ケセド",           240),
    ("shirokuro",     "시로 & 쿠로",    "シロ＆クロ",        240),
    ("hieronymus",    "예로니무스",     "ヒエロニムス",      240),
    ("perorodzilla",  "페로로지라",     "ペロロジラ",        240),
    ("hod",           "호드",          "ホド",             240),
    ("goz",           "고즈",          "ゴズ",             240),
    ("gregorius",     "그레고리오",     "グレゴリオ",        240),
    ("hovercraft",    "호버크래프트",   "ホバークラフト",     240),
    ("kurokage",      "묘귀 쿠로카게",  "妙鬼クロカゲ",       240),
    ("geburah",       "게부라",         "ゲブラ",           240),
    ("yesod",         "예소드",         "イェソド",          270),
    ("drum_can_crab", "드럼통 게",      "ドラム缶ガニ",      270),
]


def build_bosses_df() -> pd.DataFrame:
    rows = []
    for boss_id, name_kr, name_jp, time_sec in BOSSES:
        hp_map = HP_SCORES[time_sec]
        for tier, (clear_s, per_sec) in TIER_COMMON.items():
            floor_s = clear_s + hp_map[tier]
            max_s = floor_s + 3600 * per_sec
            rows.append(
                {
                    "boss_id": boss_id,
                    "name_kr": name_kr,
                    "name_jp": name_jp,
                    "time_limit_sec": time_sec,
                    "tier": tier,
                    "floor_score": floor_s,
                    "score_per_sec": per_sec,
                    "max_score": max_s,
                }
            )
    return pd.DataFrame(rows)


def patch_bosses_schema(schema_path: Path) -> None:
    if not schema_path.exists():
        return
    doc = json.loads(schema_path.read_text(encoding="utf-8"))
    tl = doc["properties"]["bosses"]["additionalProperties"]["properties"]["time_limit_sec"]
    if 270 not in tl.get("enum", []):
        tl["enum"] = sorted(set(tl.get("enum", [180, 240])) | {270})
        schema_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[스키마 업데이트] {schema_path} -> time_limit_sec enum: {tl['enum']}")


def main() -> None:
    xlsx_path = Path("raid_master_input.xlsx")
    schema_path = Path("data/schemas/bosses.schema.json")

    patch_bosses_schema(schema_path)
    df_bosses = build_bosses_df()

    if not xlsx_path.exists():
        raise FileNotFoundError(f"{xlsx_path}가 없습니다. 먼저 1단계 템플릿을 생성하세요.")

    # 기존 시트(seasons, rankings 등)는 보존하고 bosses 시트만 교체
    with pd.ExcelWriter(xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        df_bosses.to_excel(writer, sheet_name="bosses", index=False)

    # bosses 시트를 맨 앞(인덱스 0)으로 이동해 보기 좋게 정리
    wb = openpyxl.load_workbook(xlsx_path)
    if "bosses" in wb.sheetnames:
        ws = wb["bosses"]
        wb._sheets.remove(ws)
        wb._sheets.insert(0, ws)
        wb.save(xlsx_path)

    print(f"[완료] {xlsx_path}의 bosses 시트에 보스 {len(BOSSES)}종 × {len(TIER_COMMON)}난이도({len(df_bosses)}행) 반영 완료")


if __name__ == "__main__":
    main()