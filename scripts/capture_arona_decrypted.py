from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from playwright.sync_api import sync_playwright

KST = timezone(timedelta(hours=9))

SCORE_NUM_RE = re.compile(r"\b(?:[1-9]\d{7}|1[0-5]\d{7})\b")
RAID_KEYS_RE = re.compile(
    r"(rank|score|season|raid|boss|tier|cutoff|distribute|eliminate|torment|insane|lunatic|record)",
    re.IGNORECASE,
)

# 브라우저가 응답을 복호화한 뒤 JSON.parse()에 넘기는 순간 평문을 Python으로 전달
INIT_HOOK_JS = r"""
(() => {
  const origParse = JSON.parse;
  const seen = new Set();

  JSON.parse = function (text, reviver) {
    const result = origParse.call(this, text, reviver);
    try {
      if (typeof text === "string" && text.length >= 40 && text.length <= 8_000_000) {
        // 암호화된 껍데기 응답({ code: 200, crypt: true, data: "..." })은 제외
        if (result && typeof result === "object" && result.crypt === true && typeof result.data === "string") {
          return result;
        }
        // 학생/아이템/장비 정적 사전 파일 제외
        if (
          text.includes('"FavorItemTags"') ||
          text.includes('"CraftQuality"') ||
          text.includes('"BulletType"') ||
          text.includes('"LevelUpFeedExp"')
        ) {
          return result;
        }

        const head = text.slice(0, 6000);
        const looksRelevant =
          /(rank|score|season|raid|boss|tier|cutoff|distribute|eliminate|torment|insane|lunatic|record)/i.test(head) ||
          /\b(?:[1-9]\d{7}|1[0-5]\d{7})\b/.test(head);

        if (looksRelevant) {
          const sig = `${text.length}:${text.slice(0, 100)}:${text.slice(-60)}`;
          if (!seen.has(sig)) {
            seen.add(sig);
            if (typeof window.__py_capture_json === "function") {
              window.__py_capture_json(text, location.href);
            }
          }
        }
      }
    } catch (_) {}
    return result;
  };
})();
"""


def trim_for_preview(obj: Any, max_list: int = 3, max_keys: int = 20, depth: int = 0) -> Any:
    if depth >= 5:
        return "... (깊이 생략)"
    if isinstance(obj, list):
        n = len(obj)
        out = [trim_for_preview(x, max_list, max_keys, depth + 1) for x in obj[:max_list]]
        if n > max_list:
            out.append(f"... (총 {n:,}개 중 앞 {max_list}개)")
        return out
    if isinstance(obj, dict):
        keys = list(obj.keys())
        out = {str(k): trim_for_preview(obj[k], max_list, max_keys, depth + 1) for k in keys[:max_keys]}
        if len(keys) > max_keys:
            out["__more_keys__"] = f"... (외 {len(keys) - max_keys:,}개 키)"
        return out
    if isinstance(obj, str) and len(obj) > 160:
        return obj[:160] + f"... (길이 {len(obj):,})"
    return obj


def describe_shape(obj: Any) -> str:
    if isinstance(obj, list):
        extra = ""
        if obj and isinstance(obj[0], dict):
            extra = f", 첫 항목 키=[{', '.join(list(obj[0].keys())[:8])}]"
        elif obj:
            extra = f", 첫 항목={type(obj[0]).__name__}"
        return f"Array(len={len(obj):,}{extra})"
    if isinstance(obj, dict):
        return f"Object(keys={len(obj):,}: [{', '.join(list(obj.keys())[:10])}])"
    return type(obj).__name__


def calc_score(raw_text: str) -> int:
    score = 0
    sample = raw_text[:40000]
    nums = SCORE_NUM_RE.findall(sample)
    if len(nums) >= 5:
        score += 50
    elif len(nums) >= 1:
        score += 20
    hits = set(m.group(1).lower() for m in RAID_KEYS_RE.finditer(sample[:15000]))
    score += min(40, len(hits) * 8)
    if len(raw_text) >= 10_000:
        score += 10
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description="arona.icu 복호화된 랭킹 JSON 브라우저 캡처 도구")
    parser.add_argument("--url", type=str, default="https://arona.icu/raidRank", help="접속할 URL")
    parser.add_argument("--out-dir", type=Path, default=Path("arona_dumps"), help="저장 폴더")
    parser.add_argument("--preview-lines", type=int, default=35, help="리포트 미리보기 줄 수")
    args = parser.parse_args()

    ts = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    dump_dir = args.out_dir / f"arona_{ts}"
    raw_dir = dump_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    captured: List[Dict[str, Any]] = []

    def on_captured(raw_text: str, page_url: str) -> None:
        try:
            parsed = json.loads(raw_text)
        except Exception:
            return
        idx = len(captured) + 1
        rel = calc_score(raw_text)
        shape = describe_shape(parsed)
        raw_file = raw_dir / f"decrypted_{idx:02d}.json"
        raw_file.write_text(
            json.dumps(parsed, ensure_ascii=False, indent=2) if len(raw_text) <= 2_000_000 else raw_text,
            encoding="utf-8",
        )
        captured.append(
            {
                "idx": idx,
                "rel": rel,
                "size": len(raw_text.encode("utf-8")),
                "shape": shape,
                "page_url": page_url,
                "raw_file": f"raw/decrypted_{idx:02d}.json",
                "parsed": parsed,
            }
        )
        tag = "[★ 점수/랭킹 유력]" if rel >= 40 else "[포착]"
        print(f"  {tag} #{idx:02d} ({len(raw_text):,}B | {rel}점) {shape}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="ko-KR")
        page = context.new_page()

        page.expose_function("__py_capture_json", on_captured)
        page.add_init_script(INIT_HOOK_JS)

        print(f"[접속 중] {args.url}")
        page.goto(args.url, wait_until="domcontentloaded", timeout=30000)

        print("\n" + "=" * 72)
        print("[안내] 열린 브라우저에서 서버(KR/JP)와 원하는 시즌을 천천히 클릭하세요.")
        print("       터미널에 '[★ 점수/랭킹 유력]'이 찍히면 복호화 캡처 성공입니다.")
        print("       확인이 끝나면 이 터미널에서 Enter 키를 눌러 리포트를 저장하세요.")
        print("=" * 72)
        try:
            input()
        except EOFError:
            pass

        # 만약 JSON.parse로 못 잡은 경우 대비해 현재 화면 ECharts/테이블 상태도 보조 점검
        fallback_info = page.evaluate(
            """() => {
                const tables = document.querySelectorAll('table').length;
                const canvases = document.querySelectorAll('canvas').length;
                return { tables, canvases, url: location.href };
            }"""
        )
        browser.close()

    ordered = sorted(captured, key=lambda x: (-x["rel"], -x["size"]))
    lines = [
        "======================================================================",
        f"arona.icu 복호화 캡처 리포트 ({datetime.now(KST).isoformat(timespec='seconds')})",
        f"포착 개수: 총 {len(ordered)}건 | 화면 요소: {fallback_info}",
        "======================================================================",
        "",
    ]
    for item in ordered:
        trimmed = trim_for_preview(item["parsed"])
        pretty = json.dumps(trimmed, ensure_ascii=False, indent=2).splitlines()
        if len(pretty) > args.preview_lines:
            preview = "\n".join(pretty[: args.preview_lines]) + f"\n... (원본: {item['raw_file']})"
        else:
            preview = "\n".join(pretty)

        lines.extend(
            [
                f"### [#{item['idx']:02d}] 관련도 {item['rel']}점 | {item['size']:,}B | {item['shape']}",
                f"- Page URL : {item['page_url']}",
                f"- Raw File : {item['raw_file']}",
                "```json",
                preview,
                "```",
                "",
            ]
        )

    report_path = dump_dir / "summary_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[저장 완료] 총 {len(ordered)}건 -> {report_path}")


if __name__ == "__main__":
    main()