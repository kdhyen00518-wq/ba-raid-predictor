from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from playwright.sync_api import Response, sync_playwright

KST = timezone(timedelta(hours=9))

# 랭킹 API 관련도 판별용 키워드 & 노이즈 도메인 제외 목록
RAID_KEYWORDS = (
    "rank", "score", "raid", "season", "boss", "cut", "cutoff", "tier",
    "torment", "insane", "lunatic", "extreme", "grand", "assault",
    "total", "clear", "platinum", "plat", "border", "jp", "kr",
)
NOISE_HOST_KEYWORDS = (
    "google-analytics.com", "googletagmanager.com", "doubleclick.net",
    "googlesyndication.com", "sentry.io", "clarity.ms", "hotjar.com",
    "cloudflareinsights.com", "ads.", "adservice.",
)
SCORE_NUM_RE = re.compile(r"\b(?:[1-9]\d{7}|1[0-5]\d{7})\b")  # 10,000,000 ~ 159,999,999


# =============================================================================
# 1. JSON 구조 축약 · 관련도 점수 계산 유틸리티
# =============================================================================
def sanitize_filename(text: str, max_len: int = 60) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "_", text).strip("_")
    return (cleaned[:max_len] or "item").strip("_")


def trim_for_preview(obj: Any, max_list_items: int = 3, max_dict_keys: int = 20, depth: int = 0) -> Any:
    """거대한 배열/객체의 구조를 한눈에 볼 수 있게 앞부분만 남기고 축약."""
    if depth >= 5:
        return "... (깊이 생략)"

    if isinstance(obj, list):
        n = len(obj)
        head = [trim_for_preview(x, max_list_items, max_dict_keys, depth + 1) for x in obj[:max_list_items]]
        if n > max_list_items:
            head.append(f"... (총 {n:,}개 항목 중 앞 {max_list_items}개 표시)")
        return head

    if isinstance(obj, dict):
        keys = list(obj.keys())
        out: Dict[str, Any] = {}
        for k in keys[:max_dict_keys]:
            out[str(k)] = trim_for_preview(obj[k], max_list_items, max_dict_keys, depth + 1)
        if len(keys) > max_dict_keys:
            out["__more_keys__"] = f"... (외 {len(keys) - max_dict_keys:,}개 키 생략)"
        return out

    if isinstance(obj, str) and len(obj) > 160:
        return obj[:160] + f"... (길이 {len(obj):,})"
    return obj


def describe_root_shape(obj: Any) -> str:
    if isinstance(obj, list):
        first_info = f", 첫 항목={type(obj[0]).__name__}" if obj else ""
        if obj and isinstance(obj[0], dict):
            sample_keys = ", ".join(list(obj[0].keys())[:8])
            first_info = f", 첫 항목 키=[{sample_keys}]"
        return f"Array(len={len(obj):,}{first_info})"
    if isinstance(obj, dict):
        sample_keys = ", ".join(list(obj.keys())[:10])
        return f"Object(keys={len(obj):,}: [{sample_keys}])"
    return type(obj).__name__


def score_raid_relevance(url: str, raw_text: str) -> Tuple[int, List[str]]:
    """총력전·대결전 랭킹 데이터일 가능성을 점수와 근거 태그로 산출."""
    score = 0
    reasons: List[str] = []
    lower_url = url.lower()
    sample_text = raw_text[:20000].lower()

    url_hits = [kw for kw in RAID_KEYWORDS if kw in lower_url]
    if url_hits:
        score += min(40, len(url_hits) * 12)
        reasons.append(f"URL키워드({','.join(url_hits[:4])})")

    body_hits = [kw for kw in RAID_KEYWORDS if f'"{kw}' in sample_text or f"{kw}_" in sample_text]
    if body_hits:
        score += min(35, len(body_hits) * 7)
        reasons.append(f"JSON키({','.join(body_hits[:5])})")

    # 실제 8~9자리 총력전/대결전 점수 대역 숫자 다수 포함 여부
    score_nums = SCORE_NUM_RE.findall(raw_text[:40000])
    if len(score_nums) >= 5:
        score += 35
        reasons.append(f"점수패턴({len(score_nums)}건+)")
    elif len(score_nums) >= 1:
        score += 15
        reasons.append(f"점수패턴({len(score_nums)}건)")

    # 언어팩/번역 JSON 감점
    if any(tok in lower_url for tok in ("i18n", "locale", "locales", "lang", "translation", "manifest")):
        score -= 30
        reasons.append("번역/매니페스트추정")

    return score, reasons


def decode_json_bytes(raw_bytes: bytes) -> Optional[Tuple[Any, str]]:
    """일반 UTF-8 JSON 또는 .json.gz 원시 gzip 바이트를 파싱."""
    data = raw_bytes
    # 서버가 Content-Encoding 없이 .json.gz를 그대로 보낸 경우 자동 해제
    if len(data) >= 2 and data[0] == 0x1F and data[1] == 0x8B:
        try:
            data = gzip.decompress(data)
        except Exception:
            return None

    try:
        text = data.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return None

    if not text or text[0] not in "{[":
        return None

    try:
        parsed = json.loads(text)
        return parsed, text
    except json.JSONDecodeError:
        return None


def extract_special_headers(req_headers: Dict[str, str]) -> Dict[str, str]:
    """재현에 필요할 수 있는 인증/커스텀 헤더만 선별."""
    keep_keys = ("authorization", "x-api-key", "apikey", "x-requested-with", "referer", "origin")
    out: Dict[str, str] = {}
    for k, v in req_headers.items():
        lk = k.lower()
        if lk in keep_keys or lk.startswith("x-"):
            # 민감 토큰은 앞뒤 일부만 마스킹해서 표시
            if lk in ("authorization", "x-api-key", "apikey") and len(v) > 16:
                out[k] = f"{v[:8]}...{v[-4:]} (len={len(v)})"
            else:
                out[k] = v
    return out


# =============================================================================
# 2. Playwright 네트워크 + HTML 내장 JSON 자동 수집기
# =============================================================================
def capture_site_apis(
    url: str,
    out_root: Path,
    headed: bool = False,
    interactive: bool = False,
    wait_sec: float = 4.0,
    timeout_ms: int = 30000,
    include_noise: bool = False,
    preview_lines: int = 30,
) -> Path:
    captured: Dict[str, Dict[str, Any]] = {}

    def on_response(resp: Response) -> None:
        try:
            req = resp.request
            r_url = resp.url
            if req.method == "OPTIONS":
                return
            if 300 <= resp.status < 400:
                return

            host = urlparse(r_url).netloc.lower()
            if not include_noise and any(nh in host for nh in NOISE_HOST_KEYWORDS):
                return

            res_type = req.resource_type
            ctype = (resp.headers.get("content-type") or "").lower()
            path_lower = urlparse(r_url).path.lower()

            is_candidate = (
                res_type in ("xhr", "fetch")
                or "json" in ctype
                or path_lower.endswith(".json")
                or path_lower.endswith(".json.gz")
            )
            if not is_candidate:
                return

            raw_bytes = resp.body()
            if not raw_bytes:
                return

            decoded = decode_json_bytes(raw_bytes)
            if decoded is None:
                return

            parsed_obj, raw_text = decoded
            rel_score, reasons = score_raid_relevance(r_url, raw_text)
            dedup_key = f"{req.method} {r_url}"

            # 동일 URL이 여러 번 불리면 더 큰 응답 유지
            if dedup_key in captured and captured[dedup_key]["size_bytes"] >= len(raw_bytes):
                return

            captured[dedup_key] = {
                "source_kind": f"network:{res_type}",
                "method": req.method,
                "url": r_url,
                "status": resp.status,
                "content_type": ctype,
                "size_bytes": len(raw_bytes),
                "root_shape": describe_root_shape(parsed_obj),
                "relevance_score": rel_score,
                "relevance_reasons": reasons,
                "request_headers": extract_special_headers(req.headers),
                "post_data": req.post_data[:400] if req.post_data else None,
                "parsed": parsed_obj,
                "raw_text": raw_text,
            }
            tag = "[★ 유력]" if rel_score >= 30 else "[포착]"
            print(f"  {tag} ({resp.status}, {len(raw_bytes):,}B, 점수={rel_score}) {req.method} {r_url}")
        except Exception:
            # 페이지 이동·취소된 요청 등은 조용히 건너뜀
            pass

    use_headed = headed or interactive
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not use_headed)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            locale="ko-KR",
        )
        page = context.new_page()
        page.on("response", on_response)

        print(f"[접속 중] {url}")
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 12000))
            except Exception:
                pass
        except Exception as exc:
            print(f"[경고] 초기 로딩 대기 중 타임아웃/오류 발생(수집된 응답은 유지): {exc}")

        if interactive:
            print("\n" + "=" * 70)
            print("[수동 조작 모드] 열린 브라우저에서 시즌 변경 / JP-KR 탭 클릭 / 그래프 확인 등을 진행하세요.")
            print("원하는 화면을 모두 띄운 뒤 이 터미널에서 Enter 키를 누르면 결과를 저장합니다.")
            print("=" * 70)
            try:
                input()
            except EOFError:
                pass
        else:
            page.wait_for_timeout(int(wait_sec * 1000))

        # HTML 내부에 심어진 Next.js / Nuxt / application/json 스크립트도 함께 검사
        try:
            embedded_scripts: List[Dict[str, str]] = page.evaluate(
                """() => {
                    const out = [];
                    const els = document.querySelectorAll(
                        'script#__NEXT_DATA__, script#__NUXT_DATA__, script[type="application/json"]'
                    );
                    els.forEach((el, idx) => {
                        const txt = (el.textContent || '').trim();
                        if (txt.length > 20) {
                            out.push({ id: el.id || `embedded_json_${idx}`, text: txt });
                        }
                    });
                    return out;
                }"""
            )
            for item in embedded_scripts:
                decoded = decode_json_bytes(item["text"].encode("utf-8"))
                if decoded is None:
                    continue
                parsed_obj, raw_text = decoded
                rel_score, reasons = score_raid_relevance(f"{url}#{item['id']}", raw_text)
                key = f"EMBEDDED {item['id']}"
                captured[key] = {
                    "source_kind": f"html:{item['id']}",
                    "method": "EMBEDDED",
                    "url": f"{page.url}#{item['id']}",
                    "status": 200,
                    "content_type": "application/json (embedded)",
                    "size_bytes": len(raw_text.encode("utf-8")),
                    "root_shape": describe_root_shape(parsed_obj),
                    "relevance_score": rel_score,
                    "relevance_reasons": reasons,
                    "request_headers": {},
                    "post_data": None,
                    "parsed": parsed_obj,
                    "raw_text": raw_text,
                }
                print(f"  [HTML 내장 JSON] #{item['id']} ({len(raw_text):,}B, 점수={rel_score})")
        except Exception:
            pass

        browser.close()

    # =========================================================================
    # 3. 결과 파일 저장 (관련도 내림차순 정렬)
    # =========================================================================
    domain = sanitize_filename(urlparse(url).netloc or "site")
    ts = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    dump_dir = out_root / f"{domain}_{ts}"
    raw_dir = dump_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ordered = sorted(
        captured.values(),
        key=lambda x: (-x["relevance_score"], -x["size_bytes"]),
    )

    summary_json_items: List[Dict[str, Any]] = []
    report_lines: List[str] = [
        "======================================================================",
        f"API 자동 탐지 리포트 ({datetime.now(KST).isoformat(timespec='seconds')})",
        f"대상 URL : {url}",
        f"포착 개수: 총 {len(ordered)}건 (관련도 높은 순 정렬)",
        "======================================================================",
        "",
    ]

    for idx, entry in enumerate(ordered, start=1):
        path_tail = sanitize_filename(Path(urlparse(entry["url"]).path).name or entry["source_kind"], 40)
        raw_filename = f"{idx:02d}_{path_tail}.json"
        raw_path = raw_dir / raw_filename

        # 원본 JSON 저장 (가독성 있게 저장하되 2MB 초과는 원문 유지)
        if entry["size_bytes"] <= 2_000_000:
            raw_path.write_text(
                json.dumps(entry["parsed"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            raw_path.write_text(entry["raw_text"], encoding="utf-8")

        trimmed = trim_for_preview(entry["parsed"])
        pretty_lines = json.dumps(trimmed, ensure_ascii=False, indent=2).splitlines()
        if len(pretty_lines) > preview_lines:
            preview_block = "\n".join(pretty_lines[:preview_lines]) + f"\n... (이하 생략, 원본: raw/{raw_filename})"
        else:
            preview_block = "\n".join(pretty_lines)

        badge = "★ 유력 후보" if entry["relevance_score"] >= 30 else "일반 JSON"
        reason_str = ", ".join(entry["relevance_reasons"]) if entry["relevance_reasons"] else "없음"

        report_lines.extend(
            [
                f"### [{idx:02d}] {badge} (관련도 {entry['relevance_score']}점 | {reason_str})",
                f"- Method / Status : {entry['method']} / {entry['status']} ({entry['source_kind']})",
                f"- Request URL     : {entry['url']}",
                f"- Size / Shape    : {entry['size_bytes']:,} bytes | {entry['root_shape']}",
                f"- Raw File        : raw/{raw_filename}",
            ]
        )
        if entry["request_headers"]:
            report_lines.append(f"- Special Headers : {json.dumps(entry['request_headers'], ensure_ascii=False)}")
        if entry["post_data"]:
            report_lines.append(f"- POST Body       : {entry['post_data']}")

        report_lines.extend(
            [
                "- Preview:",
                "```json",
                preview_block,
                "```",
                "",
            ]
        )

        summary_json_items.append(
            {
                "index": idx,
                "badge": badge,
                "relevance_score": entry["relevance_score"],
                "relevance_reasons": entry["relevance_reasons"],
                "source_kind": entry["source_kind"],
                "method": entry["method"],
                "status": entry["status"],
                "url": entry["url"],
                "content_type": entry["content_type"],
                "size_bytes": entry["size_bytes"],
                "root_shape": entry["root_shape"],
                "request_headers": entry["request_headers"],
                "post_data": entry["post_data"],
                "raw_file": f"raw/{raw_filename}",
                "preview": trimmed,
            }
        )

    report_path = dump_dir / "summary_report.txt"
    summary_path = dump_dir / "summary.json"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    summary_path.write_text(
        json.dumps(
            {"target_url": url, "count": len(summary_json_items), "items": summary_json_items},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[저장 완료] 총 {len(ordered)}건 포착")
    print(f"  - 요약 리포트 : {report_path}")
    print(f"  - JSON 인덱스 : {summary_path}")
    print(f"  - 원본 JSON   : {raw_dir}")
    return dump_dir


# =============================================================================
# 3. CLI 진입점
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Playwright 기반 총력전·대결전 통계 사이트 JSON/XHR API 자동 탐지기"
    )
    parser.add_argument("--url", type=str, required=True, help="탐지할 통계 사이트 URL")
    parser.add_argument("--out-dir", type=Path, default=Path("api_dumps"), help="결과 저장 폴더 (기본: ./api_dumps)")
    parser.add_argument("--headed", action="store_true", help="브라우저 창을 눈으로 보면서 실행")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="브라우저를 띄워 시즌·서버 탭을 직접 눌러본 뒤 Enter로 저장",
    )
    parser.add_argument("--wait", type=float, default=4.0, help="자동 모드에서 추가 대기 시간(초, 기본 4초)")
    parser.add_argument("--preview-lines", type=int, default=30, help="리포트에 출력할 JSON 앞부분 줄 수 (기본 30)")
    parser.add_argument("--include-noise", action="store_true", help="구글 애널리틱스 등 광고/분석 도메인도 포함")
    args = parser.parse_args()

    if not args.url.startswith(("http://", "https://")):
        parser.error("--url은 http:// 또는 https://로 시작해야 합니다.")

    capture_site_apis(
        url=args.url,
        out_root=args.out_dir,
        headed=args.headed,
        interactive=args.interactive,
        wait_sec=args.wait,
        preview_lines=args.preview_lines,
        include_noise=args.include_noise,
    )


if __name__ == "__main__":
    main()