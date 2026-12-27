from __future__ import annotations

import argparse
import json
import re
import threading
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from playwright.sync_api import sync_playwright

KST = timezone(timedelta(hours=9))

TROPHY_CUT_RANKS = {
    2000, 10000, 12000, 20000, 40000, 50000,
    55000, 100000, 120000, 200000, 240000,
}

# 암호화 직전 요청(JSON.stringify) + API URL + 복호화 직후 응답(JSON.parse) 동시 후킹
INIT_HOOK_JS = r"""
(() => {
  const origParse = JSON.parse;
  const origStringify = JSON.stringify;
  const recentReqs = [];
  const recentUrls = [];
  const seenRes = new Set();
  let inHook = false;

  function pushLimited(arr, item, maxLen = 20) {
    arr.push(item);
    if (arr.length > maxLen) arr.shift();
  }

  function readLastServer() {
    try {
      for (let i = 0; i < localStorage.length; i++) {
        const k = localStorage.key(i);
        const v = localStorage.getItem(k);
        if (v && v.includes("last_server")) {
          const obj = origParse(v);
          if (obj && obj.last_server !== undefined) return obj.last_server;
        }
      }
    } catch (_) {}
    return null;
  }

  // 1) 암호화 전 평문 요청 파라미터(season, server 등) 기록
  JSON.stringify = function (value, replacer, space) {
    const out = origStringify.call(this, value, replacer, space);
    if (!inHook && typeof out === "string" && out.length >= 4 && out.length <= 600) {
      if (value && typeof value === "object" && !Array.isArray(value)) {
        if (/(season|server|raid|boss|dataType|type|rank)/i.test(out) && !out.includes('"crypt"')) {
          inHook = true;
          try {
            pushLimited(recentReqs, { ts: Date.now(), payload: origParse(out) });
          } catch (_) {}
          inHook = false;
        }
      }
    }
    return out;
  };

  // 2) API 엔드포인트 경로 기록
  const origFetch = window.fetch;
  if (origFetch) {
    window.fetch = function (input, init) {
      try {
        const url = typeof input === "string" ? input : (input && input.url) || "";
        if (url.includes("api.arona.icu")) {
          pushLimited(recentUrls, { ts: Date.now(), url });
        }
      } catch (_) {}
      return origFetch.apply(this, arguments);
    };
  }

  const origXhrOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, url) {
    try {
      if (typeof url === "string" && url.includes("api.arona.icu")) {
        pushLimited(recentUrls, { ts: Date.now(), url });
      }
    } catch (_) {}
    return origXhrOpen.apply(this, arguments);
  };

  // 3) 복호화된 응답 JSON 가로채기
  JSON.parse = function (text, reviver) {
    const result = origParse.call(this, text, reviver);
    if (inHook) return result;
    try {
      if (typeof text === "string" && text.length >= 30 && text.length <= 12_000_000) {
        if (result && typeof result === "object" && result.crypt === true && typeof result.data === "string") {
          return result;
        }
        if (
          text.includes('"FavorItemTags"') ||
          text.includes('"CraftQuality"') ||
          text.includes('"BulletType"') ||
          text.includes('"LevelUpFeedExp"')
        ) {
          return result;
        }
        // 10명 단위 개별 유저 목록(records 페이지) 제외
        if (result && typeof result === "object" && Array.isArray(result.records) && "totalPages" in result) {
          return result;
        }

        const head = text.slice(0, 4000);
        const relevant =
          /(scoreDistributeViews|maximumDifficulty|secondHighestDifficulty|bestRankingPoint|maxRank|startTime|"boss"|recordTime)/i.test(head) ||
          (result && typeof result === "object" && Array.isArray(result.time) && result.data && typeof result.data === "object");

        if (relevant) {
          const sig = `${text.length}:${text.slice(0, 120)}:${text.slice(-80)}`;
          if (!seenRes.has(sig)) {
            seenRes.add(sig);
            if (typeof window.__py_on_arona_data === "function") {
              inHook = true;
              const meta = origStringify({
                pageUrl: location.href,
                lastServer: readLastServer(),
                recentReqs: recentReqs.slice(-8),
                recentUrls: recentUrls.slice(-8),
              });
              inHook = false;
              window.__py_on_arona_data(text, meta);
            }
          }
        }
      }
    } catch (_) {}
    return result;
  };
})();
"""


def detect_mode(page_url: str, recent_urls: List[Dict[str, Any]]) -> str:
    url_blob = page_url + " " + " ".join(str(x.get("url", "")) for x in recent_urls[-3:])
    if "eliminate" in url_blob.lower():
        return "GA"
    return "TA"


def classify_payload(data: Any) -> Optional[str]:
    if isinstance(data, dict):
        if "scoreDistributeViews" in data and "recordTime" in data:
            return "score_distribute"
        if any(k in data for k in ("maximumDifficulty", "secondHighestDifficulty", "lowestDifficulty")):
            return "difficulty_history"
        if isinstance(data.get("time"), list) and isinstance(data.get("data"), dict):
            return "rank_cutoffs"
        if isinstance(data.get("data"), list) and data["data"] and isinstance(data["data"][0], dict):
            first = data["data"][0]
            if "season" in first and "boss" in first and "startTime" in first:
                return "season_list"
        return None

    if isinstance(data, list) and data and isinstance(data[0], dict):
        first = data[0]
        if "players" in first and "maxRank" in first and "season" in first:
            return "season_players"
        if "rank" in first and "bestRankingPoint" in first and "hard" in first:
            ranks = {int(x.get("rank", -1)) for x in data}
            if len(data) <= 4 and ranks and ranks.issubset(TROPHY_CUT_RANKS):
                return "trophy_cuts"
            return "difficulty_bounds"
    return None


def extract_server_and_season(
    kind: str,
    data: Any,
    meta: Dict[str, Any],
    season_calendars: Dict[str, List[Dict[str, Any]]],
) -> Tuple[str, Optional[int]]:
    server_val: Optional[Any] = None
    season_val: Optional[int] = None

    for item in reversed(meta.get("recentReqs", [])):
        payload = item.get("payload")
        if not isinstance(payload, dict):
            continue
        for k, v in payload.items():
            kl = k.lower()
            if server_val is None and kl in ("server", "serverid", "server_id", "servertype", "area"):
                if v is not None and str(v) != "":
                    server_val = v
            if season_val is None and kl in ("season", "seasonid", "season_id", "raidseason"):
                try:
                    season_val = int(v)
                except (TypeError, ValueError):
                    pass
        if server_val is not None and season_val is not None:
            break

    if server_val is None and meta.get("lastServer") is not None:
        server_val = meta["lastServer"]

    server_tag = f"srv_{server_val}" if server_val is not None else "srv_unknown"
    if kind == "season_list" and isinstance(data, dict) and data.get("data"):
        st = str(data["data"][0].get("startTime", ""))
        try:
            wd = datetime.strptime(st[:10], "%Y-%m-%d").weekday()  # 1=화(KR/GLB), 2=수(JP), 3=목(CN)
            hint = {1: "KR_or_GLB", 2: "JP", 3: "CN"}.get(wd, "")
            if hint:
                server_tag = f"{server_tag}_{hint}" if server_val is not None else hint
        except ValueError:
            pass

    if season_val is None and kind in ("score_distribute", "rank_cutoffs"):
        ts_ms = None
        if kind == "score_distribute" and data.get("recordTime"):
            ts_ms = max(data["recordTime"])
        elif kind == "rank_cutoffs" and data.get("time"):
            ts_ms = max(data["time"])

        if ts_ms is not None:
            dt_obj = datetime.fromtimestamp(ts_ms / 1000.0, KST).replace(tzinfo=None)
            for cal_key, rows in season_calendars.items():
                if server_val is not None and f"srv_{server_val}" not in cal_key:
                    continue
                for row in rows:
                    try:
                        s_dt = datetime.strptime(row["startTime"][:16], "%Y-%m-%d %H:%M")
                        e_dt = datetime.strptime(row["endTime"][:16], "%Y-%m-%d %H:%M") + timedelta(hours=12)
                        if s_dt <= dt_obj <= e_dt:
                            season_val = int(row["season"])
                            break
                    except Exception:
                        continue
                if season_val is not None:
                    break

    return server_tag, season_val


def summarize_payload(kind: str, data: Any) -> str:
    if kind == "season_list":
        rows = data["data"]
        return f"{len(rows)}시즌 ({rows[0]['season']} {rows[0]['boss']} ~ {rows[-1]['season']})"
    if kind == "season_players":
        p0 = int(data[0].get("players") or 0)
        return f"{len(data)}시즌 인원 (최신 S{data[0]['season']}: {p0:,}명)"
    if kind == "score_distribute":
        views = data.get("scoreDistributeViews") or []
        n_t = len(data.get("recordTime") or [])
        tot = sum(int(x.get("number", 0)) for x in views[0]) if views else 0
        hards = sorted(set(str(x.get("hard")) for x in views[0])) if views else []
        return f"시점 {n_t}개 | 난이도 {hards} | 누적 {tot:,}명"
    if kind == "difficulty_bounds":
        return ", ".join(f"{x.get('hard', '')}:{int(x['rank']):,}위" for x in data[:4])
    if kind == "trophy_cuts":
        return ", ".join(f"{int(x['rank']):,}위:{int(x['bestRankingPoint']):,}" for x in data)
    if kind == "rank_cutoffs":
        keys = sorted(data["data"].keys(), key=lambda x: int(x) if x.isdigit() else 9999999)
        if not keys:
            return f"시점 {len(data['time'])}개 | 등수 0개"
        return f"시점 {len(data['time'])}개 | 등수 {len(keys)}개 ({keys[0]}~{keys[-1]})"
    if kind == "difficulty_history":
        return f"키={list(data.keys())}"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="arona.icu 서버·시즌 자동 태깅 수집기 (실시간 저장)")
    parser.add_argument("--url", type=str, default="https://arona.icu/raidRank", help="시작 URL")
    parser.add_argument("--out-dir", type=Path, default=Path("arona_data"), help="저장 루트 폴더")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "capture_log.jsonl"
    season_calendars: Dict[str, List[Dict[str, Any]]] = {}
    saved_count = 0

    def on_data(raw_text: str, meta_text: str) -> None:
        nonlocal saved_count
        try:
            data = json.loads(raw_text)
            meta = json.loads(meta_text)
            kind = classify_payload(data)
            if kind is None:
                return

            mode = detect_mode(meta.get("pageUrl", ""), meta.get("recentUrls", []))
            server_tag, season_num = extract_server_and_season(kind, data, meta, season_calendars)

            if kind == "season_list":
                season_calendars[f"{mode}/{server_tag}"] = data["data"]

            m_srv = re.match(r"^(srv_\d+)", server_tag)
            folder_srv = m_srv.group(1) if m_srv else server_tag

            if kind in ("season_list", "season_players"):
                out_dir = args.out_dir / mode / folder_srv
                out_file = out_dir / f"{kind}.json"
            else:
                s_folder = f"S{season_num:03d}" if season_num is not None else f"S_unknown_{saved_count + 1:03d}"
                out_dir = args.out_dir / mode / folder_srv / s_folder
                out_file = out_dir / f"{kind}.json"

            out_dir.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            saved_count += 1

            log_row = {
                "saved_at": datetime.now(KST).isoformat(timespec="seconds"),
                "mode": mode,
                "server_tag": server_tag,
                "season": season_num,
                "kind": kind,
                "file": str(out_file),
                "last_req": meta.get("recentReqs", [])[-2:],
                "last_url": meta.get("recentUrls", [])[-2:],
            }
            with manifest_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_row, ensure_ascii=False) + "\n")

            s_label = f"S{season_num:03d}" if season_num is not None else "S???"
            print(
                f"  [저장 #{saved_count:03d}] {mode} | {server_tag:<14} | {s_label} | {kind:<18} | {summarize_payload(kind, data)}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [경고] 응답 저장 중 예외 발생: {exc}", flush=True)
            traceback.print_exc()

    stop_event = threading.Event()

    def wait_for_enter() -> None:
        try:
            input()
        except EOFError:
            pass
        stop_event.set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="ko-KR")
        context.expose_function("__py_on_arona_data", on_data)
        context.add_init_script(INIT_HOOK_JS)

        page = context.new_page()
        print(f"[접속] {args.url}", flush=True)
        page.goto(args.url, wait_until="domcontentloaded", timeout=30000)

        print("\n" + "=" * 78, flush=True)
        print("[실시간 수집 중]", flush=True)
        print("  - 서버(KR/JP)나 시즌을 클릭할 때마다 아래에 [저장 #...]이 바로 찍힙니다.", flush=True)
        print("  - 수집이 끝나면 이 터미널에서 Enter를 누르거나 브라우저 창을 닫으세요.", flush=True)
        print("=" * 78, flush=True)

        threading.Thread(target=wait_for_enter, daemon=True).start()

        # 메인 스레드가 이벤트 루프를 계속 펌핑해야 콜백이 실시간 처리됨
        while not stop_event.is_set() and len(context.pages) > 0:
            active_page = context.pages[0]
            if active_page.is_closed():
                break
            try:
                active_page.wait_for_timeout(150)
            except Exception:
                break

        # 종료 직전 남은 콜백 0.8초간 최종 플러시
        if len(context.pages) > 0 and not context.pages[0].is_closed():
            try:
                context.pages[0].wait_for_timeout(800)
            except Exception:
                pass

        browser.close()

    print(f"\n[수집 완료] 총 {saved_count}개 파일 저장 -> {args.out_dir.resolve()}")
    print(f"            수집 로그: {manifest_path.resolve()}")


if __name__ == "__main__":
    main()