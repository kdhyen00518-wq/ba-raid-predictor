from __future__ import annotations

import argparse
import functools
import http.server
import json
import re
import socketserver
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ARONA_TA_DIR = ROOT / "arona_data" / "TA"
KST = timezone(timedelta(hours=9))
UTC8 = timezone(timedelta(hours=8))

TROPHY_CUT_RANKS = {
    2000, 10000, 12000, 20000, 40000, 50000,
    55000, 100000, 120000, 200000, 240000,
}

SERVER_LABELS = {
    7: ("한국 서버", ["한국", "KR"]),
    3: ("일본 서버", ["일본", "JP"]),
}

BAN_PATTERNS = ("IP已被封禁", "已被封禁", "949830458", "차단되었습니다")

INIT_HOOK_JS = r"""
(() => {
  try {
    Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
  } catch (e) {}

  const origParse = JSON.parse;
  const origStringify = JSON.stringify;
  const recentReqs = [];
  let inHook = false;

  function pushLimited(arr, item, maxLen = 16) {
    arr.push(item);
    if (arr.length > maxLen) arr.shift();
  }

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

  JSON.parse = function (text, reviver) {
    const result = origParse.call(this, text, reviver);
    if (inHook) return result;
    try {
      if (typeof text === "string" && text.length >= 30 && text.length <= 50_000_000) {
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
        if (result && typeof result === "object" && Array.isArray(result.records) && "totalPages" in result) {
          return result;
        }
        const head = text.slice(0, 4000);
        const relevant =
          /(scoreDistributeViews|maximumDifficulty|secondHighestDifficulty|bestRankingPoint|maxRank|startTime|"boss"|recordTime)/i.test(head) ||
          (result && typeof result === "object" && Array.isArray(result.time) && result.data && typeof result.data === "object");
        if (relevant && typeof window.__py_on_basic_data === "function") {
          inHook = true;
          const meta = origStringify({ recentReqs: recentReqs.slice(-6) });
          inHook = false;
          window.__py_on_basic_data(text, meta);
        }
      }
    } catch (_) {}
    return result;
  };
})();
"""


def parse_dt_kst(text: str) -> Optional[datetime]:
    s = str(text or "").strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?", s)
    if not m:
        return None
    ymd, hh, mm, ss = m.group(1), m.group(2) or "00", m.group(3) or "00", m.group(4) or "00"
    try:
        dt_utc8 = datetime.strptime(f"{ymd} {hh}:{mm}:{ss}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC8)
        return dt_utc8.astimezone(KST)
    except ValueError:
        return None


def map_terrain(raw_map: Any) -> str:
    if isinstance(raw_map, dict):
        return str(raw_map.get("key") or raw_map.get("value") or "")
    return str(raw_map or "")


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


def load_season_meta(srv: int) -> Dict[int, Dict[str, Any]]:
    p = ARONA_TA_DIR / f"srv_{srv}" / "season_list.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    rows = raw.get("data") if isinstance(raw, dict) else raw
    return {int(x["season"]): x for x in (rows or []) if isinstance(x, dict) and x.get("season") is not None}


def resolve_pair(kr_season: Optional[int], jp_season: Optional[int]) -> Tuple[int, int, Dict[str, Any], Dict[str, Any], str]:
    kr_meta = load_season_meta(7)
    jp_meta = load_season_meta(3)
    if not kr_meta or not jp_meta:
        raise RuntimeError("season_list.json이 비어 있습니다. --skip-fetch 없이 먼저 수집하세요.")

    now_kst = datetime.now(KST)
    if kr_season is None:
        non_finished = []
        for sid, km in kr_meta.items():
            edt = parse_dt_kst(km.get("endTime", ""))
            if edt and now_kst <= edt:
                non_finished.append(sid)
        kr_season = min(non_finished) if non_finished else max(kr_meta.keys())

    if kr_season not in kr_meta:
        raise ValueError(f"KR season_list.json에 S{kr_season:03d}이 없습니다.")
    km = kr_meta[kr_season]

    if jp_season is None:
        k_dt = parse_dt_kst(km.get("startTime", ""))
        k_boss = km.get("bossId")
        k_map = map_terrain(km.get("map"))
        best_gap = 999999
        matched = None
        for js, jm in jp_meta.items():
            if jm.get("bossId") != k_boss or map_terrain(jm.get("map")) != k_map:
                continue
            j_dt = parse_dt_kst(jm.get("startTime", ""))
            if k_dt and j_dt:
                gap = (k_dt - j_dt).days
                if 45 <= gap <= 250 and abs(gap - 120) < best_gap:
                    best_gap = abs(gap - 120)
                    matched = js
        if matched is None:
            cand = kr_season + 3
            if cand in jp_meta:
                matched = cand
        if matched is None:
            raise ValueError(f"KR S{kr_season:03d} ({km.get('boss')})에 대응하는 JP 시즌을 찾지 못했습니다.")
        jp_season = matched

    if jp_season not in jp_meta:
        raise ValueError(f"JP season_list.json에 S{jp_season:03d}이 없습니다.")
    jm = jp_meta[jp_season]

    sdt = parse_dt_kst(km.get("startTime", ""))
    edt = parse_dt_kst(km.get("endTime", ""))
    if edt and now_kst > edt:
        status = "finished"
    elif sdt and now_kst < sdt:
        status = "upcoming"
    else:
        status = "live"

    return kr_season, jp_season, km, jm, status


def has_basic_4(srv: int, sid: int) -> bool:
    sdir = ARONA_TA_DIR / f"srv_{srv}" / f"S{sid:03d}"
    return (sdir / "score_distribute.json").is_file() and (
        (sdir / "trophy_cuts.json").is_file() or (sdir / "rank_cutoffs.json").is_file()
    )


def has_fine_curve(srv: int, sid: int) -> bool:
    for folder in (f"S{sid:03d}", f"S0{sid}"):
        p = ARONA_TA_DIR / f"srv_{srv}" / folder / "fine_curve.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if int(d.get("point_count") or 0) >= 100:
                    return True
            except Exception:
                pass
    return False


def check_ip_ban(page) -> Optional[str]:
    try:
        txt = page.evaluate("() => (document.body ? document.body.innerText.slice(0, 300) : '')")
        for pat in BAN_PATTERNS:
            if pat in txt:
                return txt.strip().replace("\n", " ")[:140]
    except Exception:
        pass
    return None


def close_modals(page):
    for _ in range(2):
        try:
            if page.locator(".el-overlay-dialog:visible").count() == 0:
                break
            page.keyboard.press("Escape")
            page.wait_for_timeout(200)
        except Exception:
            break


def select_server_ui(page, server_id: int) -> bool:
    close_modals(page)
    _, keywords = SERVER_LABELS[server_id]
    sel = page.locator(".el-select.raid-select").first
    cur_txt = sel.inner_text(timeout=8000).strip()
    if any(k in cur_txt for k in keywords):
        return True
    sel.click(timeout=6000)
    page.wait_for_timeout(500)
    opts = page.locator(".el-select-dropdown:visible .el-select-dropdown__item")
    for i in range(opts.count()):
        t = opts.nth(i).inner_text().strip()
        if any(k in t for k in keywords):
            opts.nth(i).scroll_into_view_if_needed()
            opts.nth(i).click(timeout=6000)
            page.wait_for_timeout(2600)
            return True
    page.keyboard.press("Escape")
    return False


def select_season_ui(page, season_id: int) -> bool:
    close_modals(page)
    sel = page.locator(".el-select.raid-select--season").first
    cur_txt = sel.inner_text(timeout=8000).strip()
    pat = re.compile(rf"(?:시즌|Season|S)\s*0*{season_id}(?!\d)", re.I)
    if pat.search(cur_txt):
        return True
    sel.click(timeout=6000)
    page.wait_for_timeout(600)
    opts = page.locator(".el-select-dropdown:visible .el-select-dropdown__item")
    for i in range(opts.count()):
        t = opts.nth(i).inner_text().strip()
        if pat.search(t):
            opts.nth(i).scroll_into_view_if_needed()
            opts.nth(i).click(timeout=6000)
            return True
    page.keyboard.press("Escape")
    return False


def launch_browser(pw, headless: bool):
    args = ["--disable-blink-features=AutomationControlled"]
    try:
        return pw.chromium.launch(
            headless=headless,
            channel="chrome",
            args=args,
            ignore_default_args=["--enable-automation"],
        )
    except Exception:
        return pw.chromium.launch(
            headless=headless,
            args=args,
            ignore_default_args=["--enable-automation"],
        )


def fetch_basic_season_data(
    req_kr_season: Optional[int],
    req_jp_season: Optional[int],
    force_jp: bool = False,
    headless: bool = False,
) -> Tuple[int, int, Dict[str, Any], Dict[str, Any], str]:
    state: Dict[str, Any] = {"srv": None, "season": None, "armed": False}
    captured: Dict[Tuple[int, Optional[int]], Set[str]] = {}
    saved_lists: Set[int] = set()

    def on_data(raw_text: str, meta_text: str) -> None:
        try:
            data = json.loads(raw_text)
            kind = classify_payload(data)
            if kind is None:
                return
            meta = json.loads(meta_text)
            srv_val: Optional[int] = None
            sea_val: Optional[int] = None
            for item in reversed(meta.get("recentReqs") or []):
                pl = item.get("payload")
                if not isinstance(pl, dict):
                    continue
                for k, v in pl.items():
                    kl = k.lower()
                    if srv_val is None and kl in ("server", "serverid", "server_id"):
                        try:
                            srv_val = int(v)
                        except Exception:
                            pass
                    if sea_val is None and kl in ("season", "seasonid", "season_id"):
                        try:
                            sea_val = int(v)
                        except Exception:
                            pass
                if srv_val is not None and sea_val is not None:
                    break

            if srv_val is None:
                srv_val = state["srv"]
            if srv_val not in (3, 7):
                return
            if not state["armed"] and kind not in ("season_list", "season_players"):
                return
            if state["armed"] and state["srv"] is not None and srv_val != state["srv"]:
                return

            if kind in ("season_list", "season_players"):
                out_dir = ARONA_TA_DIR / f"srv_{srv_val}"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{kind}.json").write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                if kind == "season_list":
                    saved_lists.add(srv_val)
                print(f"  [수집] srv_{srv_val} {kind}.json 갱신 완료", flush=True)
                return

            if sea_val is None:
                sea_val = state["season"]
            if sea_val is None:
                return

            out_dir = ARONA_TA_DIR / f"srv_{srv_val}" / f"S{sea_val:03d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{kind}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            captured.setdefault((srv_val, sea_val), set()).add(kind)
            print(f"  [수집] srv_{srv_val} S{sea_val:03d} {kind}.json 저장", flush=True)
        except Exception as exc:
            print(f"  [경고] 저장 예외: {exc}", flush=True)

    def wait_kinds(page, srv: int, sid: int, min_kinds: int = 3, timeout_s: float = 12.0) -> Set[str]:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            got = captured.get((srv, sid), set())
            if "score_distribute" in got and len(got) >= min_kinds:
                page.wait_for_timeout(800)
                return captured.get((srv, sid), set())
            page.wait_for_timeout(200)
        return captured.get((srv, sid), set())

    with sync_playwright() as pw:
        browser = launch_browser(pw, headless=headless)
        ctx = browser.new_context(no_viewport=True)
        ctx.expose_function("__py_on_basic_data", on_data)
        ctx.add_init_script(INIT_HOOK_JS)
        page = ctx.new_page()

        print("[1/4] arona.icu/raidRank 접속 (비로그인 · 기본 4종 수집)...", flush=True)
        page.goto("https://arona.icu/raidRank", wait_until="domcontentloaded", timeout=35000)
        page.wait_for_timeout(2500)

        ban_msg = check_ip_ban(page)
        if ban_msg:
            browser.close()
            raise RuntimeError(f"IP 차단 화면 감지됨 (VPN 변경 후 재시도): {ban_msg}")

        state["srv"] = 7
        state["season"] = None
        select_server_ui(page, 7)
        for _ in range(15):
            if 7 in saved_lists:
                break
            page.wait_for_timeout(250)

        state["srv"] = 3
        state["season"] = None
        select_server_ui(page, 3)
        for _ in range(15):
            if 3 in saved_lists:
                break
            page.wait_for_timeout(250)

        kr_sid, jp_sid, km, jm, status = resolve_pair(req_kr_season, req_jp_season)
        print(
            f"\n[대상 확정] KR TA_{kr_sid:03d} ({km.get('boss')} / {map_terrain(km.get('map'))}, "
            f"상태={status}) <-> JP S{jp_sid:03d} ({jm.get('startTime', '')[:10]}~{jm.get('endTime', '')[:10]})",
            flush=True,
        )

        if force_jp or not has_basic_4(3, jp_sid):
            print(f"  -> JP S{jp_sid:03d} 기본 4종 수집 중...", flush=True)
            state["armed"] = True
            state["srv"] = 3
            state["season"] = jp_sid
            ok = select_season_ui(page, jp_sid)
            if not ok:
                print(f"  [경고] JP S{jp_sid:03d} 드롭다운 선택 실패", flush=True)
            else:
                got = wait_kinds(page, 3, jp_sid, min_kinds=3, timeout_s=14.0)
                if "score_distribute" not in got:
                    try:
                        page.evaluate("() => window.scrollTo(0, 900)")
                    except Exception:
                        pass
                    got = wait_kinds(page, 3, jp_sid, min_kinds=3, timeout_s=12.0)
                print(f"  -> JP S{jp_sid:03d} 확보 항목: {sorted(got)}", flush=True)
        else:
            print(f"  -> JP S{jp_sid:03d} 기본 4종 이미 보유 (스킵)", flush=True)

        if status == "upcoming":
            print(f"  -> KR TA_{kr_sid:03d}은 개막 전({km.get('startTime')})이므로 KR 수집 생략 (사전 예측 모드)", flush=True)
        else:
            print(f"  -> KR S{kr_sid:03d} 실시간/최종 기본 4종 수집 중...", flush=True)
            state["armed"] = False
            select_server_ui(page, 7)
            state["armed"] = True
            state["srv"] = 7
            state["season"] = kr_sid
            ok = select_season_ui(page, kr_sid)
            if ok:
                got = wait_kinds(page, 7, kr_sid, min_kinds=3, timeout_s=16.0)
                print(f"  -> KR S{kr_sid:03d} 확보 항목: {sorted(got)}", flush=True)
            else:
                print(f"  [경고] KR S{kr_sid:03d} 드롭다운 선택 실패", flush=True)

        ctx.close()
        browser.close()

    return kr_sid, jp_sid, km, jm, status


def run_step(cmd: List[str], label: str) -> None:
    print(f"\n[{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"{label} 실패 (exit={proc.returncode})")


def run_smoke_check(raid_key: str) -> None:
    print(f"\n[4/4] {raid_key} 웹 번들 & raid_engine.js 스모크 검증...", flush=True)

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(ROOT)))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            br = pw.chromium.launch()
            page = br.new_page()
            errs = []
            page.on("pageerror", lambda e: errs.append(str(e)))
            page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle", timeout=25000)
            res = page.evaluate("""async (rk) => {
                const { RaidPredictionEngine } = await import('./raid_engine.js');
                const bundle = await (await fetch('./web_data/raids/' + rk + '.json')).json();
                const eng = new RaidPredictionEngine(bundle);
                const band = eng.predictCutoffBand(12000, 0.8);
                const pred = eng.predictRankDistribution(band.expectedCutoff.score, { platRank: 12000 });
                return {
                    raid_key: bundle.raid.raid_key,
                    boss: bundle.raid.boss_name,
                    kr_status: bundle.raid.kr_status,
                    has_jp_fine: Boolean(bundle.jp_fine_segs && Object.keys(bundle.jp_fine_segs).length > 0),
                    d2_train_n: bundle.d2_growth_table ? bundle.d2_growth_table.train_seasons.length : 0,
                    snap_cnt: (bundle.snapshots || []).length,
                    latest_h: bundle.latest_snapshot ? bundle.latest_snapshot.hours_left : null,
                    latest_has_cdf: Boolean(bundle.latest_snapshot && bundle.latest_snapshot.live_cdf),
                    cal_mode: eng.calibrationSummary ? eng.calibrationSummary.mode : 'unknown',
                    opt: band.optimisticCutoff,
                    exp: band.expectedCutoff,
                    safe: band.safeCutoff,
                    med_rank: pred.medianRank,
                };
            }""", raid_key)
            br.close()
    finally:
        httpd.shutdown()

    print(
        f"  -> {res['raid_key']} ({res['boss']}) | 상태={res['kr_status']} | JS에러={len(errs)}건\n"
        f"     D2학습={res['d2_train_n']}시즌 | JP정밀곡선={res['has_jp_fine']} | "
        f"스냅샷={res['snap_cnt']}개 (최신={res['latest_h']}h, CDF={res['latest_has_cdf']})\n"
        f"     모드={res['cal_mode']} | 12,000위 예상컷: "
        f"낙관 {res['opt']['score']:,.0f}({res['opt']['segment']}) <= "
        f"기준 {res['exp']['score']:,.0f}({res['exp']['segment']}) <= "
        f"안전 {res['safe']['score']:,.0f}({res['safe']['segment']})"
    )
    if errs:
        raise RuntimeError(f"브라우저 오류 감지: {errs}")


def main() -> None:
    ap = argparse.ArgumentParser(description="실전 총력전(TA) 원클릭 시즌 갱신 파이프라인 (upcoming / live / finished)")
    ap.add_argument("--kr-season", type=int, default=None, help="대상 KR 시즌 번호 (생략 시 최신 미마감 시즌 자동 선택)")
    ap.add_argument("--jp-season", type=int, default=None, help="대응 JP 시즌 번호 (생략 시 boss+지형 자동 매칭)")
    ap.add_argument("--skip-fetch", action="store_true", help="arona.icu 접속 생략, 로컬 파일로만 변환·빌드")
    ap.add_argument("--force-jp", action="store_true", help="JP 기본 4종이 이미 있어도 다시 수집")
    ap.add_argument("--fetch-jp-fine", action="store_true", help="JP fine_curve.json이 없으면 로그인 수집기(22p) 연계 실행")
    ap.add_argument("--fetch-kr-fine", action="store_true", help="마감된 KR fine_curve.json이 없으면 로그인 수집기(23p) 연계 실행")
    ap.add_argument("--headless", action="store_true", help="기본 4종 수집 시 헤드리스 실행")
    ap.add_argument("--no-smoke", action="store_true", help="마지막 브라우저 스모크 검증 생략")
    args = ap.parse_args()

    if args.skip_fetch:
        kr_sid, jp_sid, km, jm, status = resolve_pair(args.kr_season, args.jp_season)
        print(f"[로컬 모드] KR TA_{kr_sid:03d} ({km.get('boss')}, {status}) <-> JP S{jp_sid:03d}")
    else:
        kr_sid, jp_sid, km, jm, status = fetch_basic_season_data(
            args.kr_season, args.jp_season, force_jp=args.force_jp, headless=args.headless
        )

    if args.fetch_jp_fine and not has_fine_curve(3, jp_sid):
        run_step(
            [sys.executable, "-X", "utf8", "scripts/collect_arona_fine_curves.py", "--servers", "3", "--seasons", str(jp_sid)],
            f"JP S{jp_sid:03d} 정밀 곡선(22p) 수집",
        )
    if args.fetch_kr_fine and status == "finished" and not has_fine_curve(7, kr_sid):
        run_step(
            [sys.executable, "-X", "utf8", "scripts/collect_arona_fine_curves.py", "--servers", "7", "--seasons", str(kr_sid)],
            f"KR S{kr_sid:03d} 마감 정밀 곡선(23p) 수집",
        )

    run_step(
        [sys.executable, "-X", "utf8", "scripts/arona_to_master.py", "--merge-xlsx", "--include-snapshots"],
        "2/4 마스터 엑셀 병합",
    )
    run_step(
        [sys.executable, "-X", "utf8", "scripts/raid_excel_importer.py", "--input", "raid_master_input.xlsx", "--clean"],
        "3/4 JSON 변환 및 스키마 검증",
    )
    run_step(
        [sys.executable, "-X", "utf8", "scripts/build_web_bundle.py", "--all"],
        "3.5/4 V2.1 웹 번들 재빌드",
    )

    if not args.no_smoke:
        run_smoke_check(f"TA_{kr_sid:03d}")

    if not has_fine_curve(3, jp_sid):
        print(
            f"\n[안내] JP S{jp_sid:03d} fine_curve.json이 아직 없습니다. "
            f"개막 전 1회만 아래 명령으로 받아두면 TA_{kr_sid:03d} 진행 중 M3-Tight 정밀 보간이 자동 활성화됩니다:\n"
            f"  python -X utf8 scripts\\update_live_season.py --kr-season {kr_sid} --skip-fetch --fetch-jp-fine"
        )


if __name__ == "__main__":
    main()
