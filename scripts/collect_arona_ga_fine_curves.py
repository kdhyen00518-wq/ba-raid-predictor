from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ARONA_GA_DIR = ROOT / "arona_data" / "GA"
KST = timezone(timedelta(hours=9))

SERVER_LABELS = {
    7: ("한국 서버", ["한국", "KR"]),
    3: ("일본 서버", ["일본", "JP"]),
}

TROPHY_CUT_RANKS = {
    2000, 10000, 12000, 20000, 40000, 50000,
    55000, 100000, 120000, 200000, 240000,
}

QUOTA_PATTERNS = ("上限", "超过", "频繁", "次数", "限制", "한도", "제한", "너무 많", "too many", "rate limit")
BAN_PATTERNS = ("IP已被封禁", "已被封禁", "949830458", "차단되었습니다")

# 1~500위 무료 9p + 501~1,000위(65,85) 및 type=2 사이 밀집구간 18p (72p 제한 기준 1세션 4시즌)
TOP500_PAGES_LE50 = [1, 3, 5, 10, 15, 20, 30, 40, 50]
KR_DENSE_PAGES_GE51 = [65, 85, 100, 150, 180, 300, 420, 540, 660, 780, 900, 1020, 1140, 1250, 1350, 1500, 1750, 2000]
JP_DENSE_PAGES_GE51 = [65, 85, 150, 250, 350, 500, 650, 850, 1050, 1250, 1450, 1650, 1850, 2050, 2300, 2600, 3000, 3600]

INIT_HOOK_JS = r"""
(() => {
  try { Object.defineProperty(navigator, 'webdriver', { get: () => undefined }); } catch (e) {}

  window.__ga_reqs = [];
  window.__ga_lists = [];
  window.__ga_errors = [];

  const origStringify = JSON.stringify;
  const origParse = JSON.parse;
  let inHook = false;

  function pushLim(arr, item, maxLen = 24) {
    arr.push(item);
    if (arr.length > maxLen) arr.shift();
  }

  JSON.stringify = function (value, replacer, space) {
    const out = origStringify.call(this, value, replacer, space);
    if (!inHook && typeof out === "string" && out.length >= 4 && out.length <= 1200) {
      if (value && typeof value === "object" && !Array.isArray(value)) {
        if (!out.includes('"crypt"') && !out.includes('"logversion"') && /(season|server|page|size|type|rank|boss|group|dataType)/i.test(out)) {
          inHook = true;
          try {
            pushLim(window.__ga_reqs, { ts: Date.now(), payload: origParse(out) });
          } catch (_) {}
          inHook = false;
        }
      }
    }
    return out;
  };

  JSON.parse = function (text, reviver) {
    const res = origParse.call(this, text, reviver);
    if (inHook) return res;
    try {
      if (typeof text !== "string" || text.length < 20 || text.length > 50_000_000) return res;
      if (!res || typeof res !== "object") return res;
      if (res.crypt === true && typeof res.data === "string") return res;
      if (text.includes('"FavorItemTags"') || text.includes('"CraftQuality"') || text.includes('"BulletType"') || text.includes('"LevelUpFeedExp"')) {
        return res;
      }
      if ("lang" in res && "logversion" in res) return res;

      if (typeof res.code === "number" && res.code !== 200 && res.message) {
        pushLim(window.__ga_errors, { code: res.code, message: String(res.message) }, 10);
      }

      if (Array.isArray(res.records) && "totalPages" in res) {
        inHook = true;
        const reqSnap = window.__ga_reqs.slice(-8);
        inHook = false;
        pushLim(window.__ga_lists, { data: res, reqs: reqSnap }, 20);
        return res;
      }

      const isSeasonList = Array.isArray(res.data) && res.data.length > 0 && res.data[0] && typeof res.data[0] === "object" && "bossInfo" in res.data[0];
      const isPlayers = Array.isArray(res) && res.length > 0 && res[0] && typeof res[0] === "object" && "players" in res[0] && "maxRank" in res[0];
      const isCharts = Array.isArray(res.time) && res.data && typeof res.data === "object";
      const isTop = Array.isArray(res) && res.length > 0 && res[0] && typeof res[0] === "object" && "bestRankingPoint" in res[0] && "rank" in res[0];
      const isDiffHist = ("maximumDifficulty" in res || "lowestDifficulty" in res);

      if ((isSeasonList || isPlayers || isCharts || isTop || isDiffHist) && typeof window.__py_on_ga_basic === "function") {
        inHook = true;
        const meta = origStringify({ recentReqs: window.__ga_reqs.slice(-8) });
        inHook = false;
        window.__py_on_ga_basic(text, meta);
      }
    } catch (_) {}
    return res;
  };
})();
"""


def classify_basic(data: Any) -> Optional[str]:
    if isinstance(data, dict):
        if isinstance(data.get("data"), list) and data["data"] and isinstance(data["data"][0], dict) and "bossInfo" in data["data"][0]:
            return "season_list"
        if isinstance(data.get("time"), list) and isinstance(data.get("data"), dict):
            return "rank_cutoffs"
        if any(k in data for k in ("maximumDifficulty", "secondHighestDifficulty", "lowestDifficulty")):
            return "difficulty_history"
        return None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        first = data[0]
        if "players" in first and "maxRank" in first and "season" in first:
            return "season_players"
        if "rank" in first and "bestRankingPoint" in first:
            ranks = {int(x.get("rank", -1)) for x in data}
            if len(data) <= 4 and ranks and ranks.issubset(TROPHY_CUT_RANKS):
                return "trophy_cuts"
    return None


def launch_stealth_browser(pw, headless: bool = False):
    args = ["--disable-blink-features=AutomationControlled"]
    try:
        br = pw.chromium.launch(
            headless=headless,
            channel="chrome",
            args=args,
            ignore_default_args=["--enable-automation"],
        )
        print("[브라우저] PC 설치 실제 Chrome(channel=chrome) 실행됨", flush=True)
        return br
    except Exception:
        return pw.chromium.launch(
            headless=headless,
            args=args,
            ignore_default_args=["--enable-automation"],
        )


def close_modals(page) -> None:
    for _ in range(2):
        try:
            if page.locator(".el-overlay-dialog:visible").count() == 0:
                break
            page.keyboard.press("Escape")
            page.wait_for_timeout(200)
        except Exception:
            break


def detect_block_state(page) -> Tuple[Optional[str], Optional[str]]:
    try:
        body = page.evaluate("() => (document.body ? document.body.innerText.slice(0, 400) : '')")
        for pat in BAN_PATTERNS:
            if pat in body:
                return "ban", body.strip().replace("\n", " ")[:140]
        errs = page.evaluate("() => { const a = window.__ga_errors || []; window.__ga_errors = []; return a; }")
        for e in errs:
            msg = str(e.get("message") or "")
            if any(p in msg.lower() for p in QUOTA_PATTERNS):
                return "quota", f"code={e.get('code')} {msg}"
        notices = page.evaluate("""() => Array.from(document.querySelectorAll('.el-message, .el-notification, .el-message-box'))
            .map(el => (el.innerText || '').trim()).filter(Boolean).join(' | ')""")
        if notices:
            low = notices.lower()
            if any(p in low for p in QUOTA_PATTERNS):
                return "quota", notices[:140]
            if any(p in notices for p in BAN_PATTERNS):
                return "ban", notices[:140]
        if page.locator(".el-overlay-dialog:visible input[type='password']").count() > 0:
            return "login", "로그인 모달 감지"
    except Exception:
        pass
    return None, None


def clear_list_buffer(page, http_log: list) -> None:
    http_log.clear()
    try:
        page.evaluate("() => { window.__ga_lists = []; }")
    except Exception:
        pass


def find_list_req(reqs: list) -> Dict[str, Any]:
    for item in reversed(reqs or []):
        pl = item.get("payload")
        if isinstance(pl, dict) and "page" in pl and "type" in pl:
            return pl
    return {}


def wait_for_list_resp(
    page,
    http_log: list,
    expected_page: Optional[int] = None,
    expected_type: Optional[int] = None,
    expected_season: Optional[int] = None,
    expected_server: Optional[int] = None,
    timeout_s: float = 10.0,
) -> Tuple[Optional[Dict[str, Any]], str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        blk, msg = detect_block_state(page)
        if blk:
            return None, f"{blk}:{msg}"

        items = page.evaluate("() => { const a = window.__ga_lists || []; return a; }")
        for idx in range(len(items) - 1, -1, -1):
            it = items[idx]
            d = it.get("data") or {}
            req = find_list_req(it.get("reqs") or [])

            if expected_server is not None and req.get("server") is not None:
                if int(req["server"]) != expected_server:
                    continue
            if expected_season is not None and req.get("season") is not None:
                if int(req["season"]) != expected_season:
                    continue
            if expected_type is not None and req.get("type") is not None:
                if int(req["type"]) != expected_type:
                    continue
            if expected_page is not None:
                req_p = req.get("page")
                resp_p = d.get("page")
                ok_req = (req_p is not None and int(req_p) == expected_page)
                ok_resp = (resp_p is not None and int(resp_p) in (expected_page, expected_page - 1))
                if req_p is not None:
                    if not ok_req:
                        continue
                elif not ok_resp:
                    continue

            page.evaluate("() => { window.__ga_lists = []; }")
            return d, "ok"

        for st, u in list(http_log):
            if st in (401, 403, 429):
                return None, f"http_{st}:{u}"

        page.wait_for_timeout(180)
    return None, "timeout"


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
            page.wait_for_timeout(2400)
            return True
    page.keyboard.press("Escape")
    return False


def select_season_ui(page, season_id: int) -> Tuple[bool, bool]:
    close_modals(page)
    sel = page.locator(".el-select.raid-select--season").first
    cur_txt = sel.inner_text(timeout=8000).strip()
    pat = re.compile(rf"(?:시즌|Season|S)\s*0*{season_id}(?!\d)", re.I)
    if pat.search(cur_txt):
        return True, True
    sel.click(timeout=6000)
    page.wait_for_timeout(550)
    opts = page.locator(".el-select-dropdown:visible .el-select-dropdown__item")
    for i in range(opts.count()):
        t = opts.nth(i).inner_text().strip()
        if pat.search(t):
            opts.nth(i).scroll_into_view_if_needed()
            opts.nth(i).click(timeout=6000)
            return True, False
    page.keyboard.press("Escape")
    return False, False


def bounce_other_season_ui(page, exclude_season_id: int) -> bool:
    close_modals(page)
    sel = page.locator(".el-select.raid-select--season").first
    pat = re.compile(rf"(?:시즌|Season|S)\s*0*{exclude_season_id}(?!\d)", re.I)
    sel.click(timeout=6000)
    page.wait_for_timeout(550)
    opts = page.locator(".el-select-dropdown:visible .el-select-dropdown__item")
    for i in range(opts.count()):
        t = opts.nth(i).inner_text().strip()
        if t and not pat.search(t):
            opts.nth(i).scroll_into_view_if_needed()
            opts.nth(i).click(timeout=6000)
            page.wait_for_timeout(1600)
            return True
    page.keyboard.press("Escape")
    return False


def find_button(page, label: str):
    btn = page.locator("button").filter(has_text=re.compile(rf"^\s*{re.escape(label)}\s*$"))
    if btn.count() > 0:
        return btn.first
    return page.get_by_role("button", name=label, exact=True).first


def ensure_total_tab(page) -> None:
    try:
        btn = find_button(page, "종합")
        if btn.count() > 0:
            pressed = btn.get_attribute("aria-pressed")
            if pressed != "true":
                btn.click(timeout=4000)
                page.wait_for_timeout(800)
    except Exception:
        pass


def click_tab_and_wait(
    page,
    http_log: list,
    label: str,
    expected_type: int,
    server_id: int,
    season_id: int,
    force_toggle: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    close_modals(page)
    btn = find_button(page, label)
    if force_toggle and btn.get_attribute("aria-pressed") == "true":
        other = "순위" if label == "커트라인" else "커트라인"
        find_button(page, other).click(timeout=4000)
        page.wait_for_timeout(900)
    clear_list_buffer(page, http_log)
    btn.click(timeout=5000)
    return wait_for_list_resp(
        page, http_log, expected_page=1, expected_type=expected_type, expected_season=season_id, expected_server=server_id
    )


def jump_to_page(
    page,
    http_log: list,
    target_page: int,
    expected_type: int,
    server_id: int,
    season_id: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    close_modals(page)
    inp = page.locator("input[type='number']").first
    cur_v = (inp.input_value(timeout=4000) or "").strip()
    if cur_v == str(target_page):
        alt = "2" if target_page == 1 else "1"
        clear_list_buffer(page, http_log)
        inp.fill(alt)
        inp.press("Enter")
        wait_for_list_resp(page, http_log, expected_page=int(alt), expected_type=expected_type, expected_season=season_id, expected_server=server_id, timeout_s=6.0)
        page.wait_for_timeout(400)
    clear_list_buffer(page, http_log)
    inp.fill(str(target_page))
    inp.press("Enter")
    return wait_for_list_resp(
        page, http_log, expected_page=target_page, expected_type=expected_type, expected_season=season_id, expected_server=server_id
    )


def load_checkpoint(out_path: Path) -> Tuple[Dict[int, Dict[str, Any]], Set[int], bool, Set[int], int]:
    if not out_path.is_file():
        return {}, set(), False, set(), 0
    try:
        d = json.loads(out_path.read_text(encoding="utf-8"))
        pts = {int(p["rank"]): p for p in (d.get("points") or []) if p.get("rank") and p.get("score")}
        t2_ranks = {int(r) for r in (d.get("type2_ranks") or [])}
        t2_done = bool(d.get("type2_done", False))
        t1_pages = {int(p) for p in (d.get("type1_pages_done") or [])}
        tot = int(d.get("total_data") or 0)
        return pts, t2_ranks, t2_done, t1_pages, tot
    except Exception:
        return {}, set(), False, set(), 0


def save_checkpoint(
    out_path: Path,
    server_id: int,
    season_id: int,
    points: Dict[int, Dict[str, Any]],
    type2_ranks: Set[int],
    type2_done: bool,
    type1_pages_done: Set[int],
    total_data: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [points[r] for r in sorted(points.keys())]
    doc = {
        "mode": "GA",
        "server_id": server_id,
        "season_id": season_id,
        "total_data": total_data,
        "point_count": len(ordered),
        "type2_done": type2_done,
        "type2_ranks": sorted(type2_ranks),
        "type1_pages_done": sorted(type1_pages_done),
        "updated_at": datetime.now(KST).isoformat(timespec="seconds"),
        "points": ordered,
    }
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def add_records(points: Dict[int, Dict[str, Any]], type2_ranks: Set[int], resp: Dict[str, Any], source_tag: str, is_type2: bool) -> int:
    added = 0
    for r in (resp.get("records") or []):
        if not isinstance(r, dict):
            continue
        rk = r.get("rank")
        sc = r.get("bestRankingPoint")
        if rk is None or sc is None:
            continue
        rk_i, sc_i = int(rk), int(sc)
        if rk_i <= 0 or sc_i <= 0:
            continue
        if rk_i not in points:
            added += 1
        points[rk_i] = {
            "rank": rk_i,
            "score": sc_i,
            "tier": r.get("tier"),
            "source": source_tag,
        }
        if is_type2:
            type2_ranks.add(rk_i)
    return added


def parse_targets(args) -> List[Tuple[int, int]]:
    if args.targets:
        out = []
        for tok in args.targets.split(","):
            tok = tok.strip()
            if not tok:
                continue
            s_srv, s_sid = tok.split(":")
            out.append((int(s_srv), int(s_sid)))
        return out

    srvs = [int(x.strip()) for x in args.servers.split(",") if x.strip()]
    if args.seasons:
        sids = [int(x.strip()) for x in args.seasons.split(",") if x.strip()]
        return [(srv, sid) for srv in srvs for sid in sids]

    out = []
    for srv in srvs:
        default_sids = list(range(37, 30, -1)) if srv == 3 else list(range(36, 30, -1))
        for sid in default_sids:
            out.append((srv, sid))
    return out


def sleep_jitter(base: float) -> None:
    time.sleep(max(1.0, base + random.uniform(-0.5, 0.7)))


def main() -> None:
    ap = argparse.ArgumentParser(description="arona.icu 대결전(GA) 기본 컷 + 총점 정밀 곡선 수집기")
    ap.add_argument("--targets", default="", help="직접 지정 (예: 3:37,3:36,7:36,3:35)")
    ap.add_argument("--servers", default="3,7", help="수집 서버 ID (3=JP, 7=KR)")
    ap.add_argument("--seasons", default="", help="특정 시즌 목록 (예: 37,36,35,34,33,32,31)")
    ap.add_argument("--basic-only", action="store_true", help="비로그인 모드: 기본컷 + type=2 커트라인 전 페이지만 수집 (쿼터 0회)")
    ap.add_argument("--skip-top500", action="store_true", help="type=1 1~500위(<=50p) 9페이지 생략")
    ap.add_argument("--delay", type=float, default=None, help="페이지 점프 간 평균 지연(초)")
    ap.add_argument("--quota-limit", type=int, default=72, help="예방적 일시정지 기준(>=51p 횟수)")
    ap.add_argument("--force", action="store_true", help="완료된 시즌도 다시 점검")
    args = ap.parse_args()

    delay_base = args.delay if args.delay is not None else (1.8 if args.basic_only else 3.2)
    targets = parse_targets(args)
    print(f"=== 대결전(GA) 수집 계획 ({'비로그인 기본+커트라인' if args.basic_only else '로그인 정밀곡선 9+18p/시즌'}): 총 {len(targets)}개 ===", flush=True)
    for srv, sid in targets:
        print(f"  - srv_{srv} ({SERVER_LABELS[srv][0]}) S{sid:03d}", flush=True)

    state: Dict[str, Any] = {"srv": None, "season": None, "armed": False}
    basic_captured: Dict[Tuple[int, int], Set[str]] = {}
    saved_lists: Set[int] = set()

    def on_ga_basic(raw_text: str, meta_text: str) -> None:
        try:
            data = json.loads(raw_text)
            kind = classify_basic(data)
            if kind is None:
                return
            meta = json.loads(meta_text)
            srv_val: Optional[int] = None
            sea_val: Optional[int] = None
            for item in reversed(meta.get("recentReqs") or []):
                pl = item.get("payload")
                if not isinstance(pl, dict):
                    continue
                if srv_val is None and pl.get("server") is not None:
                    try:
                        srv_val = int(pl["server"])
                    except Exception:
                        pass
                if sea_val is None and pl.get("season") is not None:
                    try:
                        sea_val = int(pl["season"])
                    except Exception:
                        pass
                if srv_val is not None and sea_val is not None:
                    break

            if kind in ("season_list", "season_players"):
                if state["srv"] not in (3, 7):
                    return
                srv_val = state["srv"]
                if kind == "season_list":
                    rows = data.get("data") or []
                    if not rows or "14:00" in str(rows[-1].get("startTime", "")):
                        return
                out_dir = ARONA_GA_DIR / f"srv_{srv_val}"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{kind}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                if kind == "season_list":
                    saved_lists.add(srv_val)
                return

            if not state["armed"] or state["srv"] not in (3, 7) or state["season"] is None:
                return
            if srv_val is not None and srv_val != state["srv"]:
                return
            if sea_val is not None and sea_val != state["season"]:
                return

            srv_use = state["srv"]
            sea_use = state["season"]
            out_dir = ARONA_GA_DIR / f"srv_{srv_use}" / f"S{sea_use:03d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{kind}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            basic_captured.setdefault((srv_use, sea_use), set()).add(kind)
        except Exception:
            pass

    ge51_count = 0
    completed = 0

    with sync_playwright() as pw:
        browser = launch_stealth_browser(pw, headless=False)
        ctx = browser.new_context(no_viewport=True)
        ctx.expose_function("__py_on_ga_basic", on_ga_basic)
        ctx.add_init_script(INIT_HOOK_JS)
        page = ctx.new_page()

        http_log: list = []
        page.on(
            "response",
            lambda resp: http_log.append((resp.status, resp.url.split("arona.icu")[-1]))
            if "api.arona.icu/api/eliminate_raid_rank/list" in resp.url
            else None,
        )

        page.goto("https://arona.icu/eliminateRaidRank", wait_until="domcontentloaded", timeout=35000)
        page.wait_for_timeout(3000)

        blk, msg = detect_block_state(page)
        if blk == "ban":
            browser.close()
            raise RuntimeError(f"IP 차단 감지됨 (VPN 변경 후 재시도): {msg}")

        if not args.basic_only:
            print("\n[안내] VPN 연결 확인 후, 열린 실제 Chrome 창에서 arona.icu에 로그인해 주세요.", flush=True)
            input("로그인 완료 후 Enter를 누르면 대결전 정밀 곡선 수집을 시작합니다... ")
            if "eliminateRaidRank" not in (page.url or ""):
                page.goto("https://arona.icu/eliminateRaidRank", wait_until="domcontentloaded", timeout=35000)
                page.wait_for_timeout(2500)

        cur_srv: Optional[int] = None
        for idx, (srv, sid) in enumerate(targets, 1):
            out_path = ARONA_GA_DIR / f"srv_{srv}" / f"S{sid:03d}" / "fine_curve.json"
            pts, t2_ranks, t2_done, t1_pages_done, total_data = load_checkpoint(out_path)

            want_ge51 = JP_DENSE_PAGES_GE51 if srv == 3 else KR_DENSE_PAGES_GE51
            want_le50 = [] if args.skip_top500 else TOP500_PAGES_LE50
            want_t1 = want_le50 + want_ge51

            basic_ok = (ARONA_GA_DIR / f"srv_{srv}" / f"S{sid:03d}" / "rank_cutoffs.json").is_file()
            if not args.force:
                if args.basic_only and t2_done and basic_ok:
                    print(f"[{idx}/{len(targets)}] srv_{srv} S{sid:03d} 이미 완료 (type2={len(t2_ranks)}점) -> 스킵", flush=True)
                    completed += 1
                    continue
                if (not args.basic_only) and t2_done and all(p in t1_pages_done for p in want_t1):
                    print(f"[{idx}/{len(targets)}] srv_{srv} S{sid:03d} 이미 완료 (총 {len(pts)}점) -> 스킵", flush=True)
                    completed += 1
                    continue

            t0 = time.time()
            print(f"\n[{idx}/{len(targets)}] srv_{srv} S{sid:03d} 수집 시작...", flush=True)

            if cur_srv != srv:
                state["armed"] = False
                state["srv"] = srv
                state["season"] = None
                if not select_server_ui(page, srv):
                    print(f"  [경고] srv_{srv} 서버 선택 실패 -> 스킵", flush=True)
                    continue
                cur_srv = srv

            ensure_total_tab(page)
            state["armed"] = True
            state["srv"] = srv
            state["season"] = sid
            clear_list_buffer(page, http_log)

            ok_sel, was_same = select_season_ui(page, sid)
            if not ok_sel:
                print(f"  [스킵] srv_{srv} 드롭다운에 S{sid:03d} 없음", flush=True)
                continue

            if was_same and (args.force or not basic_ok):
                state["armed"] = False
                if bounce_other_season_ui(page, sid):
                    state["armed"] = True
                    state["srv"] = srv
                    state["season"] = sid
                    clear_list_buffer(page, http_log)
                    ok_sel, was_same = select_season_ui(page, sid)
                    t_wait = time.time()
                    while time.time() - t_wait < 4.5:
                        if "rank_cutoffs" in basic_captured.get((srv, sid), set()):
                            break
                        page.wait_for_timeout(200)
                else:
                    state["armed"] = True

            # 1) type=2 커트라인 전 페이지 수집 (0쿼터)
            if args.force or not t2_done or not basic_ok:
                d2: Optional[Dict[str, Any]] = None
                st2 = "init"
                if not was_same:
                    d2, st2 = wait_for_list_resp(page, http_log, expected_page=1, expected_type=2, expected_season=sid, expected_server=srv, timeout_s=6.0)
                if d2 is None:
                    d2, st2 = click_tab_and_wait(page, http_log, "커트라인", expected_type=2, server_id=srv, season_id=sid, force_toggle=True)
                if d2 is None:
                    print(f"  [경고] srv_{srv} S{sid:03d} 커트라인 p1 실패 ({st2})", flush=True)
                    continue

                t2_pages = max(1, int(d2.get("totalPages") or 1))
                add_records(pts, t2_ranks, d2, "type2_p1", is_type2=True)
                for p in range(2, t2_pages + 1):
                    sleep_jitter(min(delay_base, 1.8))
                    dp, stp = jump_to_page(page, http_log, p, expected_type=2, server_id=srv, season_id=sid)
                    if dp is None:
                        print(f"  [경고] srv_{srv} S{sid:03d} 커트라인 p{p}/{t2_pages} 실패 ({stp})", flush=True)
                        break
                    add_records(pts, t2_ranks, dp, f"type2_p{p}", is_type2=True)
                t2_done = True
                save_checkpoint(out_path, srv, sid, pts, t2_ranks, t2_done, t1_pages_done, total_data)
                got_basic = sorted(basic_captured.get((srv, sid), set()))
                print(f"  -> type=2 커트라인 완료 ({t2_pages}p, {len(t2_ranks)}점 | 기본파일={got_basic})", flush=True)

            if args.basic_only:
                completed += 1
                continue

            # 2) type=1 순위 밀집구간 수집 (1~500위 9p 무료 + 501위~ 18p)
            d1, st1 = click_tab_and_wait(page, http_log, "순위", expected_type=1, server_id=srv, season_id=sid, force_toggle=True)
            if d1 is None:
                print(f"  [경고] srv_{srv} S{sid:03d} 순위 탭 진입 실패 ({st1})", flush=True)
                continue

            total_pages = max(1, int(d1.get("totalPages") or 1))
            total_data = max(total_data, int(d1.get("totalData") or 0))
            add_records(pts, t2_ranks, d1, "type1_p1", is_type2=False)
            t1_pages_done.add(1)

            rem_pages = [p for p in want_t1 if p <= total_pages and (args.force or p not in t1_pages_done)]
            print(f"  -> type=1 미수집 {len(rem_pages)}p 진행 (전체 {total_data:,}명 / 현 세션 >=51p={ge51_count}/{args.quota_limit})", flush=True)

            aborted = False
            for pi, p in enumerate(rem_pages, 1):
                if p >= 51 and ge51_count >= args.quota_limit:
                    print(f"\n[예방 정지] 현 세션 >=51p 요청 {ge51_count}회 도달. 체크포인트 저장됨.", flush=True)
                    ans = input("IP 변경/재로그인 후 계속하려면 Enter, 여기서 종료하려면 q 입력: ").strip().lower()
                    if ans == "q":
                        aborted = True
                        break
                    ge51_count = 0

                sleep_jitter(delay_base)
                dp, stp = jump_to_page(page, http_log, p, expected_type=1, server_id=srv, season_id=sid)
                if dp is None:
                    print(f"  [중단/재시도 필요] p={p} 실패 ({stp})", flush=True)
                    ans = input("복구 후 재시도하려면 Enter, 이 시즌을 중단하려면 q 입력: ").strip().lower()
                    if ans == "q":
                        aborted = True
                        break
                    select_server_ui(page, srv)
                    select_season_ui(page, sid)
                    click_tab_and_wait(page, http_log, "순위", expected_type=1, server_id=srv, season_id=sid, force_toggle=True)
                    dp, stp = jump_to_page(page, http_log, p, expected_type=1, server_id=srv, season_id=sid)
                    if dp is None:
                        aborted = True
                        break

                if p >= 51:
                    ge51_count += 1
                add_records(pts, t2_ranks, dp, f"type1_p{p}", is_type2=False)
                t1_pages_done.add(p)
                save_checkpoint(out_path, srv, sid, pts, t2_ranks, t2_done, t1_pages_done, total_data)

                if pi % 8 == 0 or pi == len(rem_pages):
                    print(f"     [srv_{srv} S{sid:03d}] 진행 {pi}/{len(rem_pages)}p (누적 {len(pts)}점, >=51p={ge51_count}/{args.quota_limit})", flush=True)

            if aborted:
                print(f"  -> 부분 저장 후 종료: {out_path.relative_to(ROOT)} ({len(pts)}점)", flush=True)
                break

            completed += 1
            print(f"  -> 완료: {out_path.relative_to(ROOT)} (총 {len(pts)}점, {time.time() - t0:.1f}s)", flush=True)

        ctx.close()
        browser.close()

    print(f"\n=== 작업 종료: {completed}/{len(targets)}개 완료 (season_list 갱신 서버={sorted(saved_lists)}) ===", flush=True)


if __name__ == "__main__":
    main()
