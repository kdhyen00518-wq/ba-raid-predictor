import argparse
import bisect
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ARONA_TA_DIR = ROOT / "arona_data" / "TA"

SERVER_LABELS = {
    7: ("한국 서버", ["한국", "KR"]),
    3: ("일본 서버", ["일본", "JP"]),
}

QUOTA_PATTERNS = (
    "오늘 뒤쪽 페이지를 볼 수 있는 횟수를 모두 사용",
    "뒤쪽 페이지를 볼 수 있는 횟수",
    "횟수를 모두 사용했습니다",
    "내일 다시 이용해 주세요",
)

BAN_PATTERNS = (
    "IP已被封禁",
    "已被封禁",
    "949830458",
    "차단되었습니다",
)

HOOK_JS = r"""
(() => {
  try {
    Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
  } catch (e) {}

  window.__reqs = [];
  window.__resps = [];
  window.__quotaHits = [];
  window.__banHits = [];
  window.__apiErrors = [];

  const QUOTA_RE = /(오늘\s*뒤쪽\s*페이지를\s*볼\s*수\s*있는\s*횟수|횟수를\s*모두\s*사용|내일\s*다시\s*이용|daily\s*limit|quota)/i;
  const BAN_RE = /(IP已被封禁|已被封禁|949830458|차단되었습니다)/i;

  const origStringify = JSON.stringify;
  JSON.stringify = function (value, replacer, space) {
    const out = origStringify.call(this, value, replacer, space);
    try {
      if (typeof out === "string" && out.length < 3000 && !out.includes('"crypt"') && !out.includes('"logversion"')) {
        if (/(season|server|page|size|type|rank)/i.test(out)) {
          window.__reqs.push({ ts: Date.now(), obj: value, raw: out });
        }
      }
    } catch (e) {}
    return out;
  };

  const origParse = JSON.parse;
  JSON.parse = function (text, reviver) {
    const res = origParse.call(this, text, reviver);
    try {
      if (res && typeof res === "object") {
        const msg = typeof res.message === "string" ? res.message : "";
        if (res.code !== undefined && res.code !== 200 && res.code !== 0) {
          window.__apiErrors.push({ ts: Date.now(), code: res.code, msg });
        }
        if (msg && BAN_RE.test(msg)) {
          window.__banHits.push({ ts: Date.now(), msg, code: res.code });
        } else if (msg && QUOTA_RE.test(msg)) {
          window.__quotaHits.push({ ts: Date.now(), msg, code: res.code });
        }
        if (res.crypt === true && typeof res.data === "string") return res;
        if ("lang" in res && "logversion" in res) return res;
        if ("records" in res && "page" in res && "totalPages" in res) {
          window.__resps.push({ ts: Date.now(), data: res });
        }
      }
    } catch (e) {}
    return res;
  };
})();
"""


def discover_seasons(server_id: int) -> list[int]:
    srv_dir = ARONA_TA_DIR / f"srv_{server_id}"
    if not srv_dir.is_dir():
        return []
    sids = []
    for p in srv_dir.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"S0*(\d+)", p.name, re.I)
            if m:
                sids.append(int(m.group(1)))
    return sorted(sids, reverse=True)


def build_adaptive_pages(server_id: int, total_pages: int, include_top500: bool = False) -> list[int]:
    pages = set()
    if include_top500:
        pages.update([3, 5, 7, 9, 11, 13, 15, 17, 20, 25, 30, 35, 40, 45, 50])

    if server_id == 7:
        # KR >= 51p 총 23p
        quota_pages = [
            60, 80, 100,
            160, 200, 280, 320, 400, 440, 520, 560, 640, 680,
            760, 800, 880, 920, 1000, 1040, 1120, 1160,
            1300, 1450,
        ]
    else:
        # JP >= 51p 총 22p (2,000p 이내, 20,000위~는 type=2 커트라인으로 확보)
        quota_pages = [
            70, 95,
            130, 170, 270, 340, 470, 540, 670, 740, 870, 940,
            1070, 1140, 1270, 1340, 1470, 1540, 1670, 1740, 1870, 1940,
        ]

    pages.update(quota_pages)
    return sorted(p for p in pages if 2 <= p <= total_pages)


def is_page_covered(existing_t1_ranks: list[int], server_id: int, page_num: int) -> bool:
    if not existing_t1_ranks:
        return False
    r_mid = (page_num - 1) * 10 + 5
    if r_mid <= 200:
        tol = 15
    elif r_mid <= 500:
        tol = 28
    elif r_mid <= 1200:
        tol = 80
    else:
        tol = 180 if server_id == 7 else 280
    idx = bisect.bisect_left(existing_t1_ranks, r_mid)
    if idx < len(existing_t1_ranks) and abs(existing_t1_ranks[idx] - r_mid) <= tol:
        return True
    if idx > 0 and abs(existing_t1_ranks[idx - 1] - r_mid) <= tol:
        return True
    return False


def clear_buffers(page, http_log: list):
    http_log.clear()
    try:
        page.evaluate(
            "() => { window.__reqs = []; window.__resps = []; "
            "window.__quotaHits = []; window.__banHits = []; window.__apiErrors = []; }"
        )
    except Exception:
        pass


def read_buffers(page):
    try:
        return page.evaluate(
            "() => ({ reqs: window.__reqs || [], resps: window.__resps || [], "
            "quotaHits: window.__quotaHits || [], banHits: window.__banHits || [], "
            "apiErrors: window.__apiErrors || [] })"
        )
    except Exception:
        return {"reqs": [], "resps": [], "quotaHits": [], "banHits": [], "apiErrors": []}


def read_notice_text(page) -> str:
    try:
        texts = page.evaluate("""() => {
          const sels = ['.el-message', '.el-notification', '.el-message-box', '.el-overlay-dialog'];
          const out = [];
          for (const s of sels) {
            for (const el of document.querySelectorAll(s)) {
              const st = window.getComputedStyle(el);
              if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
              const t = (el.innerText || '').trim().replace(/\\s+/g, ' ');
              if (t) out.push(t.slice(0, 160));
            }
          }
          return out.slice(0, 4);
        }""")
        return " | ".join(texts)
    except Exception:
        return ""


def detect_block_state(page, buf=None) -> tuple[str | None, str | None]:
    if buf and buf.get("banHits"):
        return "ip_banned", str(buf["banHits"][-1].get("msg") or "IP banned")
    if buf and buf.get("quotaHits"):
        return "quota_exceeded", str(buf["quotaHits"][-1].get("msg") or "Daily quota hit")

    notice = read_notice_text(page)
    if notice:
        for pat in BAN_PATTERNS:
            if pat in notice:
                return "ip_banned", notice
        for pat in QUOTA_PATTERNS:
            if pat in notice:
                return "quota_exceeded", notice

    try:
        body_head = page.evaluate("() => (document.body ? document.body.innerText.slice(0, 300) : '')")
        for pat in BAN_PATTERNS:
            if pat in body_head:
                return "ip_banned", body_head.strip().replace("\n", " ")[:140]
    except Exception:
        pass
    return None, None


def has_login_modal(page) -> bool:
    try:
        return page.locator('.el-overlay-dialog[aria-label="로그인"]:visible, .el-overlay-dialog:has-text("로그인"):visible').count() > 0
    except Exception:
        return False


def close_modals(page):
    for _ in range(3):
        try:
            if page.locator(".el-overlay-dialog:visible").count() == 0:
                break
            page.keyboard.press("Escape")
            page.wait_for_timeout(200)
            btn = page.locator(".el-overlay-dialog:visible .el-dialog__headerbtn").first
            if btn.count() > 0:
                btn.click(timeout=800)
                page.wait_for_timeout(150)
        except Exception:
            break


def wait_for_list_resp(page, http_log: list, expected_page=None, expected_type=None, expected_season=None, timeout_s=9.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if has_login_modal(page):
            return None, "login_required"
        buf = read_buffers(page)
        bkind, bmsg = detect_block_state(page, buf)
        if bkind:
            return None, f"{bkind}:{bmsg}"

        # HTTP 비정상 상태코드 감지
        bad_http = [h for h in http_log if h["status"] != 200]
        if bad_http:
            return None, f"http_error:{bad_http[-1]}"

        # API 에러 코드 감지
        if buf.get("apiErrors"):
            return None, f"api_error:{buf['apiErrors'][-1]}"

        reqs = buf["reqs"]
        resps = buf["resps"]
        req_ok = True
        if expected_season is not None or expected_type is not None:
            list_reqs = [
                r["obj"] for r in reqs
                if isinstance(r.get("obj"), dict) and "page" in r["obj"] and "type" in r["obj"]
            ]
            if list_reqs:
                last_req = list_reqs[-1]
                if expected_season is not None and last_req.get("season") != expected_season:
                    req_ok = False
                if expected_type is not None and last_req.get("type") != expected_type:
                    req_ok = False

        if req_ok and resps:
            for item in reversed(resps):
                d = item["data"]
                got_p = int(d.get("page") or -1)
                if expected_page is None or got_p == expected_page:
                    return d, "ok"
                if expected_page is not None and expected_page > 1 and got_p == 1:
                    notice = read_notice_text(page)
                    last_h = http_log[-1] if http_log else None
                    sent = [r["raw"] for r in reqs[-3:]]
                    return None, f"reset_to_p1(notice={notice!r}, http={last_h}, reqs={sent})"

        page.wait_for_timeout(160)

    notice = read_notice_text(page)
    last_h = http_log[-1] if http_log else None
    buf = read_buffers(page)
    sent = [r["raw"] for r in buf["reqs"][-3:]]
    return None, f"timeout(notice={notice!r}, http={last_h}, reqs={sent})"


def select_server(page, http_log: list, server_id: int) -> bool:
    try:
        close_modals(page)
        _, keywords = SERVER_LABELS[server_id]
        sel = page.locator(".el-select.raid-select").first
        cur_txt = sel.inner_text(timeout=5000).strip()
        if any(k in cur_txt for k in keywords):
            return True
        clear_buffers(page, http_log)
        sel.click(timeout=5000)
        page.wait_for_timeout(500)
        opts = page.locator(".el-select-dropdown:visible .el-select-dropdown__item")
        for i in range(opts.count()):
            t = opts.nth(i).inner_text().strip()
            if any(k in t for k in keywords):
                opts.nth(i).scroll_into_view_if_needed()
                opts.nth(i).click(timeout=5000)
                page.wait_for_timeout(2800)
                return True
        page.keyboard.press("Escape")
    except Exception:
        pass
    return False


def select_season(page, http_log: list, season_id: int) -> bool:
    try:
        close_modals(page)
        sel = page.locator(".el-select.raid-select--season").first
        cur_txt = sel.inner_text(timeout=5000).strip()
        pat = re.compile(rf"(?:시즌|Season|S)\s*0*{season_id}(?!\d)", re.I)
        if pat.search(cur_txt):
            return True
        clear_buffers(page, http_log)
        sel.click(timeout=5000)
        page.wait_for_timeout(600)
        opts = page.locator(".el-select-dropdown:visible .el-select-dropdown__item")
        for i in range(opts.count()):
            t = opts.nth(i).inner_text().strip()
            if pat.search(t):
                opts.nth(i).scroll_into_view_if_needed()
                opts.nth(i).click(timeout=5000)
                wait_for_list_resp(page, http_log, expected_season=season_id, timeout_s=8.0)
                page.wait_for_timeout(500)
                return True
        page.keyboard.press("Escape")
    except Exception:
        pass
    return False


def jump_to_page(page, http_log: list, target_page: int, expected_type: int, season_id: int, allow_cached_p1=False):
    try:
        close_modals(page)
        inp = page.locator("input[type='number']").first
        cur_val = (inp.input_value(timeout=3500) or "").strip()
        if cur_val == str(target_page) and allow_cached_p1 and target_page == 1:
            clear_buffers(page, http_log)
            inp.click(timeout=3500)
            inp.fill("2")
            inp.press("Enter")
            wait_for_list_resp(page, http_log, expected_page=2, expected_type=expected_type, expected_season=season_id, timeout_s=6.0)
            page.wait_for_timeout(350)
        clear_buffers(page, http_log)
        inp.click(timeout=3500)
        inp.fill(str(target_page))
        inp.press("Enter")
        return wait_for_list_resp(page, http_log, expected_page=target_page, expected_type=expected_type, expected_season=season_id, timeout_s=9.0)
    except Exception as e:
        return None, f"ui_error:{e}"


def click_tab(page, http_log: list, tab_label: str, expected_type: int, season_id: int):
    try:
        close_modals(page)
        btn = page.locator("button.query-action").filter(has_text=tab_label).first
        pressed = btn.get_attribute("aria-pressed", timeout=3500)
        if pressed == "true":
            return jump_to_page(page, http_log, 1, expected_type=expected_type, season_id=season_id, allow_cached_p1=True)
        clear_buffers(page, http_log)
        btn.click(timeout=5000)
        return wait_for_list_resp(page, http_log, expected_page=1, expected_type=expected_type, expected_season=season_id, timeout_s=9.0)
    except Exception as e:
        return None, f"ui_error:{e}"


def add_records(store: dict, resp_data: dict, source_tag: str) -> int:
    if not resp_data:
        return 0
    added = 0
    for rec in (resp_data.get("records") or []):
        if not isinstance(rec, dict):
            continue
        r = rec.get("rank")
        sc = rec.get("bestRankingPoint")
        if r is None or sc is None or int(r) <= 0 or int(sc) <= 0:
            continue
        rk = int(r)
        entry = {
            "rank": rk,
            "score": int(sc),
            "hard": rec.get("hard") or "",
            "battleTime": rec.get("battleTime") or "",
            "tier": rec.get("tier"),
            "recordTime": rec.get("recordTime"),
            "source": source_tag,
        }
        if rk not in store or source_tag == "type1":
            store[rk] = entry
            added += 1
    return added


def save_checkpoint(out_path: Path, server_id: int, season_id: int, points: dict, type2_ranks: set, total_data: int, record_time, complete: bool):
    pts_sorted = [points[k] for k in sorted(points.keys())]
    payload = {
        "server": server_id,
        "season": season_id,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "complete": complete,
        "total_data": total_data,
        "record_time": record_time,
        "type2_ranks": sorted(type2_ranks),
        "point_count": len(pts_sorted),
        "points": pts_sorted,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def launch_stealth_browser(pw):
    launch_args = ["--disable-blink-features=AutomationControlled"]
    try:
        br = pw.chromium.launch(
            headless=False,
            channel="chrome",
            args=launch_args,
            ignore_default_args=["--enable-automation"],
        )
        print("[브라우저] PC 설치 실제 Chrome(channel=chrome, 자동화 플래그 제거) 실행됨", flush=True)
        return br
    except Exception as e:
        print(f"[브라우저] 실제 Chrome 실행 실패({e}) -> 내장 Chromium으로 대체", flush=True)
        return pw.chromium.launch(
            headless=False,
            args=launch_args,
            ignore_default_args=["--enable-automation"],
        )


def open_fresh_session(browser):
    ctx = browser.new_context(no_viewport=True)
    ctx.add_init_script(HOOK_JS)
    page = ctx.new_page()
    http_log = []

    def on_resp(resp):
        u = resp.url
        if "api.arona.icu/api/v2/rank/list" in u:
            entry = {"status": resp.status, "url": u.split("arona.icu")[-1], "body": ""}
            if resp.status != 200:
                try:
                    entry["body"] = resp.text()[:220]
                except Exception:
                    pass
            else:
                try:
                    txt = resp.text()
                    if '"crypt":true' not in txt and '"crypt": true' not in txt:
                        entry["body"] = txt[:220]
                except Exception:
                    pass
            http_log.append(entry)

    page.on("response", on_resp)
    page.goto("https://arona.icu/raidRank", wait_until="domcontentloaded", timeout=35000)
    return ctx, page, http_log


def pause_and_recover(session: dict, server_id: int, season_id: int, reason: str) -> str:
    print(
        f"\n[일시정지] srv_{server_id} S{season_id:03d} | 사유={reason}\n"
        f"  (현 세션 >=51p={session['quota_used']}회, 총요청={session['req_used']}회)",
        flush=True,
    )
    print("  선택: [n] VPN 변경 후 완전 빈 새 크롬 세션으로 재로그인(권장) | [s] 이 페이지 건너뛰기 | [Enter] 재개 | [q] 종료", flush=True)
    ans = input("  입력 (n / s / Enter / q): ").strip().lower()
    if ans == "q":
        return "abort"
    if ans == "s":
        return "skip_page"

    if ans == "n":
        input("  VPN 서버를 변경한 뒤 Enter를 누르면 쿠키·스토리지가 비워진 새 크롬 창을 엽니다...")
        try:
            session["ctx"].close()
        except Exception:
            pass
        ctx, page, http_log = open_fresh_session(session["browser"])
        session["ctx"] = ctx
        session["page"] = page
        session["http_log"] = http_log
        session["quota_used"] = 0
        session["req_used"] = 0
        input("  새 크롬 창에서 새 계정으로 로그인 완료 후 Enter를 누르세요...")
    else:
        page = session["page"]
        if "raidRank" not in (page.url or ""):
            page.goto("https://arona.icu/raidRank", wait_until="domcontentloaded", timeout=35000)
            page.wait_for_timeout(3000)

    page = session["page"]
    http_log = session["http_log"]
    close_modals(page)
    select_server(page, http_log, server_id)
    select_season(page, http_log, season_id)
    click_tab(page, http_log, "순위", expected_type=1, season_id=season_id)
    page.wait_for_timeout(1500)
    clear_buffers(page, http_log)
    return "resume"


def collect_season(session: dict, server_id: int, season_id: int, out_path: Path, delay_base: float, include_top500: bool, quota_limit: int) -> str:
    points = {}
    type2_ranks = set()
    total_data = 0
    record_time = None
    if out_path.is_file():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            total_data = int(old.get("total_data") or 0)
            record_time = old.get("record_time")
            for r in (old.get("type2_ranks") or []):
                type2_ranks.add(int(r))
            for pt in (old.get("points") or []):
                if isinstance(pt, dict) and pt.get("rank"):
                    points[int(pt["rank"])] = pt
        except Exception:
            pass

    page = session["page"]
    http_log = session["http_log"]
    if not select_server(page, http_log, server_id):
        print(f"  [실패] 서버 {server_id} 선택 불가")
        return "skip"
    if not select_season(page, http_log, season_id):
        print(f"  [스킵] srv_{server_id} S{season_id:03d} 드롭다운 항목 없음")
        return "skip"

    # 1) type=2 커트라인 전 페이지 수집
    if len(type2_ranks) < 25:
        d2, st2 = click_tab(page, http_log, "커트라인", expected_type=2, season_id=season_id)
        session["req_used"] += 1
        if st2.startswith("ip_banned:"):
            if pause_and_recover(session, server_id, season_id, st2) == "abort":
                return "abort"
            page, http_log = session["page"], session["http_log"]
            d2, _ = click_tab(page, http_log, "커트라인", expected_type=2, season_id=season_id)
        if d2:
            tot_p2 = int(d2.get("totalPages") or 1)
            add_records(points, d2, "type2")
            for rec in (d2.get("records") or []):
                if isinstance(rec, dict) and rec.get("rank"):
                    type2_ranks.add(int(rec["rank"]))
                    if record_time is None and rec.get("recordTime"):
                        record_time = rec["recordTime"]
            for p in range(2, min(tot_p2 + 1, 15)):
                time.sleep(max(1.5, delay_base * 0.75 + random.uniform(-0.4, 0.8)))
                dp, stp = jump_to_page(page, http_log, p, expected_type=2, season_id=season_id)
                session["req_used"] += 1
                if stp.startswith("ip_banned:"):
                    save_checkpoint(out_path, server_id, season_id, points, type2_ranks, total_data, record_time, complete=False)
                    if pause_and_recover(session, server_id, season_id, stp) == "abort":
                        return "abort"
                    page, http_log = session["page"], session["http_log"]
                    click_tab(page, http_log, "커트라인", expected_type=2, season_id=season_id)
                    dp, _ = jump_to_page(page, http_log, p, expected_type=2, season_id=season_id)
                if dp:
                    add_records(points, dp, "type2")
                    for rec in (dp.get("records") or []):
                        if isinstance(rec, dict) and rec.get("rank"):
                            type2_ranks.add(int(rec["rank"]))

    # 2) type=1 순위 탭 진입
    page, http_log = session["page"], session["http_log"]
    d1, st1 = click_tab(page, http_log, "순위", expected_type=1, season_id=season_id)
    session["req_used"] += 1
    if st1 == "login_required" or st1.startswith("ip_banned:") or d1 is None:
        if pause_and_recover(session, server_id, season_id, f"순위탭({st1})") == "abort":
            return "abort"
        page, http_log = session["page"], session["http_log"]
        d1, _ = click_tab(page, http_log, "순위", expected_type=1, season_id=season_id)
        if d1 is None:
            return "skip"

    tot_p1 = int(d1.get("totalPages") or 1)
    total_data = max(total_data, int(d1.get("totalData") or 0))
    add_records(points, d1, "type1")
    for rec in (d1.get("records") or []):
        if isinstance(rec, dict) and rec.get("recordTime"):
            record_time = rec["recordTime"]
            break

    existing_t1 = sorted(rk for rk, v in points.items() if v.get("source") == "type1")
    all_targets = build_adaptive_pages(server_id, tot_p1, include_top500=include_top500)
    todo_pages = [p for p in all_targets if not is_page_covered(existing_t1, server_id, p)]

    if not todo_pages:
        save_checkpoint(out_path, server_id, season_id, points, type2_ranks, total_data, record_time, complete=True)
        print(f"  -> 이미 충분한 포인트 확보됨 ({len(points)}점)", flush=True)
        return "ok"

    print(
        f"    미수집 {len(todo_pages)}p 진행 (기존 {len(points)}점 | 현 세션 >=51p={session['quota_used']}/{quota_limit})",
        flush=True,
    )

    idx = 0
    ok_cnt = 0
    fail_streak = 0
    failed_start_idx = None

    while idx < len(todo_pages):
        p = todo_pages[idx]

        if p >= 51 and quota_limit > 0 and session["quota_used"] >= quota_limit:
            save_checkpoint(out_path, server_id, season_id, points, type2_ranks, total_data, record_time, complete=False)
            act = pause_and_recover(session, server_id, season_id, f"예방적 한도 도달({session['quota_used']}회)")
            if act == "abort":
                return "abort"
            page, http_log = session["page"], session["http_log"]
            fail_streak = 0
            failed_start_idx = None
            continue

        time.sleep(max(1.8, delay_base + random.uniform(-0.7, 1.5)))
        dp, status = jump_to_page(page, http_log, p, expected_type=1, season_id=season_id)
        session["req_used"] += 1

        if dp is not None:
            add_records(points, dp, "type1")
            if p >= 51:
                session["quota_used"] += 1
            ok_cnt += 1
            fail_streak = 0
            failed_start_idx = None
            idx += 1
            if ok_cnt % 8 == 0 or idx == len(todo_pages):
                save_checkpoint(out_path, server_id, season_id, points, type2_ranks, total_data, record_time, complete=(idx == len(todo_pages)))
                print(
                    f"    [srv_{server_id} S{season_id:03d}] 진행 {idx}/{len(todo_pages)}p "
                    f"(누적 {len(points)}점, 세션 >=51p={session['quota_used']}/{quota_limit})",
                    flush=True,
                )
        else:
            # 차단/쿼터/로그인/API에러/1페이지 리셋은 상세 로그와 함께 즉시 일시정지
            immediate = (
                status == "login_required"
                or status.startswith("ip_banned:")
                or status.startswith("quota_exceeded:")
                or status.startswith("api_error:")
                or status.startswith("http_error:")
                or status.startswith("reset_to_p1")
            )
            if immediate:
                save_checkpoint(out_path, server_id, season_id, points, type2_ranks, total_data, record_time, complete=False)
                act = pause_and_recover(session, server_id, season_id, f"page={p} {status}")
                if act == "abort":
                    return "abort"
                if act == "skip_page":
                    idx += 1
                page, http_log = session["page"], session["http_log"]
                fail_streak = 0
                failed_start_idx = None
                continue

            if failed_start_idx is None:
                failed_start_idx = idx
            fail_streak += 1
            if fail_streak >= 3:
                save_checkpoint(out_path, server_id, season_id, points, type2_ranks, total_data, record_time, complete=False)
                act = pause_and_recover(session, server_id, season_id, f"page={p} {status}(3연속)")
                if act == "abort":
                    return "abort"
                if act == "skip_page":
                    idx += 1
                else:
                    idx = failed_start_idx
                page, http_log = session["page"], session["http_log"]
                fail_streak = 0
                failed_start_idx = None
            else:
                time.sleep(2.5)

    save_checkpoint(out_path, server_id, season_id, points, type2_ranks, total_data, record_time, complete=True)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servers", default="7,3", help="수집 서버 ID (7=KR, 3=JP)")
    ap.add_argument("--seasons", default="", help="특정 시즌만 지정 (예: 92,91)")
    ap.add_argument("--delay", type=float, default=3.2, help="페이지 점프 간 평균 지연(초)")
    ap.add_argument("--quota-limit", type=int, default=72, help="예방적 일시정지 기준(>=51p 횟수)")
    ap.add_argument("--include-top500", action="store_true", help="1~500위(<=50p) 15페이지도 함께 수집")
    ap.add_argument("--force", action="store_true", help="완료된 시즌도 다시 점검")
    args = ap.parse_args()

    servers = [int(x.strip()) for x in args.servers.split(",") if x.strip()]
    only_seasons = {int(x.strip()) for x in args.seasons.split(",") if x.strip()} if args.seasons else None

    done_list = []
    plan = []
    for srv in servers:
        for sid in discover_seasons(srv):
            if only_seasons and sid not in only_seasons:
                continue
            out_path = ARONA_TA_DIR / f"srv_{srv}" / f"S{sid:03d}" / "fine_curve.json"
            if out_path.is_file() and not args.force:
                try:
                    old = json.loads(out_path.read_text(encoding="utf-8"))
                    if old.get("complete") is True or (old.get("complete") is None and int(old.get("point_count") or 0) >= 700):
                        done_list.append((srv, sid, int(old.get("point_count") or 0)))
                        continue
                except Exception:
                    pass
            plan.append((srv, sid, out_path))

    print(f"=== 완료된 시즌: {len(done_list)}개 ===")
    for srv, sid, cnt in done_list:
        print(f"  [완료] srv_{srv} S{sid:03d} ({cnt}점)")

    if not plan:
        print("모든 대상 시즌 수집이 완료되었습니다.")
        return

    print(
        f"\n=== 남은 수집 계획 (밀집구간 전용 22~23p/시즌, 지연 ~{args.delay:.1f}s, "
        f"예방정지 {args.quota_limit}회): 총 {len(plan)}개 시즌 ==="
    )
    for srv, sid, p in plan:
        tag = "보충" if p.is_file() else "신규"
        print(f"  - srv_{srv} ({SERVER_LABELS[srv][0]}) S{sid:03d} [{tag}]")

    done = 0
    with sync_playwright() as pw:
        browser = launch_stealth_browser(pw)
        ctx, page, http_log = open_fresh_session(browser)
        session = {
            "browser": browser,
            "ctx": ctx,
            "page": page,
            "http_log": http_log,
            "quota_used": 0,
            "req_used": 0,
        }

        print("\n[안내] VPN 연결 확인 후, 열린 실제 Chrome 창에서 arona.icu에 로그인해 주세요.")
        input("로그인 완료 후 Enter를 누르면 수집을 시작합니다...")

        for i, (srv, sid, out_path) in enumerate(plan, 1):
            print(f"\n[{i}/{len(plan)}] srv_{srv} S{sid:03d} 수집 시작...", flush=True)
            t0 = time.time()
            st = collect_season(
                session, srv, sid, out_path,
                delay_base=args.delay,
                include_top500=args.include_top500,
                quota_limit=args.quota_limit,
            )
            if st == "abort":
                print("\n[중단] 현재까지 수집된 모든 체크포인트가 저장되었습니다.", flush=True)
                break
            if st == "ok":
                done += 1
                data = json.loads(out_path.read_text(encoding="utf-8"))
                dense_hi = 12000 if srv == 7 else 20000
                dense_cnt = sum(1 for pt in data["points"] if 1000 <= pt["rank"] <= dense_hi)
                print(
                    f"  -> 완료: {out_path.relative_to(ROOT)} "
                    f"(총 {data['point_count']}점, 1k~{dense_hi//1000}k 밀집구간 {dense_cnt}점, {time.time()-t0:.1f}s)",
                    flush=True,
                )
            time.sleep(random.uniform(5.0, 8.0))

        try:
            session["ctx"].close()
        except Exception:
            pass
        browser.close()

    print(f"\n=== 작업 종료: 이번 실행 {done}/{len(plan)}개 시즌 완료 ===")


if __name__ == "__main__":
    main()