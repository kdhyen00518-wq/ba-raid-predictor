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
from pathlib import Path
from typing import List

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: List[str], label: str) -> None:
    print(f"\n{label}", flush=True)
    print("  $", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"[오류] 단계 실패 (exit={proc.returncode}): {label}")


def detect_default_ga_season() -> int:
    idx_path = ROOT / "web_data" / "bundle_index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        ga_items = [r for r in idx.get("raids", []) if r.get("mode") == "GA"]
        for st in ("live", "upcoming"):
            cand = [r for r in ga_items if r.get("kr_status") == st]
            if cand:
                cand.sort(key=lambda x: int(x["season_id"]), reverse=True)
                return int(cand[0]["season_id"])
        if ga_items:
            return max(int(r["season_id"]) for r in ga_items)
    return 37


def detect_importer_cmd() -> List[str]:
    uls = ROOT / "scripts" / "update_live_season.py"
    if uls.is_file():
        txt = uls.read_text(encoding="utf-8")
        m = re.search(r"\[[^\]]*raid_excel_importer\.py[^\]]*\]", txt, re.S)
        if m:
            try:
                return eval(m.group(0), {"sys": sys})
            except Exception:
                pass
    return [sys.executable, "-X", "utf8", "scripts/raid_excel_importer.py", "raid_master_input.xlsx"]


def run_smoke_check(raid_key: str) -> None:
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(ROOT)))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            errs: List[str] = []
            page.on("pageerror", lambda e: errs.append(str(e)))
            page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle", timeout=20000)
            res = page.evaluate(r"""async (rk) => {
              const { RaidPredictionEngine } = await import('./raid_engine.js');
              const b = await (await fetch(`./web_data/raids/${rk}.json`)).json();
              const e = new RaidPredictionEngine(b);
              const cb = e.predictCutoffBand(12000, 0.8);
              const snaps = b.snapshots || [];
              const last = snaps.length ? snaps[snaps.length - 1] : null;
              return {
                status: b.raid?.kr_status,
                boss: b.raid?.boss_name,
                terrain: b.raid?.terrain,
                mode: e.calibrationSummary?.mode,
                nSnaps: snaps.length,
                lastAt: last?.captured_at || null,
                lastH: last?.hours_left ?? null,
                lastAnchors: (last?.anchors || []).map(a => `${a.live_rank}위:${Math.round(a.score).toLocaleString()}(${a.segment})`),
                opt: Math.round(cb.optimisticCutoff.score),
                exp: Math.round(cb.expectedCutoff.score),
                expSeg: cb.expectedCutoff.segment,
                safe: Math.round(cb.safeCutoff.score),
              };
            }""", raid_key)
            browser.close()
        print(f"\n[검증 완료] {raid_key} ({res['boss']} · {res['terrain']}) | 상태={res['status']} | 에러={len(errs)}건")
        print(f"  스냅샷: {res['nSnaps']}개 | 최신={res['lastAt']} (-{res['lastH']}h) | {res['lastAnchors']}")
        print(f"  12,000위 예측: 낙관 {res['opt']:,} / 기준 {res['exp']:,}({res['expSeg']}) / 안전 {res['safe']:,}")
        if errs:
            raise SystemExit(f"[오류] 브라우저 콘솔 에러 {len(errs)}건: {errs[:3]}")
    finally:
        httpd.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="대결전(GA) 원클릭 현상유지 파이프라인 (live 갱신 / 마감 정산 / 배포)")
    ap.add_argument("--season", type=int, default=None, help="대상 한섭 대결전 시즌 번호 (생략 시 live/upcoming 자동 선택)")
    ap.add_argument("--skip-fetch", action="store_true", help="arona.icu 수집 생략, 로컬 파일로만 변환·빌드")
    ap.add_argument("--fetch-kr-fine", action="store_true", help="마감 정산용 로그인 정밀곡선(type=1 18p) 수집")
    ap.add_argument("--no-smoke", action="store_true", help="브라우저 스모크 검증 생략")
    ap.add_argument("--push", action="store_true", help="빌드·검증 통과 후 변경된 데이터/번들을 자동 커밋·푸시")
    args = ap.parse_args()

    sid = args.season or detect_default_ga_season()
    raid_key = f"GA_{sid:03d}"
    print(f"=== 대결전 현상유지 시작: {raid_key} ===", flush=True)

    if not args.skip_fetch:
        fetch_cmd = [
            sys.executable, "-X", "utf8", "scripts/collect_arona_ga_fine_curves.py",
            "--targets", f"7:{sid}", "--force",
        ]
        if not args.fetch_kr_fine:
            fetch_cmd.append("--basic-only")
            run_step(fetch_cmd, f"[1/4] arona.icu {raid_key} 실시간 컷 수집 (비로그인 · 쿼터 0회)")
        else:
            run_step(fetch_cmd, f"[1/4] arona.icu {raid_key} 마감 정밀곡선 수집 (로그인 · 18p)")

    run_step(
        [sys.executable, "-X", "utf8", "scripts/arona_to_master.py", "--merge-xlsx", "--include-snapshots"],
        "[2/4] arona_data -> raid_master_input.xlsx 반영",
    )
    run_step(detect_importer_cmd(), "[3/4] raid_master_input.xlsx -> data/seasons/*.json 변환")
    run_step(
        [sys.executable, "-X", "utf8", "scripts/build_web_bundle.py", "--all"],
        "[4/4] web_data 전체 번들 재빌드",
    )

    if not args.no_smoke:
        run_smoke_check(raid_key)

    if args.push:
        run_step(
            [
                "git", "add",
                "web_data", "data", "raid_master_input.xlsx",
                "arona_data/paired_summary.json",
                "arona_data/GA/srv_7/season_list.json",
                f"arona_data/GA/srv_7/S{sid:03d}",
            ],
            "[배포 1/3] 변경 파일 스테이징",
        )
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(ROOT))
        if diff.returncode == 0:
            print("[배포] 변경된 파일이 없어 커밋을 생략합니다.", flush=True)
        else:
            run_step(
                ["git", "commit", "-m", f"chore(ga): update {raid_key} live snapshot"],
                "[배포 2/3] 커밋",
            )
            run_step(["git", "push", "origin", "main"], "[배포 3/3] GitHub Pages 푸시")

    print(f"\n[완료] {raid_key} 현상유지 작업이 끝났습니다.", flush=True)


if __name__ == "__main__":
    main()