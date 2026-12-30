from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb

ROOT = Path(__file__).resolve().parents[1]
PLANA_BASE = "https://d10ckrrtuobdz8.cloudfront.net/v2/"
OUT_DIR = ROOT / "data" / "plana_jp_lookup"


def decompress_br(data: bytes) -> bytes:
    for mod_name in ("brotli", "brotlicffi"):
        try:
            return __import__(mod_name).decompress(data)
        except ImportError:
            pass
    node = shutil.which("node")
    if node:
        p = subprocess.run(
            [
                node,
                "-e",
                "const z=require('zlib'),f=require('fs');process.stdout.write(z.brotliDecompressSync(f.readFileSync(0)));",
            ],
            input=data,
            capture_output=True,
            check=True,
        )
        return p.stdout
    raise RuntimeError("brotli 해제 도구가 필요합니다 (pip install brotli 또는 node 설치)")


def fetch_bytes(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.plana-stats.com/",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        ce = (resp.headers.get("Content-Encoding") or "").lower()
    if ce == "br":
        try:
            return decompress_br(raw)
        except RuntimeError:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                ctx = pw.request.new_context(extra_http_headers={"Referer": "https://www.plana-stats.com/"})
                body = ctx.get(url).body()
                ctx.dispose()
                return body
    if ce == "gzip":
        return gzip.decompress(raw)
    return raw


def load_manifest() -> Dict[str, Any]:
    url = PLANA_BASE + "manifest.json"
    try:
        raw = fetch_bytes(url, timeout=20)
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:
        cands = sorted(ROOT.glob("api_dumps/*plana*/raw/*manifest*.json"))
        if not cands:
            raise SystemExit(f"[오류] Plana manifest 로드 실패: {exc}")
        print(f"[경고] 온라인 manifest 실패({exc}) -> 로컬 폴백: {cands[-1].name}", flush=True)
        return json.loads(cands[-1].read_text(encoding="utf-8"))


def compress_rank_curve(
    scores: List[int],
    ranks: List[int],
    abs_tol: float = 0.5,
    rel_tol: float = 0.0005,
    min_tie_pin: int = 10,
) -> Tuple[List[int], List[int]]:
    n = len(scores)
    if n <= 2:
        return [int(s) for s in scores], [int(r) for r in ranks]

    # 1) 동점 구간 병합: (score, first_rank, last_rank)
    runs: List[Tuple[int, int, int]] = []
    i = 0
    while i < n:
        s = int(scores[i])
        rf = int(ranks[i])
        j = i
        while j + 1 < n and int(scores[j + 1]) == s:
            j += 1
        rl = int(ranks[j])
        runs.append((s, rf, rl))
        i = j + 1

    pts: List[Tuple[int, int]] = []
    pinned = set()
    for s, rf, rl in runs:
        if rl - rf >= min_tie_pin:
            pinned.add(len(pts))
            pts.append((s, rf))
            pinned.add(len(pts))
            pts.append((s, rl))
        elif rl > rf:
            pts.append((s, rf))
            pts.append((s, rl))
        else:
            pts.append((s, rf))
    pinned.add(0)
    pinned.add(len(pts) - 1)

    pinned_sorted = sorted(pinned)
    keep = set(pinned_sorted)

    def rdp_segment(lo: int, hi: int) -> None:
        if hi - lo <= 1:
            return
        s0, r0 = pts[lo]
        s1, r1 = pts[hi]
        ds = s1 - s0
        max_ratio = 0.0
        best_idx = -1
        for k in range(lo + 1, hi):
            sk, rk = pts[k]
            if ds == 0:
                pred_r = 0.5 * (r0 + r1)
            else:
                t = (sk - s0) / ds
                pred_r = r0 + t * (r1 - r0)
            err = abs(rk - pred_r)
            tol = max(abs_tol, rel_tol * rk)
            ratio = err / tol
            if ratio > max_ratio:
                max_ratio = ratio
                best_idx = k
        if max_ratio > 1.0 and best_idx != -1:
            keep.add(best_idx)
            rdp_segment(lo, best_idx)
            rdp_segment(best_idx, hi)

    for a, b in zip(pinned_sorted, pinned_sorted[1:]):
        rdp_segment(a, b)

    out_idx = sorted(keep)
    return [pts[idx][0] for idx in out_idx], [pts[idx][1] for idx in out_idx]


def verify_compression(
    raw_scores: List[int],
    raw_ranks: List[int],
    cs: List[int],
    cr: List[int],
) -> Tuple[int, float]:
    max_abs = 0
    max_rel = 0.0
    m = len(cs)
    for sc, r in zip(raw_scores, raw_ranks):
        lo, hi = 0, m - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cs[mid] > sc:
                lo = mid + 1
            else:
                hi = mid
        if cs[lo] == sc:
            rmin = cr[lo]
            k = lo
            while k + 1 < m and cs[k + 1] == sc:
                k += 1
            rmax = cr[k]
        elif lo == 0:
            rmin = rmax = cr[0]
        else:
            s_hi, r_hi = cs[lo - 1], cr[lo - 1]
            s_lo, r_lo = cs[lo], cr[lo]
            t = (s_hi - sc) / (s_hi - s_lo) if s_hi != s_lo else 0.0
            r_est = round(r_hi + t * (r_lo - r_hi))
            rmin = rmax = r_est
        err = 0 if (rmin <= r <= rmax) else min(abs(r - rmin), abs(r - rmax))
        if err > max_abs:
            max_abs = err
        rel = err / max(1, r)
        if rel > max_rel:
            max_rel = rel
    return max_abs, max_rel


def discover_local_seasons() -> List[Dict[str, Any]]:
    by_rk: Dict[str, Dict[str, Any]] = {}
    for p in sorted((ROOT / "data" / "seasons").glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        rk = doc.get("raid_key")
        if not rk:
            continue
        sched = doc.get("schedule") or {}
        by_rk[rk] = {
            "raid_key": rk,
            "mode": doc.get("mode") or rk.split("_")[0],
            "season_id": int(doc.get("season_id") or 0),
            "jp_season_id": doc.get("jp_season_id"),
            "jp_start": str(sched.get("jp_start") or "").replace("-", ""),
        }

    ps_path = ROOT / "arona_data" / "paired_summary.json"
    if ps_path.is_file():
        ps = json.loads(ps_path.read_text(encoding="utf-8"))
        rows = ps if isinstance(ps, list) else (ps.get("ta_pairs") or ps.get("pairs") or [])
        for row in rows:
            if not isinstance(row, dict):
                continue
            rk = row.get("raid_key")
            if not rk and row.get("kr_season"):
                rk = f"TA_{int(row['kr_season']):03d}"
            if rk in by_rk and not by_rk[rk].get("jp_season_id") and row.get("jp_season"):
                by_rk[rk]["jp_season_id"] = int(row["jp_season"])

    for meta in by_rk.values():
        if meta["mode"] == "GA" and not meta.get("jp_season_id"):
            meta["jp_season_id"] = meta["season_id"]

    return sorted(by_rk.values(), key=lambda x: (x["mode"], x["season_id"]))


def match_plana_entry(meta: Dict[str, Any], jp_dbs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    want_type = "Total Assault" if meta["mode"] == "TA" else "Grand Assault"
    cands = [x for x in jp_dbs if x.get("type") == want_type and x.get("db")]

    jp_sid = meta.get("jp_season_id")
    if jp_sid:
        s_tag = f"S{int(jp_sid)}"
        hit = next((x for x in cands if str(x.get("season", "")).upper() == s_tag), None)
        if hit:
            return hit

    jp_start = meta.get("jp_start") or ""
    if len(jp_start) == 8:
        hit = next((x for x in cands if str(x.get("date", "")) == jp_start), None)
        if hit:
            return hit
    return None


def extract_plana_lookup(db_url: str, max_gap_allow: int = 5) -> Dict[str, Any]:
    raw = fetch_bytes(db_url, timeout=35)
    tmp_path = Path(tempfile.mktemp(suffix=".duckdb"))
    tmp_path.write_bytes(raw)
    con = None
    try:
        con = duckdb.connect(str(tmp_path), read_only=True)
        rows = con.execute(
            "SELECT CAST(rank AS BIGINT), CAST(point AS BIGINT) FROM complete_runs "
            "WHERE rank IS NOT NULL AND point IS NOT NULL AND rank >= 1 AND point > 0 "
            "ORDER BY rank ASC, point DESC"
        ).fetchall()
    finally:
        if con is not None:
            con.close()
        tmp_path.unlink(missing_ok=True)

    if not rows:
        raise ValueError("complete_runs 비어 있음")

    kept_ranks: List[int] = []
    kept_scores: List[int] = []
    prev_r = 0
    prev_s: Optional[int] = None
    first_gap_info = None
    for r, s in rows:
        if r == prev_r:
            continue
        if prev_r > 0 and (r - prev_r) > max_gap_allow:
            first_gap_info = [int(prev_r), int(r)]
            break
        if prev_s is not None and s > prev_s:
            s = prev_s
        kept_ranks.append(int(r))
        kept_scores.append(int(s))
        prev_r = int(r)
        prev_s = int(s)

    if len(kept_ranks) < 10:
        raise ValueError(f"연속 구간 부족 ({len(kept_ranks)}행)")

    cs, cr = compress_rank_curve(kept_scores, kept_ranks, abs_tol=0.5, rel_tol=0.0005, min_tie_pin=10)
    max_abs, max_rel = verify_compression(kept_scores, kept_ranks, cs, cr)

    return {
        "source": "plana_stats",
        "total_db_rows": len(rows),
        "contiguous_rows": len(kept_ranks),
        "min_rank": int(kept_ranks[0]),
        "max_rank": int(kept_ranks[-1]),
        "max_score": int(kept_scores[0]),
        "min_score": int(kept_scores[-1]),
        "first_gap": first_gap_info,
        "n_points": len(cs),
        "max_abs_err": int(max_abs),
        "max_rel_err": round(max_rel, 6),
        "scores": cs,
        "ranks": cr,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Plana Stats JP DuckDB -> 초경량 일섭 순위 실측 조회 테이블(jp_rank_lookup) 생성")
    ap.add_argument("--raid-key", default="", help="특정 시즌만 실행 (예: TA_090,GA_037)")
    ap.add_argument("--force", action="store_true", help="이미 생성된 캐시 파일도 다시 다운로드")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    jp_dbs = (manifest.get("databases") or {}).get("JP") or []
    seasons = discover_local_seasons()

    if args.raid_key:
        wants = {x.strip() for x in args.raid_key.split(",") if x.strip()}
        seasons = [s for s in seasons if s["raid_key"] in wants]

    print(f"=== Plana Stats JP 실측 조회 테이블 생성 ({len(seasons)}개 시즌 대상) ===", flush=True)
    ok_cnt = 0
    for meta in seasons:
        rk = meta["raid_key"]
        out_p = OUT_DIR / f"{rk}.json"
        entry = match_plana_entry(meta, jp_dbs)
        if not entry:
            print(f"  [스킵] {rk:<7} | 매칭되는 Plana JP DB 없음 (jp_s={meta.get('jp_season_id')}, date={meta.get('jp_start')})")
            continue
        if out_p.is_file() and not args.force:
            doc = json.loads(out_p.read_text(encoding="utf-8"))
            kb = out_p.stat().st_size / 1024.0
            print(
                f"  [캐시] {rk:<7} <- JP {entry['season']:<4} | 1~{doc['max_rank']:>6,}위 | "
                f"{doc['n_points']:>4}점 ({kb:4.1f}KB) | 최대오차={doc['max_abs_err']}위"
            )
            ok_cnt += 1
            continue

        db_url = PLANA_BASE + str(entry["db"]).lstrip("/")
        try:
            payload = extract_plana_lookup(db_url)
            payload["raid_key"] = rk
            payload["jp_season"] = entry.get("season")
            payload["jp_date"] = entry.get("date")
            payload["db_path"] = entry.get("db")
            out_p.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            kb = out_p.stat().st_size / 1024.0
            gap_str = f"gap@{payload['first_gap'][0]}->{payload['first_gap'][1]}" if payload["first_gap"] else "no-gap"
            print(
                f"  [완료] {rk:<7} <- JP {entry['season']:<4} | 1~{payload['max_rank']:>6,}위 "
                f"(DB {payload['total_db_rows']:,}행, {gap_str}) | {payload['n_points']:>4}점 ({kb:4.1f}KB) | "
                f"최대오차={payload['max_abs_err']}위 ({payload['max_rel_err']*100:.3f}%)",
                flush=True,
            )
            ok_cnt += 1
        except Exception as exc:
            print(f"  [실패] {rk:<7} ({db_url}): {exc}", flush=True)

    print(f"\n총 {ok_cnt}/{len(seasons)}개 시즌 완료 -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()