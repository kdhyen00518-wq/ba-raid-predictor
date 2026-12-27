import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TA_DIR = ROOT / "arona_data" / "TA"

TZ_ARONA = timezone(timedelta(hours=8))
HARD_TO_SEG = {
    "LU": "Lunatic",
    "TM": "Torment",
    "IN": "Insane",
    "INS": "Insane",
    "EX": "Extreme",
    "HC": "Hardcore",
    "VH": "VeryHard",
    "HD": "Hard",
    "H": "Hard",
    "NM": "Normal",
    "N": "Normal",
}
SEG_ORDER = ["Lunatic", "Torment", "Insane", "Extreme", "Hardcore", "VeryHard", "Hard", "Normal"]


def parse_ts_ms(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return v * 1000.0 if v < 1e11 else v
    s = str(val).strip()
    if not s:
        return None
    try:
        v = float(s)
        return v * 1000.0 if v < 1e11 else v
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=TZ_ARONA).timestamp() * 1000.0
        except ValueError:
            continue
    return None


def parse_battle_time_sec(bt):
    if bt is None:
        return None
    if isinstance(bt, (int, float)):
        return float(bt)
    s = str(bt).strip()
    if not s:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        return float(s)
    except ValueError:
        return None


def norm_hard(h):
    return HARD_TO_SEG.get(str(h or "").strip().upper(), "")


def load_season_list(srv):
    p = TA_DIR / f"srv_{srv}" / "season_list.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("data") if isinstance(raw, dict) else raw
    out = {}
    for it in (items or []):
        if not isinstance(it, dict) or it.get("season") is None:
            continue
        sid = int(it["season"])
        m = it.get("map")
        map_key = m.get("key") if isinstance(m, dict) else str(m or "")
        out[sid] = {
            "season": sid,
            "bossId": it.get("bossId"),
            "boss": it.get("boss") or "",
            "map": map_key,
            "end_ms": parse_ts_ms(it.get("endTime")),
        }
    return out


def pchip_slopes(x, y):
    n = len(x)
    if n < 2:
        return np.zeros(n, dtype=float)
    h = np.diff(x)
    d = np.diff(y) / np.maximum(1e-9, h)
    m = np.zeros(n, dtype=float)
    if n == 2:
        m[0] = d[0]
        m[1] = d[0]
        return m
    for k in range(1, n - 1):
        if d[k - 1] * d[k] <= 0.0:
            m[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    # endpoint slopes (Fritsch-Carlson)
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / max(1e-9, h[0] + h[1])
    if m0 * d[0] <= 0.0:
        m0 = 0.0
    elif (d[0] * d[1] <= 0.0) and abs(m0) > 3.0 * abs(d[0]):
        m0 = 3.0 * d[0]
    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / max(1e-9, h[-1] + h[-2])
    if mn * d[-1] <= 0.0:
        mn = 0.0
    elif (d[-1] * d[-2] <= 0.0) and abs(mn) > 3.0 * abs(d[-1]):
        mn = 3.0 * d[-1]
    m[0] = m0
    m[-1] = mn
    return m


def eval_pchip(x, y, slopes, q):
    if q <= x[0]:
        return float(y[0])
    if q >= x[-1]:
        return float(y[-1])
    i = int(np.searchsorted(x, q)) - 1
    i = max(0, min(len(x) - 2, i))
    h = x[i + 1] - x[i]
    if h <= 1e-9:
        return float(y[i])
    t = (q - x[i]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return float(h00 * y[i] + h10 * h * slopes[i] + h01 * y[i + 1] + h11 * h * slopes[i + 1])


def load_fine_curve(srv, sid):
    p = TA_DIR / f"srv_{srv}" / f"S{sid:03d}" / "fine_curve.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    pts = [pt for pt in (d.get("points") or []) if pt.get("rank") and pt.get("score")]
    pts.sort(key=lambda x: int(x["rank"]))

    by_seg = {}
    time_score_by_seg = {}
    for pt in pts:
        seg = norm_hard(pt.get("hard"))
        if not seg:
            continue
        r = float(pt["rank"])
        sc = float(pt["score"])
        bt = parse_battle_time_sec(pt.get("battleTime"))
        by_seg.setdefault(seg, []).append((r, sc, bt))
        if bt is not None and 5.0 <= bt <= 3590.0:
            time_score_by_seg.setdefault(seg, []).append((bt, sc))

    # 세그먼트별 정확한 score = S0 - sps * battleTime 선형 계수 추정
    # (최소제곱 + 이상치 제거로 블루아카 공식의 정확한 sps, S0 복원)
    linear_formula = {}
    for seg, pairs in time_score_by_seg.items():
        if len(pairs) < 2:
            continue
        arr = np.array(pairs, dtype=float)
        t_vals, s_vals = arr[:, 0], arr[:, 1]
        if np.ptp(t_vals) < 1.0:
            continue
        # 중위수 기울기(Theil-Sen 형태)로 60:00 캡/클램프 이상치 완전 제거
        slopes = []
        n = len(t_vals)
        step = max(1, n // 40)
        for i in range(0, n, step):
            for j in range(i + 1, n, step):
                dt = t_vals[j] - t_vals[i]
                if abs(dt) >= 2.0:
                    slopes.append(-(s_vals[j] - s_vals[i]) / dt)
        if not slopes:
            continue
        sps = float(np.median(slopes))
        if sps <= 50.0:
            continue
        s0_cands = s_vals + sps * t_vals
        s0 = float(np.median(s0_cands))
        # 잔차 500pt 이하 인라이어로 최종 정밀화
        res = np.abs(s_vals - (s0 - sps * t_vals))
        inliers = res < 500.0
        if np.sum(inliers) >= 2 and np.ptp(t_vals[inliers]) >= 1.0:
            coef = np.polyfit(t_vals[inliers], s_vals[inliers], 1)
            sps = float(-coef[0])
            s0 = float(coef[1])
        linear_formula[seg] = (s0, sps)

    # 세그먼트별 rank <-> score 보간 구조 (동점 블록 보존!)
    seg_models = {}
    for seg, rows in by_seg.items():
        rows.sort(key=lambda x: x[0])
        ranks = np.array([x[0] for x in rows], dtype=float)
        scores = np.array([x[1] for x in rows], dtype=float)
        # 단조 보정 (ranks 오름차순 -> scores 비증가)
        for i in range(1, len(scores)):
            if scores[i] > scores[i - 1]:
                scores[i] = scores[i - 1]

        # 동일 점수 그룹을 묶어 (score_asc, rank_min, rank_max, rank_mid) 구성
        groups = {}
        for r, sc in zip(ranks, scores):
            if sc not in groups:
                groups[sc] = [r, r]
            else:
                groups[sc][0] = min(groups[sc][0], r)
                groups[sc][1] = max(groups[sc][1], r)
        sc_asc = np.array(sorted(groups.keys()), dtype=float)
        r_lo = np.array([groups[s][0] for s in sc_asc], dtype=float)
        r_hi = np.array([groups[s][1] for s in sc_asc], dtype=float)
        r_mid = 0.5 * (r_lo + r_hi)
        seg_models[seg] = {
            "ranks": ranks,
            "scores": scores,
            "sc_asc": sc_asc,
            "r_lo": r_lo,
            "r_hi": r_hi,
            "r_mid": r_mid,
            "r_top": float(ranks[0]),
            "r_bot": float(ranks[-1]),
        }

    return {
        "server": srv,
        "season": sid,
        "points": pts,
        "segs": seg_models,
        "formula": linear_formula,
    }


def eval_fine_rank_at_score(seg_model, score):
    """Fine curve에서 주어진 score의 (rank_mid, rank_min, rank_max) 반환."""
    sc_asc = seg_model["sc_asc"]
    if len(sc_asc) == 0:
        return None
    if score >= sc_asc[-1]:
        return float(seg_model["r_mid"][-1]), float(seg_model["r_lo"][-1]), float(seg_model["r_hi"][-1])
    if score <= sc_asc[0]:
        return float(seg_model["r_mid"][0]), float(seg_model["r_lo"][0]), float(seg_model["r_hi"][0])
    idx = int(np.searchsorted(sc_asc, score))
    if idx < len(sc_asc) and abs(sc_asc[idx] - score) < 1e-6:
        return float(seg_model["r_mid"][idx]), float(seg_model["r_lo"][idx]), float(seg_model["r_hi"][idx])
    # 인접 두 점수 사이 선형 보간 (높은 점수의 r_hi ~ 낮은 점수의 r_lo 연결)
    s0, s1 = sc_asc[idx - 1], sc_asc[idx]
    t = (score - s0) / max(1e-9, s1 - s0)
    r_val = seg_model["r_lo"][idx - 1] + t * (seg_model["r_hi"][idx] - seg_model["r_lo"][idx - 1])
    return float(r_val), float(r_val), float(r_val)


def eval_fine_score_at_rank(fc, target_rank):
    """KR fine_curve에서 target_rank의 (score, seg, tie_width) 반환."""
    pts = fc["points"]
    ranks = np.array([float(p["rank"]) for p in pts], dtype=float)
    scores = np.array([float(p["score"]) for p in pts], dtype=float)
    segs = [norm_hard(p.get("hard")) for p in pts]
    sc = float(np.interp(target_rank, ranks, scores))
    pos = int(np.searchsorted(ranks, target_rank))
    seg = segs[min(pos, len(segs) - 1)]
    # 같은 점수(±100pt 이내)에 걸쳐 있는 실측 등수 폭 계산
    near_r = ranks[np.abs(scores - sc) <= 100.0]
    tie_w = float(near_r[-1] - near_r[0]) if len(near_r) >= 2 else 0.0
    return sc, seg, tie_w


# =============================================================================
# 10초 버킷 표현 및 5가지 De-binning 복원기
# =============================================================================
def build_bin_structure(view, formula_by_seg, exact_12k=None):
    """
    score_distribute.json 한 시점(view)을 세그먼트별 10초 버킷 리스트로 변환.
    각 버킷: (s_lo, s_hi, s_rep, r_start, r_end, count, bt)
    """
    by_seg = {}
    for b in view:
        seg = norm_hard(b.get("hard"))
        bt = parse_battle_time_sec(b.get("battleTime"))
        sc = float(b.get("score") or 0)
        num = float(b.get("number") or 0)
        if not seg or sc <= 0 or num <= 0:
            continue
        by_seg.setdefault(seg, []).append((bt, sc, num))

    out = {}
    cum = 0.0
    for seg in SEG_ORDER:
        rows = by_seg.get(seg)
        if not rows:
            continue
        # 높은 점수(짧은 시간) 순 정렬
        rows.sort(key=lambda x: (x[0] if x[0] is not None else 1e9, -x[1]))

        # 같은 battleTime이 중복되면 합산
        merged = []
        for bt, sc, num in rows:
            if merged and bt is not None and merged[-1][0] == bt:
                old_bt, old_sc, old_num = merged[-1]
                w_sc = (old_sc * old_num + sc * num) / (old_num + num)
                merged[-1] = (old_bt, w_sc, old_num + num)
            else:
                merged.append((bt, sc, num))

        s0, sps = formula_by_seg.get(seg, (None, None))
        bins = []
        seg_start = cum + 1.0
        for idx, (bt, sc_rep, num) in enumerate(merged):
            r_start = cum
            r_end = cum + num
            if s0 is not None and sps is not None and bt is not None:
                # 검증된 (bt-10, bt] 규칙 -> 점수 [S(bt), S(bt-10)]
                s_lo = s0 - sps * bt
                s_hi = s0 - sps * max(0.0, bt - 10.0)
                # 혹시 s_rep가 계산된 구간 밖이면 안전하게 확장
                if sc_rep < s_lo:
                    s_lo = sc_rep
                if sc_rep > s_hi:
                    s_hi = sc_rep
            else:
                # 공식이 없으면 인접 버킷 대표점 중간값으로 경계 근사
                if idx == 0:
                    half = 0.5 * (sc_rep - merged[1][1]) if len(merged) > 1 else 7200.0
                    s_hi = sc_rep + max(1000.0, half)
                else:
                    s_hi = 0.5 * (merged[idx - 1][1] + sc_rep)
                if idx == len(merged) - 1:
                    half = 0.5 * (merged[idx - 1][1] - sc_rep) if idx > 0 else 7200.0
                    s_lo = sc_rep - max(1000.0, half)
                else:
                    s_lo = 0.5 * (sc_rep + merged[idx + 1][1])
            bins.append({
                "bt": bt,
                "s_lo": float(s_lo),
                "s_hi": float(s_hi),
                "s_rep": float(sc_rep),
                "r_start": float(r_start),
                "r_end": float(r_end),
                "num": float(num),
            })
            cum += num

        # 인접 버킷 간 s_lo / s_hi 역전 방지 및 연속 경계 정리
        for i in range(len(bins) - 1):
            if bins[i]["s_lo"] < bins[i + 1]["s_hi"]:
                mid = 0.5 * (bins[i]["s_lo"] + bins[i + 1]["s_hi"])
                bins[i]["s_lo"] = mid
                bins[i + 1]["s_hi"] = mid

        # 1) M0용 대표점 배열 (점수 오름차순)
        m0_pts = [(b["s_rep"], max(1.0, b["r_start"] + 0.5 * b["num"])) for b in bins]
        if seg_start <= 1.5 and m0_pts[0][1] > 1.5:
            m0_pts.insert(0, (m0_pts[0][0] + 4000.0, 1.0))
        if exact_12k is not None and exact_12k > 0:
            sc_hi_seg = bins[0]["s_hi"]
            sc_lo_seg = bins[-1]["s_lo"]
            if (sc_lo_seg - 150000.0) <= exact_12k <= (sc_hi_seg + 150000.0) and seg_start <= 12000.0:
                cleaned = [p for p in m0_pts if (p[0] > exact_12k and p[1] < 12000.0) or (p[0] < exact_12k and p[1] > 12000.0)]
                cleaned.append((float(exact_12k), 12000.0))
                m0_pts = cleaned
        m0_pts.sort(key=lambda x: x[0])
        m0_s = np.array([p[0] for p in m0_pts], dtype=float)
        m0_r = np.array([p[1] for p in m0_pts], dtype=float)
        for i in range(len(m0_r) - 2, -1, -1):
            if m0_r[i] < m0_r[i + 1]:
                m0_r[i] = m0_r[i + 1]

        # 2) 정밀 경계 노드 (s_edge 오름차순, cumulative rank 비증가)
        # bins는 높은 점수 -> 낮은 점수 순이므로 역순 순회하면 s_lo -> s_hi 오름차순
        edge_map = {}
        for b in bins:
            edge_map[b["s_hi"]] = min(edge_map.get(b["s_hi"], 1e12), max(1.0, b["r_start"]))
            edge_map[b["s_lo"]] = max(edge_map.get(b["s_lo"], 0.0), max(1.0, b["r_end"]))
        if exact_12k is not None and exact_12k > 0 and seg_start <= 12000.0 <= cum + 3000.0:
            if bins[-1]["s_lo"] - 100000.0 <= exact_12k <= bins[0]["s_hi"] + 100000.0:
                edge_map[float(exact_12k)] = 12000.0

        e_s = np.array(sorted(edge_map.keys()), dtype=float)
        e_r = np.array([edge_map[s] for s in e_s], dtype=float)
        # 단조 보정 (점수 증가 시 등수 감소)
        for i in range(len(e_r) - 2, -1, -1):
            if e_r[i] < e_r[i + 1]:
                e_r[i] = e_r[i + 1]
        # PCHIP은 x 엄격 증가 필요 (이미 unique sorted)
        e_slopes = pchip_slopes(e_s, e_r)

        out[seg] = {
            "bins": bins,
            "m0_s": m0_s,
            "m0_r": m0_r,
            "e_s": e_s,
            "e_r": e_r,
            "e_slopes": e_slopes,
            "r_top": float(seg_start),
            "r_bot": float(cum),
            "exact_12k": exact_12k if (exact_12k and seg_start <= 12000.0 <= cum + 3000.0) else None,
        }
    return out


def estimate_live_shift_dt(seg_bins, jp_seg_model, sps, dt_grid=None):
    """
    한섭 현재 10초 버킷 누적 경계(e_s, e_r)에 일섭 fine_curve를 가장 잘 맞추는
    시간 시프트 delta_t (초, 양수 = 한섭이 일섭보다 빠름 -> 점수 높음) 추정.
    """
    if jp_seg_model is None or sps is None or sps <= 0:
        return 0.0
    bins = seg_bins["bins"]
    if len(bins) < 2:
        return 0.0
    if dt_grid is None:
        dt_grid = np.linspace(-12.0, 12.0, 49)  # 0.5초 간격

    r_top = seg_bins["r_top"]
    r_bot = seg_bins["r_bot"]
    if r_bot - r_top < 30.0:
        return 0.0

    # 각 버킷의 KR 정규화 누적 비율과 s_lo 경계
    edges_s = np.array([b["s_lo"] for b in bins], dtype=float)
    kr_cdf = np.array([(b["r_end"] - r_top) / max(1.0, r_bot - r_top) for b in bins], dtype=float)
    # 12k 앵커가 있으면 추가
    if seg_bins.get("exact_12k") is not None and r_top < 12000.0 < r_bot:
        edges_s = np.append(edges_s, seg_bins["exact_12k"])
        kr_cdf = np.append(kr_cdf, (12000.0 - r_top) / max(1.0, r_bot - r_top))

    # JP 전체 범위
    jp_top = jp_seg_model["r_top"]
    jp_bot = jp_seg_model["r_bot"]
    if jp_bot - jp_top < 30.0:
        return 0.0

    best_dt = 0.0
    best_loss = float("inf")
    for dt in dt_grid:
        ds = dt * sps
        # KR 점수 S는 일섭 점수 (S - ds)에 대응
        jp_r_at_hi = eval_fine_rank_at_score(jp_seg_model, bins[0]["s_hi"] - ds)[0]
        jp_r_at_lo = eval_fine_rank_at_score(jp_seg_model, bins[-1]["s_lo"] - ds)[0]
        denom = max(10.0, jp_r_at_lo - jp_r_at_hi)
        jp_cdfs = []
        for s_edge in edges_s:
            jr = eval_fine_rank_at_score(jp_seg_model, s_edge - ds)[0]
            jp_cdfs.append(min(1.0, max(0.0, (jr - jp_r_at_hi) / denom)))
        jp_cdfs = np.array(jp_cdfs, dtype=float)
        # CDF L2 오차 + 약한 0-시프트 사전 규제(과적합 방지)
        mse = float(np.mean((jp_cdfs - kr_cdf) ** 2))
        reg = 0.00015 * (dt ** 2)
        loss = mse + reg
        if loss < best_loss:
            best_loss = loss
            best_dt = float(dt)
    return best_dt


def eval_debinned_rank(seg_bins, score, method="M0", jp_seg_model=None, shift_ds=0.0, jp_blend=0.88):
    """
    주어진 세그먼트 버킷 구조에서 score의 실시간 등수(r_live)와 잔여 양자화 sigma_bin 반환.
    """
    if method == "M0":
        r = float(np.interp(score, seg_bins["m0_s"], seg_bins["m0_r"]))
        return max(1.0, r), 0.15

    e_s = seg_bins["e_s"]
    e_r = seg_bins["e_r"]
    if score >= e_s[-1]:
        return max(1.0, float(e_r[-1])), 0.15
    if score <= e_s[0]:
        return max(1.0, float(e_r[0])), 0.25

    if method == "M1":
        r = float(np.interp(score, e_s, e_r))
        return max(1.0, r), 0.12

    if method == "M2":
        r = eval_pchip(e_s, e_r, seg_bins["e_slopes"], score)
        return max(1.0, r), 0.10

    # M3 / M4: 정밀 경계 구간 [s_lo, s_hi] 내부를 일섭 fine_curve 밀도 형상으로 분배
    idx = int(np.searchsorted(e_s, score))
    if idx <= 0:
        return max(1.0, float(e_r[0])), 0.10
    if idx >= len(e_s):
        return max(1.0, float(e_r[-1])), 0.10

    s_lo, s_hi = float(e_s[idx - 1]), float(e_s[idx])
    r_hi_score = float(e_r[idx])      # 높은 점수 쪽 누적 등수 (작은 숫자)
    r_lo_score = float(e_r[idx - 1])  # 낮은 점수 쪽 누적 등수 (큰 숫자)
    if r_lo_score <= r_hi_score + 0.5 or s_hi <= s_lo + 1e-6:
        return max(1.0, 0.5 * (r_hi_score + r_lo_score)), 0.03

    # 선형 비율 u_lin: score=s_hi -> 0, score=s_lo -> 1
    u_lin = (s_hi - score) / (s_hi - s_lo)
    if jp_seg_model is None:
        return max(1.0, r_hi_score + u_lin * (r_lo_score - r_hi_score)), 0.12

    jr_top = eval_fine_rank_at_score(jp_seg_model, s_hi - shift_ds)[0]
    jr_bot = eval_fine_rank_at_score(jp_seg_model, s_lo - shift_ds)[0]
    jr_cur, jr_lo, jr_hi = eval_fine_rank_at_score(jp_seg_model, score - shift_ds)

    if jr_bot > jr_top + 5.0:
        u_jp = (jr_cur - jr_top) / (jr_bot - jr_top)
        u_jp = min(1.0, max(0.0, u_jp))
        u_mix = jp_blend * u_jp + (1.0 - jp_blend) * u_lin
        # JP에서 동점 벽(jr_hi - jr_lo)이 크면 잔여 불확실성 반영
        tie_frac = max(0.0, (jr_hi - jr_lo) / (jr_bot - jr_top))
        r_pred = r_hi_score + u_mix * (r_lo_score - r_hi_score)
        r_span_hi = r_hi_score + min(1.0, u_mix + 0.5 * tie_frac) * (r_lo_score - r_hi_score)
        r_span_lo = r_hi_score + max(0.0, u_mix - 0.5 * tie_frac) * (r_lo_score - r_hi_score)
        sig_bin = max(0.03, (math.log(max(1.0, r_span_hi)) - math.log(max(1.0, r_span_lo))) / math.sqrt(12.0))
        return max(1.0, r_pred), sig_bin

    r_pred = r_hi_score + u_lin * (r_lo_score - r_hi_score)
    sig_bin = (math.log(max(1.0, r_lo_score)) - math.log(max(1.0, r_hi_score))) / math.sqrt(12.0)
    return max(1.0, r_pred), sig_bin


def solve_cutoff_score(seg_bins, target_live_rank, method="M0", jp_seg_model=None, shift_ds=0.0):
    e_s = seg_bins["e_s"]
    lo_s, hi_s = float(e_s[0]), float(e_s[-1])
    r_at_hi, _ = eval_debinned_rank(seg_bins, hi_s, method, jp_seg_model, shift_ds)
    r_at_lo, _ = eval_debinned_rank(seg_bins, lo_s, method, jp_seg_model, shift_ds)
    if target_live_rank <= r_at_hi:
        return hi_s
    if target_live_rank >= r_at_lo:
        return lo_s
    lo, hi = lo_s, hi_s
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        rm, _ = eval_debinned_rank(seg_bins, mid, method, jp_seg_model, shift_ds)
        if rm > target_live_rank:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =============================================================================
# 메인 실행: 매칭 확인 + Part 1 (정적 -0h De-binning) + Part 2 (실시간 -72h~-1h LOOCV)
# =============================================================================
def main():
    kr_meta = load_season_list(7)
    jp_meta = load_season_list(3)

    # KR S082..S089 <-> JP 자동 매칭 (bossId + map 기준, 근접 시즌 우선)
    pairs = []
    for kr_sid in range(82, 90):
        km = kr_meta.get(kr_sid, {})
        kr_fc = load_fine_curve(7, kr_sid)
        best_jp = None
        for jp_sid in sorted(jp_meta.keys()):
            jm = jp_meta[jp_sid]
            if jm.get("bossId") == km.get("bossId") and jm.get("map") == km.get("map"):
                if abs((jp_sid - kr_sid) - 3) <= 2:
                    if (TA_DIR / "srv_3" / f"S{jp_sid:03d}" / "fine_curve.json").is_file():
                        best_jp = jp_sid
                        break
        if best_jp is None:
            cand = kr_sid + 3
            if (TA_DIR / "srv_3" / f"S{cand:03d}" / "fine_curve.json").is_file():
                best_jp = cand
        jp_fc = load_fine_curve(3, best_jp) if best_jp is not None else None
        pairs.append((kr_sid, best_jp, km, kr_fc, jp_fc))

    print("=== [1] KR <-> JP 매칭 & 밀집 구간(3.5k~8k) 동점 벽 진단 ===")
    for kr_sid, jp_sid, km, kr_fc, jp_fc in pairs:
        boss = km.get("boss", "?")
        sc5, seg5, tw5 = eval_fine_score_at_rank(kr_fc, 5000)
        sc35, _, tw35 = eval_fine_score_at_rank(kr_fc, 3500)
        sc8, _, tw8 = eval_fine_score_at_rank(kr_fc, 8000)
        jp_sps = jp_fc["formula"].get(seg5, (0, 0))[1] if jp_fc else 0
        print(
            f"  KR S{kr_sid:03d} ({boss:<6}) <-> JP S{jp_sid:03d} | 5k={seg5:<7} {sc5:>10,.0f} "
            f"(3.5k~8k 차={sc35-sc8:>7,.0f}pt, 동점폭 3.5k/5k/8k={tw35:4.0f}/{tw5:4.0f}/{tw8:4.0f}위, JP sps={jp_sps:.0f})"
        )

    # 각 시즌 score_distribute.json & rank_cutoffs.json 로드
    season_data = {}
    for kr_sid, jp_sid, km, kr_fc, jp_fc in pairs:
        sdir = TA_DIR / "srv_7" / f"S{kr_sid:03d}"
        sd = json.loads((sdir / "score_distribute.json").read_text(encoding="utf-8"))
        rc_p = sdir / "rank_cutoffs.json"
        rc_t, rc_12k = [], []
        if rc_p.is_file():
            rc = json.loads(rc_p.read_text(encoding="utf-8"))
            for t, v in zip(rc.get("time") or [], (rc.get("data") or {}).get("12000") or []):
                if v is not None and float(v) > 0:
                    tm = parse_ts_ms(t)
                    if tm is not None:
                        rc_t.append(tm)
                        rc_12k.append(float(v))
        rc_t = np.array(rc_t, dtype=float)
        rc_12k = np.array(rc_12k, dtype=float)

        rt_list = sd.get("recordTime") or []
        views = sd.get("scoreDistributeViews") or []
        end_ms = km.get("end_ms")
        if end_ms is None:
            end_ms = max(parse_ts_ms(rt) for rt in rt_list if parse_ts_ms(rt) is not None)

        # 공식은 미래 누수 방지를 위해 JP fine_curve에서 추출한 것만 사용!
        jp_formula = jp_fc["formula"] if jp_fc else {}
        snaps = []
        for rt, v in zip(rt_list, views):
            if not v:
                continue
            rt_ms = parse_ts_ms(rt)
            if rt_ms is None:
                continue
            h_left = (end_ms - rt_ms) / 3600000.0
            ex12 = None
            if len(rc_t) > 0:
                j = int(np.argmin(np.abs(rc_t - rt_ms)))
                if abs(rc_t[j] - rt_ms) <= 2.0 * 3600000.0:
                    ex12 = float(rc_12k[j])
            bstruct = build_bin_structure(v, jp_formula, exact_12k=ex12)
            snaps.append({"h_left": h_left, "rt_ms": rt_ms, "bins": bstruct, "ex12": ex12})
        snaps.sort(key=lambda x: x["h_left"])
        season_data[kr_sid] = {
            "kr_fc": kr_fc,
            "jp_fc": jp_fc,
            "jp_formula": jp_formula,
            "snaps": snaps,
            "boss": km.get("boss", "?"),
        }

    # -------------------------------------------------------------------------
    # [PART 1] 정적 De-binning 단독 검증 (-0h 최종 10초 히스토그램 -> KR fine_curve 복원)
    # -------------------------------------------------------------------------
    TEST_RANKS = [1000, 2000, 3500, 5000, 6500, 8000, 10000, 12000]
    METHODS = ["M0", "M1", "M2", "M3", "M4"]
    static_stats = {m: {r: [] for r in TEST_RANKS} for m in METHODS}
    dt_logs = []

    for kr_sid in range(82, 90):
        sd = season_data[kr_sid]
        # 가장 마감에 가까운 최종 스냅샷 (h_left 최소)
        sn_last = min(sd["snaps"], key=lambda x: abs(x["h_left"]))
        kr_fc = sd["kr_fc"]
        jp_fc = sd["jp_fc"]

        # 세그먼트별 M4 시프트 계산
        dt_by_seg = {}
        for seg, sb in sn_last["bins"].items():
            jp_seg = jp_fc["segs"].get(seg) if jp_fc else None
            sps = sd["jp_formula"].get(seg, (None, None))[1]
            dt_by_seg[seg] = estimate_live_shift_dt(sb, jp_seg, sps)
        dt_logs.append((kr_sid, sd["boss"], {k: round(v, 1) for k, v in dt_by_seg.items() if k in ("Lunatic", "Torment", "Insane")}))

        for r in TEST_RANKS:
            sc_true, seg_true, tie_w = eval_fine_score_at_rank(kr_fc, r)
            sb = sn_last["bins"].get(seg_true)
            if sb is None:
                continue
            jp_seg = jp_fc["segs"].get(seg_true) if jp_fc else None
            sps = sd["jp_formula"].get(seg_true, (None, 1440.0))[1] or 1440.0
            ds_m4 = dt_by_seg.get(seg_true, 0.0) * sps

            for m in METHODS:
                ds = ds_m4 if m == "M4" else 0.0
                r_pred, _ = eval_debinned_rank(sb, sc_true, method=m, jp_seg_model=jp_seg, shift_ds=ds)
                sc_pred = solve_cutoff_score(sb, r, method=m, jp_seg_model=jp_seg, shift_ds=ds)
                # 동점 블록 내부라면 실제 가능한 등수 구간과의 최소 오차도 함께 기록
                r_mid_t, r_lo_t, r_hi_t = eval_fine_rank_at_score(kr_fc["segs"][seg_true], sc_true)
                raw_pct = abs(r_pred - r) / r * 100.0
                # 동점 범위 [r_lo_t, r_hi_t] 밖으로 벗어난 순수 오차
                if r_lo_t <= r_pred <= r_hi_t:
                    eff_pct = 0.0
                else:
                    eff_pct = min(abs(r_pred - r_lo_t), abs(r_pred - r_hi_t)) / r * 100.0
                sec_err = abs(sc_pred - sc_true) / sps
                static_stats[m][r].append((raw_pct, eff_pct, sec_err))

    print("\n=== [2] M4 실시간 10초 버킷 정렬로 추정된 KR vs JP 시간 시프트 Δt (양수=KR이 더 빠름) ===")
    for sid, boss, dtm in dt_logs:
        print(f"  S{sid:03d} ({boss:<6}): {dtm}")

    print("\n=== [3] PART 1: 최종 시점(-0h) 순수 De-binning 복원 정밀도 (전 8시즌 평균) ===")
    print("  표기: 등수오차% (동점허용%) / 컷시간오차(초)")
    hdr = f"  {'Rank':>5} | {'M0 기존선형':^22} | {'M1 정밀경계선형':^22} | {'M2 PCHIP곡률':^22} | {'M3 JP형상(Δt=0)':^22} | {'M4 JP형상+Δt정렬':^22}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in TEST_RANKS:
        cols = []
        for m in METHODS:
            arr = static_stats[m][r]
            rp = sum(x[0] for x in arr) / len(arr)
            ep = sum(x[1] for x in arr) / len(arr)
            se = sum(x[2] for x in arr) / len(arr)
            cols.append(f"{rp:4.1f}%({ep:4.1f}%) / {se:4.2f}s")
        print(f"  {r:5d} | {cols[0]:^22} | {cols[1]:^22} | {cols[2]:^22} | {cols[3]:^22} | {cols[4]:^22}")

    # 밀집 구간 (3500~8000) 평균 요약
    print("  " + "-" * (len(hdr) - 2))
    dense_ranks = [3500, 5000, 6500, 8000]
    cols = []
    for m in METHODS:
        all_d = [x for r in dense_ranks for x in static_stats[m][r]]
        rp = sum(x[0] for x in all_d) / len(all_d)
        ep = sum(x[1] for x in all_d) / len(all_d)
        se = sum(x[2] for x in all_d) / len(all_d)
        cols.append(f"{rp:4.1f}%({ep:4.1f}%) / {se:4.2f}s")
    print(f"  {'밀집평균':>4} | {cols[0]:^22} | {cols[1]:^22} | {cols[2]:^22} | {cols[3]:^22} | {cols[4]:^22}")

    # -------------------------------------------------------------------------
    # [PART 2] 실시간 예측 백테스트 (-72h, -48h, -24h, -1h | LOOCV, 순수 De-binned CDF + 성장곡선)
    # -------------------------------------------------------------------------
    print("\n=== [4] PART 2: 실시간 예측 백테스트 (-72h / -48h / -24h / -1h, LOOCV 8시즌, 정답=KR fine_curve) ===")
    print("  * 성장곡선 학습(R_GRID=24점, bw=0.22) + 각 방식별 De-binned live_rank 투영 비교")
    LIVE_HOURS = [72.0, 48.0, 24.0, 1.0]
    LIVE_RANKS = [375, 1000, 2000, 3500, 5000, 6500, 8000, 10000, 12000]
    R_GRID_TRAIN = [25, 50, 100, 180, 300, 500, 800, 1200, 2000, 3000, 4000, 5000, 6500, 8000, 10000, 12000]
    CMP_METHODS = ["M0", "M2", "M3", "M4"]

    def pick_snap(snaps, th, max_diff=6.0):
        cands = [s for s in snaps if s["h_left"] >= 0.0]
        if not cands:
            return None
        b = min(cands, key=lambda x: abs(x["h_left"] - th))
        return b if abs(b["h_left"] - th) <= max_diff else None

    # 각 (sid, th, method)별 live_rank 및 shift 캐시
    live_stats = {m: {th: {r: [] for r in LIVE_RANKS} for th in LIVE_HOURS} for m in CMP_METHODS}

    for th in LIVE_HOURS:
        # 미리 각 시즌별 th 스냅샷과 M4 시프트 계산
        snap_by_sid = {}
        dt_cache = {}
        for sid in range(82, 90):
            sn = pick_snap(season_data[sid]["snaps"], th, max_diff=6.0)
            if sn is None:
                continue
            snap_by_sid[sid] = sn
            jp_fc = season_data[sid]["jp_fc"]
            dt_cache[sid] = {}
            for seg, sb in sn["bins"].items():
                jp_seg = jp_fc["segs"].get(seg) if jp_fc else None
                sps = season_data[sid]["jp_formula"].get(seg, (None, None))[1]
                dt_cache[sid][seg] = estimate_live_shift_dt(sb, jp_seg, sps)

        for m in CMP_METHODS:
            # 시즌별 학습 표본 추출: (log_r_live, log(r_final/r_live), q_w)
            samples_by_sid = {}
            for sid, sn in snap_by_sid.items():
                kr_fc = season_data[sid]["kr_fc"]
                jp_fc = season_data[sid]["jp_fc"]
                rows = []
                for r0 in R_GRID_TRAIN:
                    # r0가 속한 세그먼트 찾기
                    chosen_seg, sb = None, None
                    for seg_name in SEG_ORDER:
                        cand = sn["bins"].get(seg_name)
                        if cand and cand["r_top"] <= r0 <= cand["r_bot"] * 1.02:
                            chosen_seg, sb = seg_name, cand
                            break
                    if sb is None or chosen_seg not in kr_fc["segs"]:
                        continue
                    jp_seg = jp_fc["segs"].get(chosen_seg) if jp_fc else None
                    sps = season_data[sid]["jp_formula"].get(chosen_seg, (None, 1440.0))[1] or 1440.0
                    ds = dt_cache[sid].get(chosen_seg, 0.0) * sps if m == "M4" else 0.0
                    sc0 = solve_cutoff_score(sb, r0, method=m, jp_seg_model=jp_seg, shift_ds=ds)
                    r_live_chk, sig_b = eval_debinned_rank(sb, sc0, method=m, jp_seg_model=jp_seg, shift_ds=ds)
                    r_fin, _, _ = eval_fine_rank_at_score(kr_fc["segs"][chosen_seg], sc0)
                    if r_fin < 1.0:
                        continue
                    g = math.log(r_fin) - math.log(max(1.0, r_live_chk))
                    q_w = 1.0 / (1.0 + (sig_b / 0.14) ** 2)
                    rows.append((math.log(max(1.0, r_live_chk)), g, q_w))
                samples_by_sid[sid] = rows

            # LOOCV 평가
            for target_sid, sn in snap_by_sid.items():
                train_rows = [row for s_id, rlist in samples_by_sid.items() if s_id != target_sid for row in rlist]
                if not train_rows:
                    continue
                xs = np.array([r[0] for r in train_rows], dtype=float)
                gs = np.array([r[1] for r in train_rows], dtype=float)
                qws = np.array([r[2] for r in train_rows], dtype=float)

                kr_fc = season_data[target_sid]["kr_fc"]
                jp_fc = season_data[target_sid]["jp_fc"]

                for r_true in LIVE_RANKS:
                    sc_true, seg_true, _ = eval_fine_score_at_rank(kr_fc, r_true)
                    sb = sn["bins"].get(seg_true)
                    if sb is None or seg_true not in kr_fc["segs"]:
                        continue
                    jp_seg = jp_fc["segs"].get(seg_true) if jp_fc else None
                    sps = season_data[target_sid]["jp_formula"].get(seg_true, (None, 1440.0))[1] or 1440.0
                    ds = dt_cache[target_sid].get(seg_true, 0.0) * sps if m == "M4" else 0.0

                    r_live, sig_b = eval_debinned_rank(sb, sc_true, method=m, jp_seg_model=jp_seg, shift_ds=ds)
                    lr_live = math.log(max(1.0, r_live))
                    bw = 0.22 if r_live >= 2500.0 else 0.35
                    ws = qws * np.exp(-0.5 * ((xs - lr_live) / bw) ** 2)
                    wsum = float(np.sum(ws))
                    wn = ws / wsum if wsum > 1e-9 else qws / max(1e-9, float(np.sum(qws)))
                    mu_g = float(np.sum(wn * gs))
                    var_g = float(np.sum(wn * (gs - mu_g) ** 2)) + 0.035 ** 2
                    mu_fin = max(0.0, lr_live + mu_g)
                    sig_fin = math.sqrt(var_g + sig_b * sig_b)
                    r_pred = math.exp(mu_fin)

                    _, r_lo_t, r_hi_t = eval_fine_rank_at_score(kr_fc["segs"][seg_true], sc_true)
                    raw_pct = abs(r_pred - r_true) / r_true * 100.0
                    eff_pct = 0.0 if (r_lo_t <= r_pred <= r_hi_t) else min(abs(r_pred - r_lo_t), abs(r_pred - r_hi_t)) / r_true * 100.0

                    # 컷 점수 역산: 목표 r_true -> 대응 r_live = r_true * exp(-mu_g_at_target)
                    # 고정점 2회 반복으로 정확한 target_live_rank 탐색
                    lr_t = math.log(r_true)
                    lr_est = lr_t - mu_g
                    for _ in range(3):
                        ws2 = qws * np.exp(-0.5 * ((xs - lr_est) / (0.22 if lr_est >= math.log(2500.0) else 0.35)) ** 2)
                        wn2 = ws2 / max(1e-9, float(np.sum(ws2)))
                        lr_est = max(0.0, lr_t - float(np.sum(wn2 * gs)))
                    sc_pred = solve_cutoff_score(sb, math.exp(lr_est), method=m, jp_seg_model=jp_seg, shift_ds=ds)
                    sec_err = abs(sc_pred - sc_true) / sps
                    hit80 = math.exp(mu_fin - 1.28155 * sig_fin) <= r_hi_t and r_lo_t <= math.exp(mu_fin + 1.28155 * sig_fin)
                    live_stats[m][th][r_true].append((raw_pct, eff_pct, sec_err, hit80))

    for th in LIVE_HOURS:
        print(f"\n  [마감 -{int(th)}h 전] (등수오차%(동점허용%) / 컷초 / 80%적중)")
        hdr = f"  {'Rank':>5} | {'M0 기존선형':^25} | {'M2 PCHIP곡률':^25} | {'M3 JP형상(Δt=0)':^25} | {'M4 JP형상+Δt정렬':^25}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in LIVE_RANKS:
            cols = []
            for m in CMP_METHODS:
                arr = live_stats[m][th][r]
                if not arr:
                    cols.append(f"{'-':^25}")
                    continue
                rp = sum(x[0] for x in arr) / len(arr)
                ep = sum(x[1] for x in arr) / len(arr)
                se = sum(x[2] for x in arr) / len(arr)
                ht = sum(int(x[3]) for x in arr)
                cols.append(f"{rp:4.1f}%({ep:4.1f}%) {se:4.1f}s B{ht}/{len(arr)}")
            print(f"  {r:5d} | {cols[0]:^25} | {cols[1]:^25} | {cols[2]:^25} | {cols[3]:^25}")
        # 밀집구간(3500~8000) 평균
        dense_r = [3500, 5000, 6500, 8000]
        cols = []
        for m in CMP_METHODS:
            all_d = [x for r in dense_r for x in live_stats[m][th][r]]
            rp = sum(x[0] for x in all_d) / len(all_d)
            ep = sum(x[1] for x in all_d) / len(all_d)
            se = sum(x[2] for x in all_d) / len(all_d)
            ht = sum(int(x[3]) for x in all_d)
            cols.append(f"{rp:4.1f}%({ep:4.1f}%) {se:4.1f}s {ht/len(all_d)*100:3.0f}%")
        print("  " + "-" * (len(hdr) - 2))
        print(f"  {'밀집평균':>4} | {cols[0]:^25} | {cols[1]:^25} | {cols[2]:^25} | {cols[3]:^25}")


if __name__ == "__main__":
    main()