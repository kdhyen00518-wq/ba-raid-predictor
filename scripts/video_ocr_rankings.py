from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from rapidocr_onnxruntime import RapidOCR

from ingest_rankings_helper import (
    audit_season,
    get_score_bounds,
    infer_segment_or_tier,
    load_season_context,
    upsert_sheet_rows,
)
from raid_excel_importer import normalize_datetime_kst

KST = timezone(timedelta(hours=9))

# 숫자 인식 오타 보정표
OCR_DIGIT_TRANS = str.maketrans(
    {
        "O": "0", "o": "0", "Q": "0", "D": "0",
        "I": "1", "l": "1", "|": "1",
        "Z": "2", "z": "2",
        "S": "5", "s": "5",
        "B": "8",
    }
)

TIER_WORD_RE = re.compile(
    r"(Lunatic|Torment|Insane|Extreme|Hardcore|Very\s?Hard|Hard|Normal)",
    re.IGNORECASE,
)
LEVEL_RE = re.compile(r"Lv\.?\s*\d+", re.IGNORECASE)
SCORE_GROUP_RE = re.compile(r"(?<!\d)(\d{1,3}(?:[.,\s]\d{3}){2}|\d{7,9})(?!\d)")
RANK_WITH_WI_RE = re.compile(r"(?<!\d)(\d{1,6})\s*[위워의뒤]")
RANK_PLAIN_RE = re.compile(r"^\s*(\d{1,6})\s*$")


@dataclass(frozen=True)
class Observation:
    rank: int
    score: int
    conf: float
    frame_idx: int


@dataclass(frozen=True)
class MergedRank:
    rank: int
    score: int
    votes: int
    total_seen: int
    avg_conf: float
    alt_scores: str


# =============================================================================
# 1. Windows 한글 경로 안전 OpenCV 로더
# =============================================================================
class SafeVideoCapture:
    def __init__(self, video_path: Path) -> None:
        self.video_path = video_path
        self._tmp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        self.cap: Optional[cv2.VideoCapture] = None

    def __enter__(self) -> cv2.VideoCapture:
        if not self.video_path.exists():
            raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {self.video_path}")

        cap = cv2.VideoCapture(str(self.video_path))
        if cap.isOpened():
            self.cap = cap
            return cap
        cap.release()

        self._tmp_dir = tempfile.TemporaryDirectory(prefix="ba_vid_")
        tmp_video = Path(self._tmp_dir.name) / f"input{self.video_path.suffix or '.mp4'}"
        shutil.copy2(self.video_path, tmp_video)
        cap = cv2.VideoCapture(str(tmp_video))
        if not cap.isOpened():
            raise RuntimeError(f"영상을 열 수 없습니다(코덱/파일 손상 확인): {self.video_path}")
        self.cap = cap
        return cap

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.cap is not None:
            self.cap.release()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()


# =============================================================================
# 2. 크롭 전처리 & 상하(순위 위 / 점수 아래) 페어링 파서
# =============================================================================
def crop_and_preprocess(
    frame_bgr: np.ndarray,
    crop_ratio: Tuple[float, float, float, float],
    scale: float,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    l, t, r, b = crop_ratio
    x1, y1 = max(0, int(w * l)), max(0, int(h * t))
    x2, y2 = min(w, int(w * r)), min(h, int(h * b))
    cropped_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)

    pil_img = Image.fromarray(cropped_rgb)
    gray = ImageOps.grayscale(pil_img)
    gray = ImageEnhance.Contrast(gray).enhance(1.35)

    if scale != 1.0:
        gray = gray.resize(
            (int(gray.width * scale), int(gray.height * scale)),
            Image.Resampling.LANCZOS,
        )
    return np.array(gray.convert("RGB"))


def extract_pairs_vertical(
    ocr_result: list,
    proc_height: int,
    crop_ratio: Tuple[float, float, float, float],
    min_rank: int,
    max_rank: int,
    min_score: float,
    max_score: float,
    frame_idx: int,
    dy_min: float = 0.030,
    dy_max: float = 0.092,
    dy_ideal: float = 0.058,
) -> Tuple[List[Observation], List[Tuple[float, str, float]]]:
    """
    블루 아카이브 인게임 카드 구조(위: '18위', 아래: '[Lunatic] 52,907,403')에 맞춰
    점수 박스 바로 위(전체 화면 높이 기준 3.0% ~ 9.2%, 기준 5.8%)에 있는 순위 박스를 1:1 매칭.
    """
    if not ocr_result:
        return [], []

    _, crop_t, _, crop_b = crop_ratio
    crop_h_ratio = crop_b - crop_t

    raw_tokens: List[Tuple[float, str, float]] = []
    score_boxes: List[Tuple[int, float, int, float]] = []  # (idx, y_full, score, conf)
    rank_boxes: List[Tuple[int, float, int, bool, float]] = []  # (idx, y_full, rank, has_wi, conf)

    for idx, (box, text, conf) in enumerate(ocr_result):
        txt = str(text).strip()
        fconf = float(conf)
        if not txt or fconf < 0.40:
            continue

        ys = [pt[1] for pt in box]
        y_center = (min(ys) + max(ys)) / 2.0
        y_full = crop_t + (y_center / float(proc_height)) * crop_h_ratio
        raw_tokens.append((y_full, txt, fconf))

        if LEVEL_RE.search(txt):
            continue

        # 1) 점수 박스 판별 ('Lunatic 52,907,403'처럼 합쳐 읽혀도 추출 가능)
        score_cleaned = TIER_WORD_RE.sub(" ", txt).translate(OCR_DIGIT_TRANS)
        m_score = SCORE_GROUP_RE.search(score_cleaned)
        if m_score:
            digits = re.sub(r"[.,\s]", "", m_score.group(1))
            if digits.isdigit():
                s_val = int(digits)
                if min_score <= s_val <= max_score:
                    score_boxes.append((idx, y_full, s_val, fconf))
                    continue

        # 2) 순위 박스 판별 ('18위' 우선, '위'가 깨져 숫자만 읽힌 경우도 후보 등록)
        if TIER_WORD_RE.fullmatch(txt.strip()):
            continue

        m_wi = RANK_WITH_WI_RE.search(txt)
        if m_wi:
            r_val = int(m_wi.group(1))
            if min_rank <= r_val <= max_rank:
                rank_boxes.append((idx, y_full, r_val, True, fconf))
                continue

        num_only = txt.translate(OCR_DIGIT_TRANS)
        m_plain = RANK_PLAIN_RE.match(num_only)
        if m_plain:
            r_val = int(m_plain.group(1))
            if min_rank <= r_val <= max_rank:
                rank_boxes.append((idx, y_full, r_val, False, fconf))

    # 3) 각 점수 박스 바로 위(dy_min ~ dy_max)에서 최적 순위 박스 1:1 매칭
    score_boxes.sort(key=lambda x: x[1])
    used_rank_ids = set()
    observations: List[Observation] = []

    for _, sy, s_val, s_conf in score_boxes:
        cands = []
        for r_idx, ry, r_val, has_wi, r_conf in rank_boxes:
            if r_idx in used_rank_ids:
                continue
            dy = sy - ry
            if dy_min <= dy <= dy_max:
                # '위' 포함 여부 최우선 -> 기준 거리(0.058) 근접 -> 신뢰도 순
                cands.append((1 if has_wi else 0, -abs(dy - dy_ideal), r_conf, r_idx, r_val))

        if not cands:
            continue

        cands.sort(reverse=True)
        _, _, best_r_conf, best_r_idx, best_r_val = cands[0]
        used_rank_ids.add(best_r_idx)
        observations.append(
            Observation(
                rank=best_r_val,
                score=s_val,
                conf=(s_conf + best_r_conf) / 2.0,
                frame_idx=frame_idx,
            )
        )

    return observations, raw_tokens


# =============================================================================
# 3. 다수결 중복 병합 + 가중 LNIS 단조성 검증/이상치 격리
# =============================================================================
def merge_observations(observations: List[Observation], min_votes: int = 1) -> List[MergedRank]:
    by_rank: Dict[int, List[Observation]] = defaultdict(list)
    for ob in observations:
        by_rank[ob.rank].append(ob)

    merged: List[MergedRank] = []
    for rk in sorted(by_rank.keys()):
        obs = by_rank[rk]
        counts = Counter(o.score for o in obs)
        med_score = float(np.median([o.score for o in obs]))

        best_score = max(
            counts.keys(),
            key=lambda sc: (
                counts[sc],
                float(np.mean([o.conf for o in obs if o.score == sc])),
                -abs(sc - med_score),
            ),
        )
        votes = counts[best_score]
        if votes < min_votes:
            continue

        win_confs = [o.conf for o in obs if o.score == best_score]
        alt_items = [f"{sc}({cnt})" for sc, cnt in counts.most_common() if sc != best_score]
        merged.append(
            MergedRank(
                rank=rk,
                score=int(best_score),
                votes=votes,
                total_seen=len(obs),
                avg_conf=round(float(np.mean(win_confs)), 4),
                alt_scores=", ".join(alt_items),
            )
        )
    return merged


def filter_monotonic_lnis(items: List[MergedRank]) -> Tuple[List[MergedRank], List[Tuple[MergedRank, str]]]:
    n = len(items)
    if n <= 1:
        return items, []

    weights = [item.votes * 10.0 + item.avg_conf for item in items]
    dp = list(weights)
    parent = [-1] * n

    for i in range(n):
        si = items[i].score
        wi = weights[i]
        for j in range(i):
            if items[j].score >= si and dp[j] + wi > dp[i]:
                dp[i] = dp[j] + wi
                parent[i] = j

    best_end = max(range(n), key=lambda idx: dp[idx])
    kept_set = set()
    cur = best_end
    while cur != -1:
        kept_set.add(cur)
        cur = parent[cur]

    clean: List[MergedRank] = []
    suspects: List[Tuple[MergedRank, str]] = []
    for idx, item in enumerate(items):
        if idx in kept_set:
            clean.append(item)
        else:
            suspects.append((item, "단조성 위반(인접 등수 대비 점수 역전)"))
    return clean, suspects


def downsample_checkpoints(items: List[MergedRank]) -> List[MergedRank]:
    if len(items) <= 30:
        return items

    targets = (
        list(range(1, 11))
        + list(range(20, 101, 10))
        + list(range(125, 501, 25))
    )
    by_rank = {x.rank: x for x in items}
    picked: Dict[int, MergedRank] = {items[0].rank: items[0], items[-1].rank: items[-1]}
    all_ranks = [x.rank for x in items]

    for t in targets:
        if t in by_rank:
            picked[t] = by_rank[t]
        else:
            nearest = min(all_ranks, key=lambda r: abs(r - t))
            if abs(nearest - t) <= 3:
                picked[nearest] = by_rank[nearest]

    return [picked[r] for r in sorted(picked.keys())]


# =============================================================================
# 4. 크롭 미리보기 + 원본 OCR 토큰 진단
# =============================================================================
def run_crop_preview(
    video_path: Path,
    crop_ratio: Tuple[float, float, float, float],
    scale: float,
    min_rank: int,
    max_rank: int,
    min_score: float,
    max_score: float,
    preview_out: Path,
    preview_sec: Optional[float] = None,
) -> None:
    with SafeVideoCapture(video_path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        if preview_sec is not None:
            target_frame = min(max(0, int(round(preview_sec * fps))), total_frames - 1)
        else:
            target_frame = min(max(1, int(total_frames * 0.12)), total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError("미리보기 프레임을 읽지 못했습니다.")

    h, w = frame_bgr.shape[:2]
    l, t, r, b = crop_ratio
    x1, y1, x2, y2 = int(w * l), int(h * t), int(w * r), int(h * b)

    vis = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(vis)
    draw.rectangle([x1, y1, x2, y2], outline=(0, 220, 90), width=5)

    preview_out.parent.mkdir(parents=True, exist_ok=True)
    vis.save(preview_out)

    ocr = RapidOCR()
    proc = crop_and_preprocess(frame_bgr, crop_ratio, scale=scale)
    res, _ = ocr(proc)
    pairs, raw_tokens = extract_pairs_vertical(
        res or [], proc.shape[0], crop_ratio,
        min_rank, max_rank, min_score, max_score, target_frame,
    )

    print(f"[크롭 미리보기 저장] {preview_out} (프레임 #{target_frame}, 해상도 {w}x{h}, 크롭={crop_ratio})")
    print("\n[크롭 영역 내 원본 OCR 인식 토큰]")
    for y_f, txt, c in sorted(raw_tokens, key=lambda x: x[0]):
        print(f"  y={y_f:.3f} | conf={c:.2f} | '{txt}'")

    print(f"\n[매칭 완료 결과] 총 {len(pairs)}건:")
    for p in pairs:
        print(f"  -> {p.rank:4d}위 : {p.score:>11,d}점 (신뢰도 {p.conf:.2f})")


# =============================================================================
# 5. 메인 CLI
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="블루 아카이브 총력전·대결전 랭킹 스크롤 영상 자동 OCR 추출·병합·검증기"
    )
    parser.add_argument("--video", type=Path, required=True, help="녹화 영상 경로")
    parser.add_argument("--out-dir", type=Path, default=Path("video_ocr_out"), help="결과 저장 폴더")
    parser.add_argument("--interval", type=float, default=0.35, help="샘플링 간격(초, 기본 0.35)")
    parser.add_argument("--diff-threshold", type=float, default=1.8, help="정지 프레임 스킵 임계치 (기본 1.8)")
    parser.add_argument("--scale", type=float, default=1.5, help="OCR 확대 배율 (기본 1.5)")
    parser.add_argument(
        "--crop",
        type=float,
        nargs=4,
        default=[0.38, 0.36, 0.545, 0.87],
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="순위·점수 열 크롭 비율 (기본: 0.38 0.36 0.545 0.87)",
    )
    parser.add_argument("--min-rank", type=int, default=1, help="허용 최소 등수 (기본 1)")
    parser.add_argument("--max-rank", type=int, default=600, help="허용 최대 등수 (기본 600)")
    parser.add_argument("--min-votes", type=int, default=1, help="채택 최소 프레임 등장 횟수 (기본 1)")
    parser.add_argument("--preview-crop", action="store_true", help="1프레임 크롭 확인 및 OCR 테스트")
    parser.add_argument("--preview-sec", type=float, default=None, help="미리보기할 특정 시간(초)")

    # raid_master_input.xlsx 연동 옵션
    parser.add_argument("--xlsx", type=Path, default=Path("raid_master_input.xlsx"), help="마스터 엑셀 경로")
    parser.add_argument("--raid-key", type=str, default=None, help="시즌 키 (예: TA_089)")
    parser.add_argument("--target", choices=["rankings", "snapshots"], default="snapshots", help="병합 시트")
    parser.add_argument("--server", choices=["KR", "JP"], default="KR", help="rankings용 서버")
    parser.add_argument("--hours-left", type=float, default=None, help="snapshots용 마감까지 남은 시간")
    parser.add_argument("--captured-at", type=str, default=None, help="snapshots 시각 (생략 시 현재 KST)")
    parser.add_argument("--source", type=str, default="manual", help="snapshots 출처 태그")
    parser.add_argument("--segment", type=str, default=None, help="난이도/조합 강제 지정")
    parser.add_argument("--downsample", action="store_true", help="엑셀 병합 시 주요 체크포인트로 압축")
    parser.add_argument("--merge-xlsx", action="store_true", help="엑셀 직접 병합")
    parser.add_argument("--dry-run", action="store_true", help="엑셀 수정 없이 병합 예정 행 미리보기")

    args = parser.parse_args()
    crop_ratio = tuple(args.crop)

    ctx = None
    min_score, max_score = 5_000_000.0, 165_000_000.0
    if args.raid_key:
        ctx = load_season_context(args.xlsx, args.raid_key)
        min_score, max_score = get_score_bounds(ctx, args.target)
        print(f"[시즌 연동] {args.raid_key} ({ctx.mode}/{ctx.boss_id}) 점수 범위: {min_score:,.0f} ~ {max_score:,.0f}")

    if args.preview_crop:
        run_crop_preview(
            args.video, crop_ratio, args.scale,
            args.min_rank, args.max_rank, min_score, max_score,
            args.out_dir / "crop_preview.png",
            preview_sec=args.preview_sec,
        )
        return

    ocr = RapidOCR()
    all_obs: List[Observation] = []
    seen_ranks = set()

    with SafeVideoCapture(args.video) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        step_frames = max(1, int(round(fps * args.interval)))
        duration_sec = total_frames / fps if total_frames > 0 else 0.0
        est_samples = (total_frames // step_frames) + 1

        print(
            f"[영상 분석 시작] {args.video.name} | {duration_sec:.1f}초 ({fps:.1f}fps) "
            f"| {args.interval}초 간격 (약 {est_samples}프레임 샘플링)"
        )

        prev_thumb: Optional[np.ndarray] = None
        frame_idx = 0
        sampled_cnt = 0
        ocr_cnt = 0
        skipped_static = 0

        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if frame_idx % step_frames == 0:
                sampled_cnt += 1
                h, w = frame_bgr.shape[:2]
                l, t, r, b = crop_ratio
                crop_bgr = frame_bgr[int(h * t):int(h * b), int(w * l):int(w * r)]
                thumb = cv2.resize(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY), (80, 120))

                if prev_thumb is not None:
                    diff = float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
                    if diff < args.diff_threshold:
                        skipped_static += 1
                        frame_idx += 1
                        continue
                prev_thumb = thumb

                proc = crop_and_preprocess(frame_bgr, crop_ratio, scale=args.scale)
                res, _ = ocr(proc)
                pairs, _ = extract_pairs_vertical(
                    res or [], proc.shape[0], crop_ratio,
                    args.min_rank, args.max_rank, min_score, max_score, frame_idx,
                )
                all_obs.extend(pairs)
                seen_ranks.update(p.rank for p in pairs)
                ocr_cnt += 1

                if ocr_cnt % 20 == 0 or sampled_cnt == est_samples:
                    print(
                        f"  [진행 {sampled_cnt:3d}/{est_samples}] OCR 실행 {ocr_cnt}회 "
                        f"(정지 스킵 {skipped_static}회) | 누적 고유 등수 {len(seen_ranks)}개"
                    )

            frame_idx += 1

    if not all_obs:
        print("[실패] 추출된 데이터가 없습니다. --preview-crop으로 인식 상태를 확인하세요.")
        sys.exit(1)

    merged = merge_observations(all_obs, min_votes=args.min_votes)
    clean_items, suspects = filter_monotonic_lnis(merged)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    clean_csv = args.out_dir / f"{stem}_clean.csv"
    suspect_csv = args.out_dir / f"{stem}_suspects.csv"

    pd.DataFrame(
        [
            {
                "rank": x.rank,
                "score": x.score,
                "votes": x.votes,
                "total_seen": x.total_seen,
                "avg_conf": x.avg_conf,
                "alt_scores": x.alt_scores,
            }
            for x in clean_items
        ]
    ).to_csv(clean_csv, index=False, encoding="utf-8-sig")

    if suspects:
        pd.DataFrame(
            [
                {
                    "rank": x.rank,
                    "score": x.score,
                    "votes": x.votes,
                    "avg_conf": x.avg_conf,
                    "reason": reason,
                    "alt_scores": x.alt_scores,
                }
                for x, reason in suspects
            ]
        ).to_csv(suspect_csv, index=False, encoding="utf-8-sig")

    ranks_found = [x.rank for x in clean_items]
    min_r, max_r = min(ranks_found), max(ranks_found)
    missing_in_range = sorted(set(range(min_r, max_r + 1)) - set(ranks_found))

    print("\n================ [영상 OCR 추출 및 단조성 검증 완료] ================")
    print(f"  - 원본 관측 총합 : {len(all_obs):,}건 -> 중복 병합 후 {len(merged):,}개 등수")
    print(f"  - 최종 정상 등수 : {len(clean_items):,}개 (범위: {min_r}위 ~ {max_r}위)")
    print(f"  - 단조성 격리    : {len(suspects)}건" + (f" -> {suspect_csv}" if suspects else ""))
    print(f"  - 클린 CSV 저장  : {clean_csv}")
    if missing_in_range:
        preview_miss = ", ".join(str(r) for r in missing_in_range[:20])
        tail = f" 외 {len(missing_in_range) - 20}개" if len(missing_in_range) > 20 else ""
        print(f"  - 구간 내 누락 등수 ({len(missing_in_range)}개): {preview_miss}{tail}")
    if min_r > 1:
        print(f"  - [참고] 1~{min_r - 1}위는 아이콘/초반 구간 문제로 미인식되었을 수 있습니다.")

    if not args.merge_xlsx and not args.dry_run:
        return

    if ctx is None:
        raise ValueError("엑셀 병합(--merge-xlsx / --dry-run) 시 --raid-key가 필요합니다.")

    export_items = downsample_checkpoints(clean_items) if args.downsample else clean_items
    if args.target == "snapshots":
        if args.hours_left is None:
            raise ValueError("snapshots 시트 병합 시 --hours-left가 필수입니다.")
        cap_at = (
            normalize_datetime_kst(args.captured_at)
            if args.captured_at
            else datetime.now(KST).strftime("%Y-%m-%dT%H:%M:%S+09:00")
        )

    records: List[Dict[str, Any]] = []
    skipped_seg = 0
    for item in export_items:
        try:
            seg, _ = infer_segment_or_tier(ctx, args.target, float(item.score), None, args.segment)
        except ValueError:
            skipped_seg += 1
            continue

        if args.target == "rankings":
            records.append(
                {
                    "raid_key": args.raid_key,
                    "server": args.server,
                    "segment": seg,
                    "score": item.score,
                    "rank": item.rank,
                }
            )
        else:
            records.append(
                {
                    "raid_key": args.raid_key,
                    "captured_at": cap_at,
                    "hours_left": float(args.hours_left),
                    "source": args.source,
                    "segment": seg,
                    "score": item.score,
                    "live_rank": item.rank,
                }
            )

    print(f"\n[엑셀 병합 대상] {len(records)}행 준비 완료" + (f" (점수 대역 이탈 스킵 {skipped_seg}행)" if skipped_seg else ""))
    print(pd.DataFrame(records).head(10).to_string(index=False))
    if len(records) > 10:
        print(f"  ... (중략, 총 {len(records)}행 중 마지막 5행)")
        print(pd.DataFrame(records).tail(5).to_string(index=False))

    if args.dry_run or not args.merge_xlsx:
        print("\n[Dry-Run 완료] 엑셀 파일은 수정되지 않았습니다.")
        return

    if args.target == "rankings":
        added, updated = upsert_sheet_rows(
            args.xlsx,
            "rankings",
            records,
            key_cols=["raid_key", "server", "rank"],
            sort_cols=[("raid_key", True), ("server", True), ("rank", True), ("score", False)],
        )
    else:
        added, updated = upsert_sheet_rows(
            args.xlsx,
            "snapshots",
            records,
            key_cols=["raid_key", "captured_at", "hours_left", "live_rank"],
            sort_cols=[("raid_key", True), ("hours_left", False), ("captured_at", True), ("live_rank", True)],
        )

    print(f"\n[엑셀 병합 완료] {args.xlsx} ({args.target}) -> 신규 {added}행 추가, 기존 {updated}행 갱신")
    audit_season(args.xlsx, args.raid_key)


if __name__ == "__main__":
    main()