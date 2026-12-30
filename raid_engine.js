/**
 * Blue Archive Raid Rank Prediction Engine (Pure Browser ES Module)
 * - SciPy PCHIP 3차 다항식 계수 직독 평가
 * - 진행 중 KR 실시간 앵커 MAP 베이즈 보정 (Levenberg-Marquardt + 3x3 Laplace 공분산)
 * - 조건부 침수 확률, 80% 안전컷 역산, 대결전 3속성 체감 효율·티어업·단축 플랜
 */

const TIER_PRIORITY = [
  "Lunatic", "Torment", "Insane", "Extreme",
  "Hardcore", "VeryHard", "Hard", "Normal",
];

const TIER_SHORT = {
  Lunatic: "L", Torment: "T", Insane: "I", Extreme: "E",
  Hardcore: "Hc", VeryHard: "Vh", Hard: "H", Normal: "N",
};

// =============================================================================
// 1. 순수 JS 수학 유틸리티 (정규분포 CDF/역함수, 3x3 역행렬, PCHIP 평가)
// =============================================================================
function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/** 표준정규분포 누적분포함수 Phi(z) (Abramowitz & Stegun 7.1.26, 최대오차 1.5e-7) */
export function normCdf(z) {
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1.0 / (1.0 + 0.3275911 * x);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-x * x);
  return 0.5 * (1.0 + sign * y);
}

/** 생존함수 1 - Phi(z) = Phi(-z) */
export function normSf(z) {
  return normCdf(-z);
}

/** 표준정규분포 분위수 함수 Phi^(-1)(p) (normCdf와 100% 일관된 이분 탐색) */
export function normInv(p) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  let lo = -8.5;
  let hi = 8.5;
  for (let iter = 0; iter < 50; iter++) {
    const mid = 0.5 * (lo + hi);
    if (normCdf(mid) < p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** 3x3 대칭/일반 행렬 역행렬 (특이 근접 시 미세 리지 보강) */
function invert3x3(mat, ridge = 0.0) {
  const a = mat[0][0] + ridge, b = mat[0][1], c = mat[0][2];
  const d = mat[1][0], e = mat[1][1] + ridge, f = mat[1][2];
  const g = mat[2][0], h = mat[2][1], i = mat[2][2] + ridge;

  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;

  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) {
    if (ridge === 0.0) return invert3x3(mat, 1e-6);
    return [
      [1e-6, 0, 0],
      [0, 1e-6, 0],
      [0, 0, 1e-6],
    ];
  }
  const invDet = 1.0 / det;
  return [
    [A * invDet, D * invDet, G * invDet],
    [B * invDet, E * invDet, H * invDet],
    [C * invDet, F * invDet, I * invDet],
  ];
}

/** 사전 컴파일된 SciPy PCHIP 다항식 평가 -> { value, slope } */
function evalPchipRaw(xArr, cArr, xVal) {
  const n = xArr.length;
  if (n < 2 || cArr.length === 0) {
    return { value: 0, slope: 0 };
  }
  let lo = 0;
  let hi = n - 2;
  if (xVal <= xArr[0]) {
    lo = 0;
  } else if (xVal >= xArr[n - 1]) {
    lo = n - 2;
  } else {
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (xArr[mid] <= xVal) lo = mid;
      else hi = mid - 1;
    }
  }
  const dx = xVal - xArr[lo];
  const [c3, c2, c1, c0] = cArr[lo];
  const value = ((c3 * dx + c2) * dx + c1) * dx + c0;
  const slope = (3 * c3 * dx + 2 * c2) * dx + c1;
  return { value, slope };
}

/** 세그먼트/개별속성 (score -> ln rank, d(ln rank)/dS) 평가 */
function evalScoreCurve(curve, score) {
  if (!curve.c || curve.c.length === 0) {
    return { logRank: Math.log(Math.max(1, curve.best_rank)), slope: 0 };
  }
  if (score <= curve.min_score) {
    if (curve.gap_max_rank && curve.left_slope < -1e-12) {
      const logWorst = Math.log(Math.max(1, curve.worst_rank));
      const logCap = Math.log(Math.max(curve.worst_rank, curve.gap_max_rank));
      const logR = logWorst + curve.left_slope * (score - curve.min_score);
      if (logR >= logCap) return { logRank: logCap, slope: 0 };
      return { logRank: logR, slope: curve.left_slope };
    }
    return { logRank: Math.log(Math.max(1, curve.worst_rank)), slope: 0 };
  }
  if (score >= curve.max_score) {
    const minAllowed = Math.max(1, curve.min_allowed_rank ?? 1);
    const effBest = Math.max(minAllowed, curve.best_rank);
    if (effBest <= minAllowed) {
      return { logRank: Math.log(effBest), slope: 0 };
    }
    const logMin = Math.log(minAllowed);
    const logR = Math.log(effBest) + curve.right_slope * (score - curve.max_score);
    if (logR <= logMin) return { logRank: logMin, slope: 0 };
    return { logRank: logR, slope: curve.right_slope };
  }
  const { value, slope } = evalPchipRaw(curve.x, curve.c, score);
  if (value <= 0) return { logRank: 0, slope: 0 };
  return { logRank: value, slope };
}

export function makeComboKey(tiers) {
  const counts = {};
  for (const t of tiers) counts[t] = (counts[t] || 0) + 1;
  return TIER_PRIORITY.filter((t) => counts[t] > 0)
    .map((t) => `${TIER_SHORT[t]}${counts[t]}`)
    .join("_");
}

// =============================================================================
// 2. 메인 예측 엔진 클래스
// =============================================================================
export class RaidPredictionEngine {
  /**
   * @param {object} bundle build_web_bundle.py가 생성한 단일 시즌 JSON 객체
   */
  constructor(bundle) {
    this.bundle = bundle;
    this.raid = bundle.raid;
    this.tierMeta = bundle.tier_meta;
    this.segments = bundle.segments;
    this.orderedSegments = bundle.ordered_segments;
    this.model = bundle.model;
    this.progressProfile = bundle.progress_profile;
    this.gaRankMap = bundle.ga_rank_map || null;
    this.d2Growth = bundle.d2_growth_table || null;
    this.jpFineSegs = bundle.jp_fine_segs || null;
    this.jpCurves = {};
    this.jpRankLookup = bundle.jp_rank_lookup || null;
    for (const [k, v] of Object.entries(bundle.jp_curves || {})) {
      this.jpCurves[k] = v ? { ...v } : v;
    }
    this._initGapExtrapolation();
    this.jpSubCurves = bundle.jp_sub_curves || {};
    this.snapshots = bundle.snapshots || [];

    const cp = bundle.model?.calibration_params || {};
    this.calParams = {
      sigmaPrior: cp.sigma_prior ?? 0.14,
      tauSeg: cp.tau_seg ?? 0.12,
      unobsShrink: cp.unobs_shrink ?? 0.30,
      minLiveRank: cp.min_live_rank ?? 500,
      maxLiveRank: cp.max_live_rank ?? 20000,
      minJpPointsForGlobal: cp.min_jp_points_for_global ?? 5,
      seamImpMargin: cp.seam_imp_margin ?? 1.08,
    };

    if (bundle.latest_snapshot && bundle.latest_snapshot.anchors?.length > 0) {
      this.calibrateLive(bundle.latest_snapshot.anchors, bundle.latest_snapshot.hours_left, {
        liveCdf: bundle.latest_snapshot.live_cdf || null,
      });
    } else {
      this.resetToPrior();
    }
  }

  /** 실시간 보정 초기화 (JP 사전 예측 상태로 복귀) */
  resetToPrior() {
    const ps = this.model.prior_scales || [0.18, 0.06, 6.0];
    const sp = this.calParams.sigmaPrior;
    this.delta = [0, 0, 0];
    this.covPost = [
      [ps[0] * ps[0], 0, 0],
      [0, ps[1] * ps[1], 0],
      [0, 0, ps[2] * ps[2]],
    ];
    this.logScaleBySeg = {};
    this.defaultLogScale = 0;
    this.segVarPost = {};
    this.defaultVarPost = sp * sp;
    this.priorBaseVar = this.defaultVarPost;
    this.segObsMeta = {};
    this.segLocalNodes = {};
    this.activeLiveCdf = null;
    this.allAnchorPriorLogs = [];
    this.segAnchorPriorLogs = {};
    this.calibrationSummary = {
      mode: "prior",
      hoursLeft: this.progressProfile.max_hours,
      ebWeight: 0,
      globalScale: 1.0,
      defaultScale: 1.0,
      scaleBySeg: {},
      usedAnchors: 0,
      hasHighRankAnchor: false,
      hybridActive: false,
      hybridSegments: 0,
      liveCdfTotal: 0,
    };
    this.hoursLeft = this.progressProfile.max_hours;
    this.activeAnchors = [];
    return this;
  }

  /** JP 로그-순위 -> KR 사전 로그-순위 변환 (GA는 비선형 PCHIP 매핑, TA는 기존 멱법칙) */
  _mapJpLogToPriorLog(logJpR) {
    const g = this.gaRankMap;
    if (g && g.x && g.c && g.x.length >= 2) {
      const last = g.x.length - 1;
      if (logJpR <= g.x[0]) {
        return Math.max(0, g.y[0] + (g.left_slope ?? 1.0) * (logJpR - g.x[0]));
      }
      if (logJpR >= g.x[last]) {
        return Math.max(0, g.y[last] + (g.right_slope ?? 1.0) * (logJpR - g.x[last]));
      }
      const { value } = evalPchipRaw(g.x, g.c, logJpR);
      return Math.max(0, value);
    }
    return Math.max(0, Math.log(this.model.alpha) + this.model.beta * logJpR);
  }

  /** 3,000? ?? ????? ??? ?? ?? (3,000? ??? 0?? ?? ?? ???) */
  _highRankExtraStd(priorLogR) {
    const refLog = Math.log(9000.0);
    if (priorLogR >= refLog) return 0.0;
    return 0.115 * (refLog - priorLogR);
  }

  /** ???? ? priorLogR ????? ?? ???? ? ?? ?? ?? */
  _evalFromPriorLog(priorLogR, seg) {
    const baseLogScale = Object.prototype.hasOwnProperty.call(this.logScaleBySeg, seg)
      ? this.logScaleBySeg[seg]
      : this.defaultLogScale;
    const baseVar = Object.prototype.hasOwnProperty.call(this.segVarPost, seg)
      ? this.segVarPost[seg]
      : this.defaultVarPost;

    let logScale = baseLogScale;
    const nodes = this.segLocalNodes?.[seg];
    let dMin = Infinity;

    if (nodes && nodes.length > 0) {
      for (const n of nodes) {
        const dist = Math.abs(priorLogR - n.x);
        if (dist < dMin) dMin = dist;
      }
      if (nodes.length === 1) {
        logScale = nodes[0].d;
      } else if (priorLogR <= nodes[0].x) {
        logScale = nodes[0].d;
      } else if (priorLogR >= nodes[nodes.length - 1].x) {
        logScale = nodes[nodes.length - 1].d;
      } else {
        for (let i = 0; i < nodes.length - 1; i++) {
          if (priorLogR >= nodes[i].x && priorLogR <= nodes[i + 1].x) {
            const span = Math.max(1e-9, nodes[i + 1].x - nodes[i].x);
            const t = (priorLogR - nodes[i].x) / span;
            logScale = nodes[i].d + t * (nodes[i + 1].d - nodes[i].d);
            break;
          }
        }
      }
    }

    let effBaseVar = baseVar;
    const priorVar = this.priorBaseVar ?? baseVar;
    const hasLiveAnchors = (this.activeAnchors?.length || 0) > 0;
    const rho = Number.isFinite(dMin) ? Math.exp(-0.5 * Math.pow(dMin / 0.60, 2)) : 0.0;

    if (hasLiveAnchors) {
      effBaseVar = baseVar + (1.0 - rho * rho) * Math.max(0, priorVar - baseVar);
      if (!this.activeLiveCdf && (!Number.isFinite(dMin) || dMin > 0.25)) {
        effBaseVar += 0.11 * 0.11 * (1.0 - rho * rho);
      }
    }

    const extraStd = this._highRankExtraStd(priorLogR);
    let extraVar = extraStd * extraStd;
    if (extraVar > 0 && Number.isFinite(dMin)) {
      extraVar = extraVar * (1.0 - 0.96 * rho);
    }

    const mu = Math.max(0, priorLogR + logScale);
    const sn = this.model.shape_noise ?? 0.035;
    const sigma = Math.sqrt(Math.max(0, effBaseVar + extraVar) + sn * sn);
    return { mu, sigma, logScale };
  }

  /** UI ???: ?? ?? ???? ???? ?? ???? */
  getLocalScale(score, segment = null) {
    const seg = segment || this.inferSegment(score);
    if (!this.jpCurves[seg]) return 1.0;
    const deltaS = this.computeDeltaScore(seg, 0);
    const { logRank: logJpR } = evalScoreCurve(this.jpCurves[seg], score - deltaS);
    const priorLogR = this._mapJpLogToPriorLog(logJpR);
    return Math.exp(this._evalFromPriorLog(priorLogR, seg).logScale);
  }

  /** 총점 -> 세그먼트 자동 판별 */
  inferSegment(score) {
    if (this.raid?.mode === "GA") {
      let bestSeg = null;
      let bestKey = null;
      for (const seg of this.orderedSegments) {
        const sm = this.segments[seg];
        if (!sm) continue;
        if (score >= sm.floor_score && score <= sm.max_score) {
          const tiers = Object.keys(sm.tier_counts || {});
          const idxs = tiers.map((t) => TIER_PRIORITY.indexOf(t)).filter((i) => i >= 0);
          const sp = idxs.length ? Math.max(...idxs) - Math.min(...idxs) : 9;
          const nd = idxs.length || 9;
          const key = [sp <= 1 ? 0 : sp, sm.max_score - score, sp, nd];
          if (
            !bestKey ||
            key[0] < bestKey[0] ||
            (key[0] === bestKey[0] && key[1] < bestKey[1]) ||
            (key[0] === bestKey[0] && key[1] === bestKey[1] && key[2] < bestKey[2]) ||
            (key[0] === bestKey[0] && key[1] === bestKey[1] && key[2] === bestKey[2] && key[3] < bestKey[3])
          ) {
            bestKey = key;
            bestSeg = seg;
          }
        }
      }
      if (bestSeg) return bestSeg;
    }
    for (const seg of this.orderedSegments) {
      if (score >= this.segments[seg].floor_score) return seg;
    }
    return this.orderedSegments[this.orderedSegments.length - 1];
  }

  /** 세그먼트의 미래시 수평 시프트 점수 합산 */
  computeDeltaScore(segKey, extraDt = 0) {
    const tc = this.segments[segKey]?.tier_counts || {};
    let sum = 0;
    for (const [tier, cnt] of Object.entries(tc)) {
      const baseDt =
        this.model.delta_t_by_tier[tier] ?? this.model.default_delta_t;
      sum += cnt * (baseDt + extraDt) * this.tierMeta[tier].score_per_sec;
    }
    return sum;
  }

  /** 세그먼트의 1초당 점수 합산 (총력전: 단일, 대결전: 3속성 합) */
  computeScorePerSecSum(segKey) {
    const tc = this.segments[segKey]?.tier_counts || {};
    let sum = 0;
    for (const [tier, cnt] of Object.entries(tc)) {
      sum += cnt * this.tierMeta[tier].score_per_sec;
    }
    return sum;
  }

  /** 진행률 프로파일로 현재 실시간 순위 -> 예상 최종 (logRank, sigma) 투영 */
  projectFinalLogRank(hoursLeft, liveRank) {
    const prof = this.progressProfile;
    const lr = Math.max(1, liveRank);
    if (prof && prof.bands && (prof.bands.top || prof.bands.plat)) {
      const topMax = prof.bands.top_max_rank ?? 3000;
      const bandKey = lr <= topMax ? "top" : "plat";
      const band = prof.bands[bandKey] || prof.bands.plat || prof.bands.top;
      const tau = clamp(hoursLeft, 0, band.max_hours);
      const expectedLogMult = Math.max(
        0,
        evalPchipRaw(band.mu_pchip.x, band.mu_pchip.c, tau).value
      );
      const sigRaw = Math.max(
        0,
        evalPchipRaw(band.sigma_pchip.x, band.sigma_pchip.c, tau).value
      );
      const sigmaProg = tau <= 0 ? 0.015 : Math.max(0.025, sigRaw);
      return {
        logFinalRank: Math.log(lr) + expectedLogMult,
        sigmaProg,
        bandKey,
      };
    }

    const tau = clamp(hoursLeft, 0, prof.max_hours);
    const baseMu = Math.max(0, evalPchipRaw(prof.mu_pchip.x, prof.mu_pchip.c, tau).value);
    const sigma = Math.max(0, evalPchipRaw(prof.sigma_pchip.x, prof.sigma_pchip.c, tau).value);
    const tauScale = tau / Math.max(prof.max_hours, 1);
    const adj = (prof.rank_slope || 0) * tauScale * Math.log(lr / 10000);
    const expectedLogMult = Math.max(0, baseMu + adj);
    return {
      logFinalRank: Math.log(lr) + expectedLogMult,
      sigmaProg: tau <= 0 ? 0.015 : Math.max(0.025, sigma),
      bandKey: "legacy",
    };
  }

  /** 특정 delta에서 (예측 ln R, 해석적 그래디언트 3원소) 계산 */
  _logRankAndGrad(score, segKey, delta = this.delta) {
    const logAlpha = Math.log(this.model.alpha) + delta[0];
    const beta = this.model.beta + delta[1];
    const deltaS = this.computeDeltaScore(segKey, delta[2]);
    const pSum = this.computeScorePerSecSum(segKey);

    const { logRank: logJpR, slope: dLogJpDs } = evalScoreCurve(
      this.jpCurves[segKey],
      score - deltaS
    );
    const rawPred = logAlpha + beta * logJpR;
    if (rawPred <= 0) {
      return { logRank: 0, grad: [0, 0, 0] };
    }
    return {
      logRank: rawPred,
      grad: [1.0, logJpR, beta * dLogJpDs * -pSum],
    };
  }

  /**
   * 진행 중인 KR 실시간 앵커로 MAP 베이즈 보정 실행 (Levenberg-Marquardt)
   * @param {Array<{score:number, live_rank:number, segment?:string, anchor_noise?:number}>} anchors
   * @param {number} hoursLeft 마감까지 남은 시간(시간 단위, 예: D-2 = 48)
   */
  calibrateLive(anchors, hoursLeft, options = {}) {
    this.resetToPrior();
    this.hoursLeft = hoursLeft;
    this.activeAnchors = anchors || [];
    if (!anchors || anchors.length === 0) {
      return this;
    }

    const {
      sigmaPrior,
      tauSeg,
      unobsShrink,
      minLiveRank,
      maxLiveRank,
      minJpPointsForGlobal,
    } = this.calParams;

    const primary = [];
    const fallback = [];
    const highRankExtras = [];
    const lowRankExtras = [];

    for (const a of anchors) {
      const lr = Number(a.live_rank);
      const sc = Number(a.score);
      if (!Number.isFinite(lr) || !Number.isFinite(sc) || lr < 1 || sc <= 0) continue;
      const seg = a.segment || this.inferSegment(sc);
      if (!this.jpCurves[seg] || !this.segments[seg]) continue;
      const item = { lr, sc, seg };
      if (lr >= minLiveRank && lr <= maxLiveRank) {
        primary.push(item);
      } else {
        fallback.push(item);
        if (lr < minLiveRank) {
          highRankExtras.push(item);
        } else if (lr > maxLiveRank && lr <= 120000) {
          lowRankExtras.push(item);
        }
      }
    }

    const useFallback = primary.length === 0;
    const chosenAnchors = useFallback ? fallback : primary;
    if (chosenAnchors.length === 0) {
      return this;
    }

    const globItems = [];
    const bySeg = {};
    const segObsMeta = {};
    const localRawBySeg = {};

    const evaluateAnchor = ({ lr, sc, seg }, isPrimary) => {
      const { logFinalRank, sigmaProg } = this.projectFinalLogRank(hoursLeft, lr);
      const sigEff =
        useFallback && !isPrimary
          ? Math.sqrt(sigmaProg * sigmaProg + 0.14 * 0.14)
          : sigmaProg;
      const deltaS = this.computeDeltaScore(seg, 0);
      const { logRank: logJpR } = evalScoreCurve(this.jpCurves[seg], sc - deltaS);
      const priorLogR = this._mapJpLogToPriorLog(logJpR);
      return {
        lr,
        sc,
        seg,
        priorLogR,
        delta: logFinalRank - priorLogR,
        impFinalRank: Math.exp(logFinalRank),
        sigEff,
        isPrimary,
      };
    };

    for (const raw of chosenAnchors) {
      const ev = evaluateAnchor(raw, !useFallback);
      const wPt = (1.0 / (ev.sigEff * ev.sigEff)) * Math.sqrt(Math.min(ev.lr, 12000.0) / 1000.0);

      if (!bySeg[ev.seg]) bySeg[ev.seg] = [];
      bySeg[ev.seg].push({ delta: ev.delta, wPt, sig: ev.sigEff });

      if (!localRawBySeg[ev.seg]) localRawBySeg[ev.seg] = [];
      localRawBySeg[ev.seg].push(ev);

      if (!segObsMeta[ev.seg]) {
        segObsMeta[ev.seg] = {
          maxImpRank: ev.impFinalRank,
          minImpRank: ev.impFinalRank,
          minLiveRank: ev.lr,
        };
      } else {
        segObsMeta[ev.seg].maxImpRank = Math.max(segObsMeta[ev.seg].maxImpRank, ev.impFinalRank);
        segObsMeta[ev.seg].minImpRank = Math.min(segObsMeta[ev.seg].minImpRank, ev.impFinalRank);
        segObsMeta[ev.seg].minLiveRank = Math.min(segObsMeta[ev.seg].minLiveRank, ev.lr);
      }

      const curve = this.jpCurves[ev.seg];
      const nPts = curve.n_points ?? (curve.x ? curve.x.length : 0);
      if (nPts >= minJpPointsForGlobal) {
        globItems.push({ delta: ev.delta, wPt, sig: ev.sigEff });
      }
    }

    // 500? ?? ?? ?? ??? ??/12k ???? ???? ?? ???? ?? ???? ??
    if (!useFallback && highRankExtras.length > 0) {
      for (const raw of highRankExtras) {
        const ev = evaluateAnchor(raw, false);
        if (!localRawBySeg[ev.seg]) localRawBySeg[ev.seg] = [];
        localRawBySeg[ev.seg].push(ev);
      }
    }

    // 20,000위 초과 하위 앵커(예: 55,000위 골드)는 전역/플래 스케일에 영향 없이 국소 노드에만 격리 반영
    const tailVarBySeg = {};
    if (!useFallback && lowRankExtras.length > 0) {
      const hClamp = clamp(hoursLeft, 0, 144);
      const tailLogGrowth = Math.min(0.25, 0.00108 * hClamp);
      const tailSig = Math.max(0.025, Math.min(0.14, 0.012 + 0.0009 * hClamp));
      for (const raw of lowRankExtras) {
        const logFinalRank = Math.log(Math.max(1, raw.lr)) + tailLogGrowth;
        const deltaS = this.computeDeltaScore(raw.seg, 0);
        const { logRank: logJpR } = evalScoreCurve(this.jpCurves[raw.seg], raw.sc - deltaS);
        const priorLogR = this._mapJpLogToPriorLog(logJpR);
        const ev = {
          lr: raw.lr,
          sc: raw.sc,
          seg: raw.seg,
          priorLogR,
          delta: logFinalRank - priorLogR,
          impFinalRank: Math.exp(logFinalRank),
          sigEff: tailSig,
          isPrimary: false,
          isTail: true,
        };
        if (!localRawBySeg[ev.seg]) localRawBySeg[ev.seg] = [];
        localRawBySeg[ev.seg].push(ev);
        tailVarBySeg[ev.seg] = tailSig * tailSig;
      }
    }

    const weightedAvg = (items, key) => {
      let num = 0;
      let den = 0;
      for (const it of items) {
        num += it[key] * it.wPt;
        den += it.wPt;
      }
      return den > 0 ? num / den : 0;
    };

    const sp2 = sigmaPrior * sigmaPrior;
    let ebGlob = 0;
    let deltaGlob = 0;
    let varGlobPost = sp2;

    if (globItems.length > 0) {
      const deltaGlobRaw = weightedAvg(globItems, "delta");
      const sigGlob = weightedAvg(globItems, "sig");
      ebGlob = sp2 / (sp2 + sigGlob * sigGlob);
      deltaGlob = ebGlob * deltaGlobRaw;
      varGlobPost = (1.0 - ebGlob) * sp2;
    }

    this.defaultLogScale = unobsShrink * deltaGlob;
    this.defaultVarPost =
      unobsShrink * unobsShrink * varGlobPost +
      (1.0 - unobsShrink * unobsShrink) * sp2;

    const scaleBySeg = {};
    const ebList = [];
    const tau2 = tauSeg * tauSeg;

    for (const [seg, items] of Object.entries(bySeg)) {
      const dSegRaw = weightedAvg(items, "delta");
      const sigSeg = weightedAvg(items, "sig");
      const wSeg = tau2 / (tau2 + sigSeg * sigSeg);
      const dSeg = (1.0 - wSeg) * deltaGlob + wSeg * dSegRaw;
      this.logScaleBySeg[seg] = dSeg;
      this.segVarPost[seg] =
        wSeg * sigSeg * sigSeg + (1.0 - wSeg) * (1.0 - wSeg) * varGlobPost;
      scaleBySeg[seg] = Math.exp(dSeg);
      ebList.push(Math.max(ebGlob, wSeg));
    }

    for (const [tSeg, tVar] of Object.entries(tailVarBySeg)) {
      if (!Object.prototype.hasOwnProperty.call(this.segVarPost, tSeg)) {
        this.segVarPost[tSeg] = tVar;
      }
    }

    // ????? ?? ?? ?? ?? (?? primary ??? ?? ??? 100% ??, ??/??? ??? PAVA ?? ??)
    const segLocalNodes = {};
    for (const [seg, rawList] of Object.entries(localRawBySeg)) {
      const dBase = Object.prototype.hasOwnProperty.call(this.logScaleBySeg, seg)
        ? this.logScaleBySeg[seg]
        : this.defaultLogScale;
      const sorted = rawList.slice().sort((a, b) => a.priorLogR - b.priorLogR);

      // ??? ??-?? ?? ??
      const merged = [];
      for (const item of sorted) {
        const w = 1.0 / (item.sigEff * item.sigEff);
        if (merged.length > 0 && Math.abs(item.priorLogR - merged[merged.length - 1].x) < 0.06) {
          const prev = merged[merged.length - 1];
          const wNew = prev.w + w;
          prev.x = (prev.x * prev.w + item.priorLogR * w) / wNew;
          prev.delta = (prev.delta * prev.w + item.delta * w) / wNew;
          prev.w = wNew;
          prev.sig = Math.max(0.025, 1.0 / Math.sqrt(wNew));
          prev.allPrimary = prev.allPrimary && item.isPrimary;
        } else {
          merged.push({
            x: item.priorLogR,
            delta: item.delta,
            w,
            sig: item.sigEff,
            allPrimary: item.isPrimary,
            d: dBase,
          });
        }
      }

      if (merged.length === 1 && merged[0].allPrimary) {
        merged[0].d = dBase;
      } else {
        for (const node of merged) {
          const extraStd = this._highRankExtraStd(node.x);
          const tailTau = !node.allPrimary && node.x > Math.log(25000.0) ? 0.40 : 0.22;
          const tauLoc = Math.max(tauSeg, tailTau, extraStd);
          const wLoc = (tauLoc * tauLoc) / (tauLoc * tauLoc + node.sig * node.sig);
          node.d = (1.0 - wLoc) * dBase + wLoc * node.delta;
        }
        // PAVA ??? ?? (?? ??? minSlope = 0.20)
        const minSlope = 0.2;
        const blocks = merged.map((n, idx) => ({
          start: idx,
          end: idx,
          w: n.w,
          val: n.x + n.d - minSlope * n.x,
        }));
        let bi = 0;
        while (bi < blocks.length - 1) {
          if (blocks[bi].val > blocks[bi + 1].val) {
            const wSum = blocks[bi].w + blocks[bi + 1].w;
            const vAvg = (blocks[bi].w * blocks[bi].val + blocks[bi + 1].w * blocks[bi + 1].val) / wSum;
            blocks.splice(bi, 2, {
              start: blocks[bi].start,
              end: blocks[bi + 1].end,
              w: wSum,
              val: vAvg,
            });
            if (bi > 0) bi--;
          } else {
            bi++;
          }
        }
        for (const blk of blocks) {
          for (let k = blk.start; k <= blk.end; k++) {
            merged[k].d = blk.val + minSlope * merged[k].x - merged[k].x;
          }
        }
      }

      segLocalNodes[seg] = merged.map((n) => ({ x: n.x, d: n.d, sig: n.sig }));
      if (!Object.prototype.hasOwnProperty.call(scaleBySeg, seg)) {
        scaleBySeg[seg] = Math.exp(merged[0].d);
      }
    }

    this.segLocalNodes = segLocalNodes;
    this.segObsMeta = segObsMeta;

    // 전 구간 앵커 공백 거리 계산용 priorLogR 목록 수집
    const allPriorLogs = [];
    const segPriorLogs = {};
    for (const [segKey, nodes] of Object.entries(segLocalNodes)) {
      const xs = nodes.map((n) => n.x).sort((a, b) => a - b);
      segPriorLogs[segKey] = xs;
      for (const x of xs) allPriorLogs.push(x);
    }
    allPriorLogs.sort((a, b) => a - b);
    this.allAnchorPriorLogs = allPriorLogs;
    this.segAnchorPriorLogs = segPriorLogs;

    // D2-Fine 세그먼트 분리 실시간 CDF 활성화 판정
    const optCdf = options && options.liveCdf ? options.liveCdf : null;
    const hasGrowth = Boolean(
      this.d2Growth &&
        Array.isArray(this.d2Growth.hours) &&
        this.d2Growth.hours.length >= 2 &&
        Array.isArray(this.d2Growth.log_ranks) &&
        this.d2Growth.log_ranks.length >= 2
    );
    const hasCdf = Boolean(
      optCdf && optCdf.segments && Object.keys(optCdf.segments).length > 0
    );
    this.activeLiveCdf = hasGrowth && hasCdf ? optCdf : null;
    const hybridActive = Boolean(this.activeLiveCdf);

    const meanEb = ebList.length > 0
      ? ebList.reduce((a, b) => a + b, 0) / ebList.length
      : ebGlob;

    this.calibrationSummary = {
      mode: hybridActive
        ? "live_d2_fine_hybrid"
        : useFallback
          ? "live_fallback"
          : "live_hierarchical_eb",
      hoursLeft,
      ebWeight: meanEb,
      globalScale: Math.exp(deltaGlob),
      defaultScale: Math.exp(this.defaultLogScale),
      scaleBySeg,
      usedAnchors: chosenAnchors.length + (!useFallback ? highRankExtras.length : 0),
      hasHighRankAnchor: highRankExtras.length > 0,
      hybridActive,
      hybridSegments: hybridActive ? Object.keys(this.activeLiveCdf.segments).length : 0,
      liveCdfTotal: hybridActive ? Number(this.activeLiveCdf.total_count || 0) : 0,
    };
    return this;
  }

  /** D2-Fine 72구간 × 시점 성장률 테이블 쌍선형 보간 */
  _evalD2Growth(hoursLeft, logLiveRank) {
    const tbl = this.d2Growth;
    if (!tbl || !tbl.hours || !tbl.log_ranks) return null;
    const hs = tbl.hours;
    const xs = tbl.log_ranks;
    const nH = hs.length;
    const nX = xs.length;

    const hClamped = clamp(hoursLeft, hs[0], hs[nH - 1]);
    let hi = 0;
    while (hi < nH - 2 && hs[hi + 1] < hClamped) hi++;
    const th = hs[hi + 1] > hs[hi] ? (hClamped - hs[hi]) / (hs[hi + 1] - hs[hi]) : 0;

    const xClamped = clamp(logLiveRank, xs[0], xs[nX - 1]);
    let xi = 0;
    while (xi < nX - 2 && xs[xi + 1] < xClamped) xi++;
    const tx = xs[xi + 1] > xs[xi] ? (xClamped - xs[xi]) / (xs[xi + 1] - xs[xi]) : 0;

    const bilerp = (mat) => {
      const v00 = mat[hi][xi];
      const v01 = mat[hi][xi + 1];
      const v10 = mat[hi + 1][xi];
      const v11 = mat[hi + 1][xi + 1];
      const v0 = v00 + tx * (v01 - v00);
      const v1 = v10 + tx * (v11 - v10);
      return v0 + th * (v1 - v0);
    };

    const logGrowth = Math.max(0, bilerp(tbl.mean_growth));
    let sigma = Math.max(0.025, bilerp(tbl.sigma_growth));
    // 그리드 외삽 구간(10위 미만 또는 12,000위 초과)은 불확실성 완만 확대
    if (logLiveRank < xs[0]) {
      sigma = Math.sqrt(sigma * sigma + Math.pow(0.08 * (xs[0] - logLiveRank), 2));
    } else if (logLiveRank > xs[nX - 1]) {
      sigma = Math.sqrt(sigma * sigma + Math.pow(0.10 * (logLiveRank - xs[nX - 1]), 2));
    }
    return { logGrowth, sigma };
  }

  /** 세그먼트 분리 실시간 CDF에서 점수 -> 현재 누적 등수 & 10초 버킷 양자화 폭 조회 */
  /** 일섭 fine_curve(동점 블록 보존)에서 score의 { mid, lo, hi } 등수 조회 */
  _evalJpFineRank(jpSeg, score) {
    const s = jpSeg.s;
    const rLo = jpSeg.r_lo;
    const rHi = jpSeg.r_hi;
    const n = s.length;
    if (n === 0) return null;
    if (score >= s[n - 1]) {
      return { mid: 0.5 * (rLo[n - 1] + rHi[n - 1]), lo: rLo[n - 1], hi: rHi[n - 1] };
    }
    if (score <= s[0]) {
      return { mid: 0.5 * (rLo[0] + rHi[0]), lo: rLo[0], hi: rHi[0] };
    }
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (s[mid] < score) lo = mid + 1;
      else hi = mid;
    }
    const idx = lo;
    if (Math.abs(s[idx] - score) < 1e-6) {
      return { mid: 0.5 * (rLo[idx] + rHi[idx]), lo: rLo[idx], hi: rHi[idx] };
    }
    const s0 = s[idx - 1];
    const s1 = s[idx];
    const t = s1 > s0 ? (score - s0) / (s1 - s0) : 0;
    const rVal = rLo[idx - 1] + t * (rHi[idx] - rLo[idx - 1]);
    return { mid: rVal, lo: rVal, hi: rVal };
  }

  /** M3-Tight 정밀 경계 CDF + 일섭 fine_curve 형상 서브버킷 De-binning */
  _evalLiveCdfForSegment(score, seg) {
    const cdf = this.activeLiveCdf;
    if (!cdf || !cdf.segments || !cdf.segments[seg]) return null;
    const d = cdf.segments[seg];
    const scores = d.scores; // 오름차순 (M3-Tight 정밀 경계)
    const ranks = d.ranks;   // 내림차순
    const n = scores.length;
    if (n < 2) return null;

    const sps = this.computeScorePerSecSum(seg) || 1440;
    const minS = scores[0];
    const maxS = scores[n - 1];
    const lowerTol = 12 * sps;
    const upperTol = 30 * sps;

    if (score < minS - lowerTol || score > maxS + upperTol) {
      return null;
    }

    let liveRank;
    let binLogWidth = 0;
    let quantStd = 0.03;
    let steepnessPerSec = 0;
    let extraSig = 0;
    let inSupport = true;
    let debinnedByJp = false;

    if (score <= minS) {
      inSupport = false;
      const gapSec = (minS - score) / sps;
      const slope = Math.max(
        0.01,
        Math.log(Math.max(2, ranks[0]) / Math.max(1, ranks[Math.min(1, n - 1)])) /
          Math.max(1, (scores[Math.min(1, n - 1)] - scores[0]) / sps)
      );
      liveRank = ranks[0] * Math.exp(Math.min(0.4, slope * gapSec));
      extraSig = 0.08 + 0.025 * gapSec;
      quantStd = 0.05;
    } else if (score >= maxS) {
      inSupport = false;
      const gapSec = (score - maxS) / sps;
      liveRank = Math.max(d.base_rank + 1, ranks[n - 1]);
      extraSig = 0.05 + 0.01 * gapSec;
      quantStd = 0.04;
    } else {
      let lo = 0;
      let hi = n - 2;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (scores[mid] <= score) lo = mid;
        else hi = mid - 1;
      }
      const s0 = scores[lo];
      const s1 = scores[lo + 1];
      const r0 = ranks[lo];     // 낮은 점수(큰 등수)
      const r1 = ranks[lo + 1]; // 높은 점수(작은 등수)

      binLogWidth = Math.abs(Math.log(Math.max(1, r0) / Math.max(1, r1)));
      const secSpan = Math.max(2.0, (s1 - s0) / sps);
      steepnessPerSec = binLogWidth / secSpan;

      if (r0 <= r1 + 0.5 || s1 <= s0 + 1e-6) {
        liveRank = 0.5 * (r0 + r1);
        quantStd = 0.03;
      } else {
        const uLin = (s1 - score) / (s1 - s0);
        const jpSeg = this.jpFineSegs && this.jpFineSegs[seg] ? this.jpFineSegs[seg] : null;
        if (jpSeg && Array.isArray(jpSeg.s) && jpSeg.s.length >= 2) {
          const jrTop = this._evalJpFineRank(jpSeg, s1);
          const jrBot = this._evalJpFineRank(jpSeg, s0);
          const jrCur = this._evalJpFineRank(jpSeg, score);
          if (jrTop && jrBot && jrCur && jrBot.mid > jrTop.mid + 5.0) {
            const uJp = clamp((jrCur.mid - jrTop.mid) / (jrBot.mid - jrTop.mid), 0, 1);
            const uMix = 0.88 * uJp + 0.12 * uLin;
            liveRank = r1 + uMix * (r0 - r1);
            const tieFrac = Math.max(0, (jrCur.hi - jrCur.lo) / (jrBot.mid - jrTop.mid));
            const rSpanHi = r1 + Math.min(1, uMix + 0.5 * tieFrac) * (r0 - r1);
            const rSpanLo = r1 + Math.max(0, uMix - 0.5 * tieFrac) * (r0 - r1);
            const tieSig =
              (Math.log(Math.max(1, rSpanHi)) - Math.log(Math.max(1, rSpanLo))) / Math.sqrt(12);
            quantStd = Math.max(0.03, Math.sqrt(tieSig * tieSig + Math.pow(0.055 * binLogWidth, 2)));
            debinnedByJp = true;
          }
        }
        if (!debinnedByJp) {
          liveRank = r1 + uLin * (r0 - r1);
          quantStd = Math.max(0.03, 0.24 * binLogWidth);
        }
      }
    }

    return {
      liveRank: Math.max(1, liveRank),
      binLogWidth,
      quantStd,
      steepnessPerSec,
      extraSig,
      inSupport,
      debinnedByJp,
      baseRank: Number(d.base_rank || 0),
      segCount: Number(d.count || 0),
    };
  }

  /** 루나틱 등 상위 세그먼트의 최종 총 클리어 인원(절벽 경계) 로그-분포 추정 */
  _evalCliffFinalLog(seg) {
    const cdf = this.activeLiveCdf;
    if (!cdf || !cdf.segments || !cdf.segments[seg] || !this.d2Growth) return null;
    const d = cdf.segments[seg];
    const totLive = Number(cdf.total_count || 0);
    const segEndRank = Number(d.base_rank || 0) + Number(d.count || 0);
    if (segEndRank <= 0 || totLive <= 0 || segEndRank >= totLive * 0.96) {
      return null;
    }
    const logEnd = Math.log(Math.max(1, segEndRank));
    const effHours = Number.isFinite(this.hoursLeft) ? this.hoursLeft : Number(cdf.hours_left || 0);
    const g = this._evalD2Growth(effHours, logEnd);
    if (!g) return null;
    return {
      muCliff: logEnd + g.logGrowth,
      sigmaCliff: Math.sqrt(g.sigma * g.sigma + 0.04 * 0.04),
    };
  }

  /** Model A 로그-순위 분포 (D2-Fine 활성 시 전 구간 앵커 공백 분산 + 기울기 반환) */
  _initGapExtrapolation() {
    const valid = (this.orderedSegments || []).filter(
      (s) => this.jpCurves[s] && this.segments?.[s]
    );
    for (let i = 0; i < valid.length - 1; i++) {
      const seg = valid[i];
      const nextSeg = valid[i + 1];
      const curve = this.jpCurves[seg];
      const nextCurve = this.jpCurves[nextSeg];
      const segMeta = this.segments[seg];
      if (!curve?.c || curve.c.length === 0 || !(curve.max_score > curve.min_score)) {
        continue;
      }
      const gapRanks = (nextCurve.best_rank || 0) - (curve.worst_rank || 0);
      const gapRatio = (nextCurve.best_rank || 0) / Math.max(1, curve.worst_rank || 1);
      // 진짜 난이도 종료선(예: 12,890위, 24,866위)을 보호하고,
      // 고정 정시컷 표본 앵커(1,000단위 배수)에서 바닥 여력이 남은 채 끊긴 미관측 공백만 하향 외삽 허용
      const worstRank = Math.round(curve.worst_rank || 0);
      const isRoundSampleAnchor = worstRank >= 10000 && worstRank % 1000 === 0;
      const segSpan = Math.max(1, (segMeta.max_score || 0) - (segMeta.floor_score || 0));
      const scoreFrac = ((curve.min_score || 0) - (segMeta.floor_score || 0)) / segSpan;
      if (isRoundSampleAnchor && scoreFrac >= 0.25 && gapRanks >= 1000 && gapRatio >= 1.25) {
        const endEval = evalPchipRaw(curve.x, curve.c, curve.min_score);
        const avgSlope =
          (Math.log(Math.max(1, curve.best_rank)) - Math.log(Math.max(1, curve.worst_rank))) /
          Math.max(1, curve.max_score - curve.min_score);
        const leftSlope =
          Number.isFinite(endEval.slope) && endEval.slope < -1e-9 ? endEval.slope : avgSlope;
        if (Number.isFinite(leftSlope) && leftSlope < -1e-9) {
          const gapMaxRank = Math.max(curve.worst_rank, nextCurve.best_rank - 1);
          const logDiff =
            Math.log(Math.max(1, gapMaxRank)) - Math.log(Math.max(1, curve.worst_rank));
          const extrapMin = Math.max(
            segMeta.floor_score,
            curve.min_score + logDiff / leftSlope
          );
          curve.left_slope = leftSlope;
          curve.gap_max_rank = gapMaxRank;
          curve.gap_min_score = Math.min(curve.min_score, extrapMin);
        }
      }
    }
    // 하위 난이도가 상위 난이도 클리어 인원(절벽) 위로 역전 외삽되지 않도록 상한 등수 잠금
    for (let i = 0; i < valid.length; i++) {
      const curve = this.jpCurves[valid[i]];
      if (i === 0) {
        curve.min_allowed_rank = 1;
      } else {
        const prevCurve = this.jpCurves[valid[i - 1]];
        const prevWorst = prevCurve?.gap_max_rank ?? prevCurve?.worst_rank ?? 1;
        curve.min_allowed_rank = Math.max(1, prevWorst + 1);
      }
    }
  }

  _evalUnobsSegmentLogJp(score, seg) {
    const lk = this.jpRankLookup;
    if (lk && Array.isArray(lk.scores) && lk.scores.length >= 2 && score >= lk.min_score) {
      const eq = this.getJpEquivalentRank(score, seg);
      if (eq && eq.rank) {
        return { logJpR: Math.log(Math.max(1, eq.rank)), jpSlope: 0, extraStd: 0.04 };
      }
    }

    const validSegs = this.orderedSegments.filter((s) => this.jpCurves[s]);
    if (validSegs.length === 0) {
      return { logJpR: Math.log(100000), jpSlope: 0, extraStd: 0.25 };
    }
    const segIdx = this.orderedSegments.indexOf(seg);
    let upper = null;
    let lower = null;
    for (const s of validSegs) {
      const si = this.orderedSegments.indexOf(s);
      if (segIdx >= 0) {
        if (si < segIdx) upper = this.jpCurves[s];
        else if (si > segIdx && !lower) lower = this.jpCurves[s];
      } else {
        const c = this.jpCurves[s];
        if (c.min_score >= score) upper = c;
        else if (c.max_score <= score && !lower) lower = c;
      }
    }

    if (upper && lower) {
      const sHi = upper.min_score;
      const rHi = Math.max(1, upper.worst_rank);
      const sLo = lower.max_score;
      const rLo = Math.max(rHi, lower.best_rank);
      const logHi = Math.log(rHi);
      const logLo = Math.log(rLo);
      if (sHi > sLo) {
        const t = clamp((sHi - score) / (sHi - sLo), 0, 1);
        const logJpR = logHi + t * (logLo - logHi);
        const jpSlope = -(logLo - logHi) / (sHi - sLo);
        return { logJpR, jpSlope, extraStd: 0.14 };
      }
      return { logJpR: 0.5 * (logHi + logLo), jpSlope: 0, extraStd: 0.14 };
    }
    if (upper) {
      return { logJpR: Math.log(Math.max(1, upper.worst_rank)), jpSlope: 0, extraStd: 0.18 };
    }
    return { logJpR: Math.log(Math.max(1, lower.best_rank)), jpSlope: 0, extraStd: 0.18 };
  }

  _evalModelALog(score, seg) {
    const curve = this.jpCurves[seg];
    let logJpR;
    let jpSlope;
    let unobsExtraStd = 0;
    if (curve) {
      const deltaS = this.computeDeltaScore(seg, 0);
      const ev = evalScoreCurve(curve, score - deltaS);
      logJpR = ev.logRank;
      jpSlope = ev.slope;
    } else {
      const fb = this._evalUnobsSegmentLogJp(score, seg);
      logJpR = fb.logJpR;
      jpSlope = fb.jpSlope;
      unobsExtraStd = fb.extraStd;
    }
    const priorLogR = this._mapJpLogToPriorLog(logJpR);
    const base = this._evalFromPriorLog(priorLogR, seg);
    let sigma = unobsExtraStd > 0
      ? Math.sqrt(base.sigma * base.sigma + unobsExtraStd * unobsExtraStd)
      : base.sigma;

    if (this.activeLiveCdf) {
      const localXs = this.segLocalNodes?.[seg]?.length
        ? this.segLocalNodes[seg].map((n) => n.x)
        : null;
      const xs = localXs
        ? localXs
        : this.segAnchorPriorLogs?.[seg]?.length
          ? this.segAnchorPriorLogs[seg]
          : this.allAnchorPriorLogs || [];
      let dMin = Infinity;
      for (const ax of xs) {
        const dist = Math.abs(priorLogR - ax);
        if (dist < dMin) dMin = dist;
      }
      if (Number.isFinite(dMin) && dMin > 0.25) {
        const gapStd = Math.min(0.45, 0.22 * (dMin - 0.25));
        sigma = Math.sqrt(sigma * sigma + gapStd * gapStd);
      } else if (!Number.isFinite(dMin)) {
        sigma = Math.sqrt(sigma * sigma + 0.28 * 0.28);
      }
    }
    // 순수 Model A(사전/비CDF) 급경사 구간에서 수평 Δt 불확실성 전파 반영 (앵커 인접 시 감쇠)
    if (!this.activeLiveCdf && Number.isFinite(jpSlope) && jpSlope !== 0) {
      const sps = this.computeScorePerSecSum(seg) || 1440;
      const effBeta = this.gaRankMap ? 1.0 : (this.model.beta ?? 1.0);
      const steepPerSec = Math.abs(jpSlope) * effBeta * sps;
      const dtSec = this.gaRankMap ? 0.6 : 2.0;
      let anchorDamp = 1.0;
      if ((this.activeAnchors?.length || 0) > 0) {
        const nodes = this.segLocalNodes?.[seg];
        let dMin = Infinity;
        if (nodes && nodes.length > 0) {
          for (const n of nodes) {
            const dist = Math.abs(priorLogR - n.x);
            if (dist < dMin) dMin = dist;
          }
        }
        const rho = Number.isFinite(dMin) ? Math.exp(-0.5 * Math.pow(dMin / 0.60, 2)) : 0.0;
        anchorDamp = 1.0 - 0.85 * rho;
      }
      const dtRankStd = Math.min(0.55, steepPerSec * dtSec * anchorDamp);
      if (dtRankStd > 0) {
        sigma = Math.sqrt(sigma * sigma + dtRankStd * dtRankStd);
      }
    }

    return { segment: seg, mu: base.mu, sigma, priorLogR, jpSlope: Number.isFinite(jpSlope) ? jpSlope : 0 };
  }

  /** 점수에 대한 사후 로그-순위 분포 { segment, mu, sigma } (Model A + D2-Fine M3-Tight 하이브리드) */
  predictLogDistribution(score, segment = null) {
    const seg = segment || this.inferSegment(score);
    const modA = this._evalModelALog(score, seg);

    if (!this.activeLiveCdf || !this.d2Growth) {
      return { segment: seg, mu: modA.mu, sigma: modA.sigma };
    }

    const cdfEval = this._evalLiveCdfForSegment(score, seg);
    if (!cdfEval) {
      return { segment: seg, mu: modA.mu, sigma: modA.sigma };
    }

    const logLiveR = Math.log(Math.max(1, cdfEval.liveRank));
    const effHours = Number.isFinite(this.hoursLeft)
      ? this.hoursLeft
      : Number(this.activeLiveCdf.hours_left || 0);
    const growth = this._evalD2Growth(effHours, logLiveR);
    if (!growth) {
      return { segment: seg, mu: modA.mu, sigma: modA.sigma };
    }

    const muD1 = Math.max(0, logLiveR + growth.logGrowth);
    const quantStd = Number.isFinite(cdfEval.quantStd)
      ? cdfEval.quantStd
      : 0.24 * cdfEval.binLogWidth;
    const varD1 =
      growth.sigma * growth.sigma +
      quantStd * quantStd +
      cdfEval.extraSig * cdfEval.extraSig;

    // 급경사 밀집 구간(토먼트 등)에서 Model A의 수평 Δt 시프트 오차 전파 분산 반영
    const sps = this.computeScorePerSecSum(seg) || 1440;
    const steepRate = Math.max(Math.abs(modA.jpSlope || 0) * sps, cdfEval.steepnessPerSec || 0);
    const dtRankStd = cdfEval.inSupport ? Math.min(1.2, steepRate * 2.8) : 0;
    const varA = Math.max(1e-6, modA.sigma * modA.sigma + dtRankStd * dtRankStd);

    const precA = 1.0 / varA;
    const precD = 1.0 / Math.max(1e-6, varD1);
    const wD = precD / (precA + precD);

    let mu = (1.0 - wD) * modA.mu + wD * muD1;
    // 두 모델 간 불일치 분산항(혼합 가우시안 분산) 반영
    const varFused = 1.0 / (precA + precD) + wD * (1.0 - wD) * Math.pow(modA.mu - muD1, 2);
    const sigma = Math.sqrt(Math.max(1e-6, varFused));

    if (cdfEval.inSupport && mu < logLiveR) {
      mu = logLiveR;
    }

    return { segment: seg, mu, sigma, hybridWeightD1: wD };
  }

  /**
   * 동일 점수 기준 일섭(JP) 환산 순위 계산 (Plana Stats 실측 테이블 우선 + 범위 밖 jpCurves 폴백)
   */
  getJpEquivalentRank(score, segment = null) {
    const seg = segment || this.inferSegment(score);
    const validSegs = this.orderedSegments.filter((s) => this.jpCurves[s]);
    const lk = this.jpRankLookup;

    // 1) Plana Stats 전수 실측 테이블 우선 조회 (1 ~ lk.max_rank 범위)
    if (lk && Array.isArray(lk.scores) && Array.isArray(lk.ranks) && lk.scores.length >= 2) {
      const scores = lk.scores;
      const ranks = lk.ranks;
      const m = scores.length;
      const topSeg = validSegs[0] || seg;

      if (score > lk.max_score && (lk.min_rank ?? 1) <= 1) {
        const sps = this.computeScorePerSecSum(topSeg) || 1440;
        const diffPts = score - lk.max_score;
        return {
          status: "above_top",
          rank: 1,
          rankMin: 1,
          rankMax: 1,
          segment: topSeg,
          diffPts,
          diffSec: diffPts / sps,
          source: "plana_stats",
          maxCoveredRank: lk.max_rank,
        };
      }

      if (score >= lk.min_score) {
        let lo = 0;
        let hi = m - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (scores[mid] > score) lo = mid + 1;
          else hi = mid;
        }
        if (scores[lo] === score) {
          const rMin = ranks[lo];
          let k = lo;
          while (k + 1 < m && scores[k + 1] === score) k++;
          const rMax = ranks[k];
          return {
            status: rMax > rMin ? "tie" : "exact",
            rank: Math.round((rMin + rMax) / 2),
            rankMin: rMin,
            rankMax: rMax,
            segment: seg,
            diffSec: 0,
            source: "plana_stats",
            maxCoveredRank: lk.max_rank,
          };
        }
        if (lo === 0) {
          return {
            status: "exact",
            rank: ranks[0],
            rankMin: ranks[0],
            rankMax: ranks[0],
            segment: seg,
            diffSec: 0,
            source: "plana_stats",
            maxCoveredRank: lk.max_rank,
          };
        }
        const sHi = scores[lo - 1];
        const rHi = ranks[lo - 1];
        const sLo = scores[lo];
        const rLo = ranks[lo];
        const t = sHi > sLo ? (sHi - score) / (sHi - sLo) : 0;
        const rEst = Math.max(1, Math.round(rHi + t * (rLo - rHi)));
        return {
          status: "exact",
          rank: rEst,
          rankMin: rEst,
          rankMax: rEst,
          segment: seg,
          diffSec: 0,
          source: "plana_stats",
          maxCoveredRank: lk.max_rank,
        };
      }
    }

    // 2) 실측 범위 밖(하위권) 또는 Plana 테이블 미보유 시즌: 기존 jpCurves 폴백
    if (validSegs.length === 0) {
      return { status: "unavailable", rank: null, segment: seg, diffSec: 0, source: "none" };
    }
    const minFloorRank = lk && Number.isFinite(lk.max_rank) ? lk.max_rank + 1 : 1;
    const topSeg = validSegs[0];
    const botSeg = validSegs[validSegs.length - 1];
    const topCurve = this.jpCurves[topSeg];
    const botCurve = this.jpCurves[botSeg];

    if (score > topCurve.max_score && (topCurve.best_rank ?? 999) <= 1) {
      const sps = this.computeScorePerSecSum(topSeg) || 1440;
      const diffPts = score - topCurve.max_score;
      return {
        status: "above_top",
        rank: 1,
        segment: topSeg,
        diffPts,
        diffSec: diffPts / sps,
        source: "jp_curve",
      };
    }

    const curve = this.jpCurves[seg];
    if (!curve) {
      const idx = this.orderedSegments.indexOf(seg);
      let upper = null;
      let lower = null;
      for (const s of validSegs) {
        const si = this.orderedSegments.indexOf(s);
        if (si < idx) upper = s;
        else if (si > idx && lower === null) lower = s;
      }
      if (upper) {
        return {
          status: "below_bottom",
          rank: Math.max(minFloorRank, Math.round(this.jpCurves[upper].worst_rank)),
          segment: upper,
          diffSec: 0,
          source: "jp_curve",
        };
      }
      if (lower) {
        return {
          status: "above_seg",
          rank: Math.max(minFloorRank, Math.round(this.jpCurves[lower].best_rank)),
          segment: lower,
          diffSec: 0,
          source: "jp_curve",
        };
      }
      return { status: "unavailable", rank: null, segment: seg, diffSec: 0, source: "none" };
    }

    if (seg === botSeg && score < botCurve.min_score && !(botCurve.gap_max_rank && botCurve.left_slope < -1e-12)) {
      return {
        status: "below_bottom",
        rank: Math.max(minFloorRank, Math.round(botCurve.worst_rank)),
        segment: botSeg,
        diffSec: 0,
        source: "jp_curve",
      };
    }

    const { logRank } = evalScoreCurve(curve, score);
    const rank = Math.max(minFloorRank, Math.round(Math.exp(logRank)));
    return { status: "exact", rank, segment: seg, diffSec: 0, source: "jp_curve" };
  }

  /**
   * 단일 점수 예측: 기준/낙관(10%)/보수(90%) 등수 + 조건부 침수 확률 + 상태 판정
   */
  predictRankDistribution(score, options = {}) {
    const platRank = options.platRank ?? this.raid.plat_rank ?? 12000;
    const currentLiveRank = options.currentLiveRank ?? null;
    const segment = options.segment ?? null;

    const { segment: seg, mu, sigma } = this.predictLogDistribution(score, segment);
    const z90 = normInv(0.9); // ~1.2816

    let medianRank = Math.max(1, Math.exp(mu));
    let optimisticRank = Math.max(1, Math.exp(mu - z90 * sigma));
    let pessimisticRank = Math.max(1, Math.exp(mu + z90 * sigma));

    if (currentLiveRank !== null && currentLiveRank > 0) {
      medianRank = Math.max(medianRank, currentLiveRank);
      optimisticRank = Math.max(optimisticRank, currentLiveRank);
      pessimisticRank = Math.max(pessimisticRank, currentLiveRank);
    }

    let drownProb;
    if (currentLiveRank !== null && currentLiveRank > platRank) {
      drownProb = 1.0;
    } else {
      const pAbovePlat = normSf((Math.log(platRank) - mu) / Math.max(sigma, 1e-6));
      if (currentLiveRank !== null && currentLiveRank > 1) {
        const pAboveLive = normSf((Math.log(currentLiveRank) - mu) / Math.max(sigma, 1e-6));
        drownProb = pAboveLive < 1e-12 ? 1.0 : clamp(pAbovePlat / pAboveLive, 0, 1);
      } else {
        drownProb = clamp(pAbovePlat, 0, 1);
      }
    }

    let status = "침수 유력";
    if (drownProb <= 0.15) status = "플래 안정권";
    else if (drownProb <= 0.40) status = "플래 우세";
    else if (drownProb <= 0.65) status = "침수 경계";

    return {
      score,
      segment: seg,
      medianRank,
      optimisticRank,
      pessimisticRank,
      drownProb,
      status,
      jpEquivalent: this.getJpEquivalentRank(score, seg),
    };
  }

  /**
   * 목표 컷(기본 12,000위)의 낙관 / 기준 / 90% 안전 컷 점수 역산
   */
  predictCutoffBand(targetRank = null, confidence = 0.8) {
    const tRank = targetRank ?? this.raid.plat_rank ?? 12000;
    const z = normInv(0.5 + confidence / 2);
    const targetLogR = Math.log(Math.max(1, tRank));
    const validSegs = this.orderedSegments.filter(
      (s) => this.jpCurves[s] && this.segments[s]
    );
    const seamMargin = this.calParams.seamImpMargin ?? 1.08;

    const getSegBracket = (seg) => {
      const curve = this.jpCurves[seg];
      const segMeta = this.segments[seg];
      const deltaS = this.computeDeltaScore(seg, 0);
      const pSum = this.computeScorePerSecSum(seg);
      const baseMinScore = curve.gap_min_score ?? curve.min_score;
      let lowS = Math.max(
        segMeta.floor_score,
        Math.min(baseMinScore, baseMinScore + deltaS)
      );
      let highS = Math.min(
        segMeta.max_score,
        Math.max(curve.max_score, curve.max_score + Math.max(0, deltaS)) + 40 * pSum
      );
      const cdfSeg = this.activeLiveCdf?.segments?.[seg];
      if (cdfSeg && Array.isArray(cdfSeg.scores) && cdfSeg.scores.length >= 2) {
        lowS = Math.max(segMeta.floor_score, Math.min(lowS, cdfSeg.scores[0]));
        highS = Math.min(segMeta.max_score, Math.max(highS, cdfSeg.scores[cdfSeg.scores.length - 1]));
      }
      return { lowS, highS };
    };

    const solveInSegment = (seg, lowS, highS, zMult) => {
      const obj = (s) => {
        const { mu, sigma } = this.predictLogDistribution(s, seg);
        return mu + zMult * sigma - targetLogR;
      };

      const vHi = obj(highS);
      const vLo = obj(lowS);
      if (vHi >= 0) {
        const curve = this.jpCurves[seg];
        const deltaS = this.computeDeltaScore(seg, 0);
        let snapRaw = Math.max(curve.max_score, curve.max_score + Math.max(0, deltaS));
        const cdfTopSeg = this.activeLiveCdf?.segments?.[seg];
        if (cdfTopSeg && Array.isArray(cdfTopSeg.scores) && cdfTopSeg.scores.length >= 1) {
          snapRaw = Math.max(snapRaw, cdfTopSeg.scores[cdfTopSeg.scores.length - 1]);
        }
        const snapTop = Math.min(this.segments[seg].max_score, snapRaw);
        return { segment: seg, score: Math.max(lowS, Math.min(highS, snapTop)) };
      }
      if (vLo <= 0) {
        return { segment: seg, score: lowS };
      }

      // 64분할 스캔으로 sigma 국소 리플에도 안전한 단조 교차 브래킷 확보
      const N = 64;
      let a = lowS;
      let b = highS;
      let prevS = lowS;
      let prevV = vLo;
      let found = false;
      for (let i = 1; i <= N; i++) {
        const curS = lowS + ((highS - lowS) * i) / N;
        const curV = i === N ? vHi : obj(curS);
        if (prevV >= 0 && curV <= 0) {
          a = prevS;
          b = curS;
          found = true;
          // optimistic(zMult<0)은 가장 낮은 교차점, safe(zMult>0)은 가장 높은 교차점 채택
          if (zMult <= 0) break;
        }
        prevS = curS;
        prevV = curV;
      }
      if (!found) {
        a = lowS;
        b = highS;
      }

      for (let iter = 0; iter < 50; iter++) {
        const mid = 0.5 * (a + b);
        if (obj(mid) > 0) a = mid;
        else b = mid;
      }
      return { segment: seg, score: 0.5 * (a + b) };
    };

    const solveQuantile = (zMult) => {
      if (validSegs.length === 0) {
        return { segment: "", score: 0 };
      }

      const candidates = [];
      let lastSeg = validSegs[validSegs.length - 1];
      let lastScore = this.segments[lastSeg].floor_score;

      for (const seg of validSegs) {
        const curve = this.jpCurves[seg];
        const { lowS, highS } = getSegBracket(seg);

        const dTop = this.predictLogDistribution(highS, seg);
        const dBot = this.predictLogDistribution(lowS, seg);
        const rTopLog = dTop.mu + zMult * dTop.sigma;
        const rBotLog = dBot.mu + zMult * dBot.sigma;

        const priorTopLog = this._mapJpLogToPriorLog(Math.log(Math.max(1, curve.best_rank)));
        const effWorstRank = curve.gap_max_rank ?? curve.worst_rank;
        const priorBotLog = this._mapJpLogToPriorLog(Math.log(Math.max(1, effWorstRank)));
        const bTopEval = this._evalFromPriorLog(priorTopLog, seg);
        const bBotEval = this._evalFromPriorLog(priorBotLog, seg);
        const bTopLog = bTopEval.mu + zMult * bTopEval.sigma;
        const bBotLog = bBotEval.mu + zMult * bBotEval.sigma;

        const cliff = this._evalCliffFinalLog(seg);
        const cliffLogAtZ = cliff ? cliff.muCliff + zMult * cliff.sigmaCliff : null;
        const effReach = cliffLogAtZ !== null
          ? Math.max(rBotLog, bBotLog, cliffLogAtZ)
          : Math.max(rBotLog, bBotLog);

        lastSeg = seg;
        lastScore = lowS;
        if (effReach >= targetLogR) {
          candidates.push({
            seg,
            lowS,
            highS,
            rTopLog,
            rBotLog,
            bTopLog,
            bBotLog,
            cliffLogAtZ,
            sigmaSeg: dBot.sigma,
          });
        }
      }

      if (candidates.length === 0) {
        return { segment: lastSeg, score: lastScore };
      }

      let chosen = candidates[0];
      for (let i = 1; i < candidates.length; i++) {
        const cand = candidates[i];
        if (chosen.cliffLogAtZ !== null && targetLogR > chosen.cliffLogAtZ) {
          chosen = cand;
          continue;
        }
        if (this.gaRankMap && !this.activeLiveCdf) {
          const metaHi = this.segObsMeta[chosen.seg];
          const metaLo = this.segObsMeta[cand.seg];
          const effRankHi = tRank * Math.exp(-zMult * chosen.sigmaSeg);
          const effRankLo = tRank * Math.exp(-zMult * cand.sigmaSeg);
          const hiDirectCovers = Boolean(metaHi && metaHi.maxImpRank >= effRankHi);
          const loDirectNear = Boolean(
            metaLo &&
              metaLo.minLiveRank <= effRankLo &&
              metaLo.minImpRank <= effRankLo * seamMargin
          );
          if (loDirectNear && !hiDirectCovers) {
            chosen = cand;
            continue;
          }
          const seamLogRank = 0.5 * (chosen.bBotLog + cand.bTopLog);
          if (!hiDirectCovers && targetLogR > seamLogRank) {
            chosen = cand;
            continue;
          }
          break;
        }
        const effTopLo = Math.min(cand.rTopLog, cand.bTopLog);
        const effBotHi = Math.max(chosen.rBotLog, chosen.bBotLog);

        if (effTopLo <= targetLogR && targetLogR <= effBotHi) {
          const metaHi = this.segObsMeta[chosen.seg];
          const metaLo = this.segObsMeta[cand.seg];
          const effRankHi = tRank * Math.exp(-zMult * chosen.sigmaSeg);
          const effRankLo = tRank * Math.exp(-zMult * cand.sigmaSeg);

          const hiDirectCovers = Boolean(metaHi && metaHi.maxImpRank >= effRankHi);
          const loDirectNear = Boolean(
            metaLo &&
              metaLo.minLiveRank <= effRankLo &&
              metaLo.minImpRank <= effRankLo * seamMargin
          );

          if (loDirectNear && !hiDirectCovers) {
            chosen = cand;
            continue;
          }
          if (!hiDirectCovers && !loDirectNear) {
            const seamLogRank = 0.5 * (effBotHi + effTopLo);
            if (targetLogR > seamLogRank) {
              chosen = cand;
              continue;
            }
          }
        }
        break;
      }

      return solveInSegment(chosen.seg, chosen.lowS, chosen.highS, zMult);
    };

    const expectedCutoff = solveQuantile(0);
    let optimisticCutoff = solveQuantile(-z);
    let safeCutoff = solveQuantile(+z);

    // 세그먼트 경계 분기 비대칭으로 순서가 역전될 경우 기준 세그먼트 재탐색 및 단조 불변식 보장
    if (optimisticCutoff.score > expectedCutoff.score) {
      const { lowS, highS } = getSegBracket(expectedCutoff.segment);
      const retry = solveInSegment(expectedCutoff.segment, lowS, expectedCutoff.score, -z);
      optimisticCutoff = retry.score <= expectedCutoff.score ? retry : { ...expectedCutoff };
    }
    if (safeCutoff.score < expectedCutoff.score) {
      const { lowS, highS } = getSegBracket(expectedCutoff.segment);
      const retry = solveInSegment(expectedCutoff.segment, expectedCutoff.score, highS, +z);
      safeCutoff = retry.score >= expectedCutoff.score ? retry : { ...expectedCutoff };
    }

    return {
      optimisticCutoff,
      expectedCutoff,
      safeCutoff,
    };
  }

  // ===========================================================================
  // 3. 대결전(GA) 3속성 효율 분석 / 티어업 시뮬레이션 / 안전컷 단축 플랜
  // ===========================================================================
  /**
   * @param {Array<{armor:string, tier:string, score:number}>} clears
   */
  analyzeArmorEfficiency(clears, options = {}) {
    const deltaSec = options.deltaSec ?? 5.0;
    const platRank = options.platRank ?? this.raid.plat_rank ?? 12000;

    const currentCombo = makeComboKey(clears.map((c) => c.tier));
    const totalScore = clears.reduce((acc, c) => acc + c.score, 0);
    const basePred = this.predictRankDistribution(totalScore, {
      platRank,
      segment: currentCombo,
    });

    const rows = clears.map((c) => {
      const tMeta = this.tierMeta[c.tier];
      const pSec = tMeta.score_per_sec;
      const tierShiftSec =
        (this.model.delta_t_by_tier[c.tier] ?? this.model.default_delta_t) +
        this.delta[2];
      const tierShiftPts = tierShiftSec * pSec;

      const subCurve = this.jpSubCurves[c.armor]?.[c.tier] || null;
      let headroomSec;
      let effectiveDt;
      let subTopPct = null;
      let effortLogClimb = null;

      if (subCurve) {
        const effCeiling = Math.min(
          tMeta.max_score,
          subCurve.max_score + Math.max(0, tierShiftPts)
        );
        headroomSec = Math.max(0, (effCeiling - c.score) / pSec);
        effectiveDt = Math.min(deltaSec, headroomSec);

        const before = evalScoreCurve(subCurve, c.score - tierShiftPts).logRank;
        const after = evalScoreCurve(
          subCurve,
          c.score + effectiveDt * pSec - tierShiftPts
        ).logRank;
        const subRankBefore = Math.exp(before);
        subTopPct = Math.min(100, (subRankBefore / Math.max(1, subCurve.worst_rank)) * 100);
        effortLogClimb = Math.max(before - after, 1e-4);
      } else {
        headroomSec = Math.max(0, (tMeta.max_score - c.score) / pSec);
        effectiveDt = Math.min(deltaSec, headroomSec);
      }

      const ptsGain = effectiveDt * pSec;
      const newPred = this.predictRankDistribution(totalScore + ptsGain, {
        platRank,
        segment: currentCombo,
      });

      const rankGain = Math.max(0, basePred.medianRank - newPred.medianRank);
      const drownDropPp = Math.max(0, (basePred.drownProb - newPred.drownProb) * 100);
      const rankPerSec = effectiveDt > 1e-6 ? rankGain / effectiveDt : 0;
      const effortAdjEfficiency =
        effortLogClimb !== null && effectiveDt > 1e-6
          ? rankGain / effortLogClimb
          : rankPerSec;

      let status = "단축 여유";
      if (headroomSec < 3.0) status = "고점 근접";
      else if (subTopPct !== null && subTopPct <= 10.0) status = "상위 치열";

      return {
        armor: c.armor,
        tier: c.tier,
        score: Math.round(c.score),
        ptsPerSec: Math.round(pSec),
        subTopPct: subTopPct !== null ? Number(subTopPct.toFixed(1)) : null,
        headroomSec: Number(headroomSec.toFixed(1)),
        testDtSec: Number(effectiveDt.toFixed(1)),
        ptsGain: Math.round(ptsGain),
        rankGain: Number(rankGain.toFixed(1)),
        rankPerSec: Number(rankPerSec.toFixed(1)),
        drownDropPp: Number(drownDropPp.toFixed(2)),
        effortLogClimb: effortLogClimb !== null ? Number(effortLogClimb.toFixed(3)) : null,
        effortAdjEfficiency: Number(effortAdjEfficiency.toFixed(1)),
        status,
      };
    });

    rows.sort((a, b) => b.effortAdjEfficiency - a.effortAdjEfficiency);
    return rows;
  }

  /** 미개방 상위 난이도 승급(티어업) 시뮬레이션 */
  simulateTierUpOptions(clears, options = {}) {
    const platRank = options.platRank ?? this.raid.plat_rank ?? 12000;
    const currentCombo = makeComboKey(clears.map((c) => c.tier));
    const totalScore = clears.reduce((acc, c) => acc + c.score, 0);
    const basePred = this.predictRankDistribution(totalScore, {
      platRank,
      segment: currentCombo,
    });

    const results = [];
    clears.forEach((c, idx) => {
      const maxOpenTier = this.raid.armor_config[c.armor];
      if (!maxOpenTier) return;
      const curIdx = TIER_PRIORITY.indexOf(c.tier);
      const maxIdx = TIER_PRIORITY.indexOf(maxOpenTier);
      if (curIdx <= maxIdx) return;

      const nextTier = TIER_PRIORITY[curIdx - 1];
      const nextTiers = clears.map((x) => x.tier);
      nextTiers[idx] = nextTier;
      const newCombo = makeComboKey(nextTiers);
      if (!this.jpCurves[newCombo]) return;

      const subCurve = this.jpSubCurves[c.armor]?.[nextTier];
      let assumedScore;
      if (subCurve && subCurve.x.length >= 2) {
        const qIdx = Math.floor((subCurve.x.length - 1) * 0.25);
        assumedScore = subCurve.x[qIdx];
      } else {
        const tm = this.tierMeta[nextTier];
        assumedScore = tm.floor_score + 0.15 * (tm.max_score - tm.floor_score);
      }

      const newTotal = totalScore - c.score + assumedScore;
      const newPred = this.predictRankDistribution(newTotal, {
        platRank,
        segment: newCombo,
      });

      results.push({
        armor: c.armor,
        upgrade: `${c.tier} -> ${nextTier}`,
        newCombo,
        assumedNewScore: Math.round(assumedScore),
        newMedianRank: Math.round(newPred.medianRank),
        rankGain: Math.round(Math.max(0, basePred.medianRank - newPred.medianRank)),
        drownDropPp: Number(Math.max(0, (basePred.drownProb - newPred.drownProb) * 100).toFixed(2)),
      });
    });
    return results;
  }

  /** 90% 플래 안전컷 도달을 위한 탐욕적 속성별 단축 시간 배분 플랜 */
  recommendSafePlan(clears, options = {}) {
    const targetRank = options.targetRank ?? this.raid.plat_rank ?? 12000;
    const stepSec = options.stepSec ?? 2.0;
    const maxSteps = options.maxSteps ?? 40;

    const currentCombo = makeComboKey(clears.map((c) => c.tier));
    const { safeCutoff } = this.predictCutoffBand(targetRank, 0.8);
    const working = clears.map((c) => ({ ...c }));
    const allocatedSec = Object.fromEntries(clears.map((c) => [c.armor, 0]));

    if (this.segments[currentCombo].floor_score < this.segments[safeCutoff.segment].floor_score) {
      return {
        reachableInCurrentCombo: false,
        message: `현재 조합(${currentCombo})으로는 안전컷 조합(${safeCutoff.segment}) 도달 불가 -> 상위 난이도 승급 필요`,
        targetSafeScore: Math.round(safeCutoff.score),
        allocatedSec,
      };
    }

    for (let step = 0; step < maxSteps; step++) {
      const curTotal = working.reduce((acc, c) => acc + c.score, 0);
      if (curTotal >= safeCutoff.score) break;

      const eff = this.analyzeArmorEfficiency(working, { deltaSec: stepSec, platRank: targetRank });
      const best = eff.find((r) => r.testDtSec > 0.1);
      if (!best) break;

      const targetItem = working.find((c) => c.armor === best.armor);
      const pSec = this.tierMeta[targetItem.tier].score_per_sec;
      const needPts = Math.max(0, safeCutoff.score - curTotal);
      const actualDt = Math.min(best.testDtSec, needPts / pSec);
      targetItem.score += actualDt * pSec;
      allocatedSec[best.armor] += actualDt;
    }

    const finalTotal = working.reduce((acc, c) => acc + c.score, 0);
    const finalPred = this.predictRankDistribution(finalTotal, {
      platRank: targetRank,
      segment: currentCombo,
    });

    return {
      reachableInCurrentCombo: finalTotal >= safeCutoff.score - 1,
      targetSafeScore: Math.round(safeCutoff.score),
      startTotalScore: Math.round(clears.reduce((a, c) => a + c.score, 0)),
      plannedTotalScore: Math.round(finalTotal),
      plannedDrownProbPct: Number((finalPred.drownProb * 100).toFixed(1)),
      allocatedSec: Object.fromEntries(
        Object.entries(allocatedSec).map(([k, v]) => [k, Number(v.toFixed(1))])
      ),
    };
  }

  // ===========================================================================
  // 4. JP vs KR 오버레이 그래프 샘플링 헬퍼 (Canvas / Chart.js 직결용)
  // ===========================================================================
  generateOverlaySeries(segment, nPoints = 40) {
    const curve = this.jpCurves[segment];
    if (!curve) return [];
    const deltaS = this.computeDeltaScore(segment, this.delta[2]);
    const minS = Math.min(curve.min_score, curve.min_score + deltaS);
    const maxS = Math.max(curve.max_score, curve.max_score + deltaS);
    const series = [];

    for (let i = 0; i < nPoints; i++) {
      const s = minS + ((maxS - minS) * i) / (nPoints - 1);
      const jpLogR = evalScoreCurve(curve, s).logRank;
      const kr = this.predictRankDistribution(s, { segment });
      series.push({
        score: Math.round(s),
        jpRank: Math.round(Math.exp(jpLogR)),
        krMedianRank: Math.round(kr.medianRank),
        krOptRank: Math.round(kr.optimisticRank),
        krPesRank: Math.round(kr.pessimisticRank),
      });
    }
    return series;
  }
}
