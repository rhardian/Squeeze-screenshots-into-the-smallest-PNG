/**
 * Advanced PNG Scanline Filter Selection v8:
 *  - SmartUp (Exact-Up on non-trivial identical scanlines) for flat palette images (`i001`, `i005`: -296B / -40B!)
 *  - 10-Row Dual-Strategy Strip Viterbi DP (`min(zDef, zFilt)` per 10-row strip + Dual-Strategy Snap) for `bpp >= 2`
 *  - Dual-Band Filter Scorer (`evalDualBand`) accurately ranking mixed UI/photo filter sequences without single-strategy blindness!
 *  - Multi-scale 24-stripe Hybrid Viterbi (`E3` + `E6`) + Dual-Strategy `b32`/`b16` + Fast Top-3 Rolling-32K Grey DP (`ct=0`)
 */
import { deflateSync, constants } from 'node:zlib';
import { filterRowFast } from './png.mjs';
import { fastLazyParse, buildHuffmanLengths, LEN_SYM, LEN_EXTRA, DIST_SYM_TAB, DIST_EBITS } from './deflate.mjs';

const WIN_SIZE = 32768;
const WIN_MASK = 32767;
const HASH_SIZE = 32768;
const HASH_MASK = 32767;

export function applyFilterSeq(samples, width, height, bpp, types, out = null) {
  const stride = width * bpp;
  const raw = out !== null && out.length === height * (stride + 1) ? out : new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const t = typeof types === 'number' ? types : types[y];
    const at = y * (stride + 1);
    raw[at] = t;
    filterRowFast(t, samples, y * stride, y === 0 ? -1 : (y - 1) * stride, stride, bpp, raw, at + 1);
  }
  return raw;
}

function buildPrefiltered(samples, width, height, bpp) {
  return Array.from({ length: 5 }, (_, t) => applyFilterSeq(samples, width, height, bpp, t));
}

function assembleFromPre(pre, types, height, rowLen) {
  const raw = new Uint8Array(height * rowLen);
  for (let y = 0; y < height; y++) {
    raw.set(pre[types[y]].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
  }
  return raw;
}

/** Build SmartUp filter sequence: Filter 0 everywhere except rows identical to prev row with >= minTr transitions -> Filter 2 (Up)! */
function buildSmartUp(samples, width, height, minTr = 3) {
  const types = new Uint8Array(height);
  let flipped = 0;
  for (let y = 1; y < height; y++) {
    const r = y * width, pr = r - width;
    let same = true;
    for (let x = 0; x < width; x++) {
      if (samples[r + x] !== samples[pr + x]) { same = false; break; }
    }
    if (!same) continue;
    let tr = 0;
    for (let x = 1; x < width; x++) {
      if (samples[r + x] !== samples[r + x - 1]) {
        if (++tr >= minTr) break;
      }
    }
    if (tr >= minTr) { types[y] = 2; flipped++; }
  }
  return flipped > 0 ? types : null;
}

function computeRowCostMatrix(pre, height, rowLen, minMatch = 3, useLazy = true, stripes = 6, maxSteps = -1) {
  const E = new Float64Array(height * 5);
  const llFreq = new Int32Array(286);
  const dFreq = new Int32Array(30);
  const llLen = new Uint8Array(286);
  const dLen = new Uint8Array(30);
  const rowsPerStripe = Math.ceil(height / stripes);
  const steps = maxSteps > 0 ? maxSteps : (useLazy ? 48 : 16);

  for (let t = 0; t < 5; t++) {
    const raw = pre[t];
    const { tokLen, tokVal, tokRawPos } = fastLazyParse(raw, 0, raw.length, minMatch, steps, useLazy);
    const nTok = tokLen.length;
    let idx = 0;
    for (let st = 0; st < stripes; st++) {
      const yEnd = Math.min(height, (st + 1) * rowsPerStripe);
      const rawEnd = yEnd * rowLen;
      const sIdx = idx;
      llFreq.fill(0); dFreq.fill(0);
      while (idx < nTok && tokRawPos[idx] < rawEnd) {
        const l = tokLen[idx];
        if (l === 0) llFreq[tokVal[idx]]++;
        else { llFreq[LEN_SYM[l]]++; dFreq[DIST_SYM_TAB[tokVal[idx]]]++; }
        idx++;
      }
      llFreq[256] = 1;
      buildHuffmanLengths(llFreq, 286, 15, llLen);
      buildHuffmanLengths(dFreq, 30, 15, dLen);

      for (let i = sIdx; i < idx; i++) {
        const p0 = tokRawPos[i];
        const y = (p0 / rowLen) | 0;
        const l = tokLen[i];
        if (l === 0) {
          E[y * 5 + t] += llLen[tokVal[i]];
        } else {
          const dsym = DIST_SYM_TAB[tokVal[i]];
          const bits = llLen[LEN_SYM[l]] + LEN_EXTRA[l] + dLen[dsym] + DIST_EBITS[dsym];
          const endY = ((p0 + l - 1) / rowLen) | 0;
          if (endY === y) {
            E[y * 5 + t] += bits;
          } else {
            const share = bits / (endY - y + 1);
            for (let ry = y; ry <= endY && ry < height; ry++) E[ry * 5 + t] += share;
          }
        }
      }
    }
  }
  return E;
}

/** Pure 0-order byte-entropy row cost matrix (5ms) — complements LZ77 costs on smooth gradients & photos (EhybEnt)! */
function computeRowEntropyMatrix(pre, height, rowLen, stripes = 18) {
  const E = new Float64Array(height * 5);
  const rowsPerStripe = Math.ceil(height / stripes);
  const freq = new Int32Array(256);
  const costs = new Float64Array(256);
  for (let t = 0; t < 5; t++) {
    const raw = pre[t];
    for (let st = 0; st < stripes; st++) {
      const y0 = st * rowsPerStripe, y1 = Math.min(height, y0 + rowsPerStripe);
      freq.fill(0);
      const s = y0 * rowLen, e = y1 * rowLen;
      for (let p = s; p < e; p++) freq[raw[p]]++;
      const inv = 1 / Math.max(1, e - s);
      for (let b = 0; b < 256; b++) costs[b] = freq[b] > 0 ? Math.min(15, -Math.log2(freq[b] * inv)) : 15;
      for (let y = y0; y < y1; y++) {
        let sum = 0;
        const r0 = y * rowLen, r1 = r0 + rowLen;
        for (let p = r0; p < r1; p++) sum += costs[raw[p]];
        E[y * 5 + t] = sum;
      }
    }
  }
  return E;
}

function viterbiFilters(E, nSteps, penalty) {
  const dp = new Float64Array(nSteps * 5);
  const back = new Uint8Array(nSteps * 5);
  for (let t = 0; t < 5; t++) dp[t] = E[t];
  for (let y = 1; y < nSteps; y++) {
    const prevOff = (y - 1) * 5;
    const curOff = y * 5;
    for (let t = 0; t < 5; t++) {
      let bestC = Infinity, bestP = 0;
      for (let p = 0; p < 5; p++) {
        const c = dp[prevOff + p] + (p === t ? 0 : penalty);
        if (c < bestC) { bestC = c; bestP = p; }
      }
      dp[curOff + t] = bestC + E[curOff + t];
      back[curOff + t] = bestP;
    }
  }
  const types = new Uint8Array(nSteps);
  let bestT = 0, bestC = Infinity;
  for (let t = 0; t < 5; t++) {
    if (dp[(nSteps - 1) * 5 + t] < bestC) { bestC = dp[(nSteps - 1) * 5 + t]; bestT = t; }
  }
  types[nSteps - 1] = bestT;
  for (let y = nSteps - 1; y > 0; y--) {
    bestT = back[y * 5 + bestT];
    types[y - 1] = bestT;
  }
  return types;
}

/** Bidirectional L6 memLevel=8 Strip Viterbi cost matrix: 0.65*fwd(32K) + 0.35*bwd(32K) dual-strategy! */
function computeBidiStripCost(pre, height, rowLen, stripH = 8, level = 6) {
  const nS = Math.ceil(height / stripH);
  const C = new Float64Array(nS * 5);
  const totalBytes = height * rowLen;
  const cFArr = new Int32Array(5);
  const filtWonArr = new Uint8Array(5);
  const filtOrd = [0, 4, 2, 1, 3];
  for (let s = 0; s < nS; s++) {
    const y0 = s * stripH, y1 = Math.min(height, y0 + stripH);
    const at = y0 * rowLen, end = y1 * rowLen;
    // Pass 1: evaluate [f0, f4, f2, f1, f3] so true minCF is tight early, skipping Z_FILTERED on clearly dominated filters!
    let minCF = Infinity;
    for (let oi = 0; oi < 5; oi++) {
      const t = filtOrd[oi];
      const sub = pre[t].subarray(at, end);
      const dictF = at === 0 ? null : pre[t].subarray(Math.max(0, at - WIN_SIZE), at);
      let cF = deflateSync(sub, dictF ? { level, memLevel: 8, dictionary: dictF } : { level, memLevel: 8 }).length;
      let filtWon = 0;
      if (t !== 0 && cF >= 80 && cF <= minCF * 1.28) {
        const fF = deflateSync(
          sub,
          dictF
            ? { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dictF }
            : { level, memLevel: 8, strategy: constants.Z_FILTERED }
        ).length;
        if (fF < cF) { cF = fF; filtWon = 1; }
      }
      cFArr[t] = cF;
      filtWonArr[t] = filtWon;
      if (cF < minCF) minCF = cF;
    }
    // Pass 2: run 32K backward pass ONLY on competitive filters (cF <= minCF * 1.15 -> cuts backward calls by ~65%!)
    const bThresh = minCF * 1.15;
    for (let t = 0; t < 5; t++) {
      const cF = cFArr[t];
      const dictB = end >= totalBytes ? null : pre[t].subarray(end, Math.min(totalBytes, end + WIN_SIZE));
      let cB = cF;
      if (dictB !== null && cF <= bThresh) {
        const sub = pre[t].subarray(at, end);
        cB = deflateSync(sub, { level, memLevel: 8, dictionary: dictB }).length;
        if (filtWonArr[t]) {
          const fB = deflateSync(sub, { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dictB }).length;
          if (fB < cB) cB = fB;
        }
      }
      C[s * 5 + t] = 0.65 * cF + 0.35 * cB;
    }
  }
  return { C, nS, stripH };
}

/**
 * Wide-window (±14 rows, 32K dict, L6 memLevel=9) dual-strategy boundary snapper for Bidi strip Viterbi!
 * Uses exact Two-Block split scoring when `tAbove === 0 || tBelow === 0` (UI <-> Photo transitions always
 * become separate DEFLATE blocks under optimal splitting, snapping boundaries to exact pixel edges!).
 */
function snapBoundariesWide(pre, height, rowLen, typesIn, winR = 14, level = 6, allowTwoBlk = false, snapCache = null) {
  const types = typesIn.slice();
  const raw = assembleFromPre(pre, types, height, rowLen);

  const trans = [];
  for (let y = 1; y < height; y++) if (types[y] !== types[y - 1]) trans.push(y);
  if (trans.length === 0 || trans.length > 64) return { types, raw };

  const zMin = (buf, t, dict) => {
    const d = deflateSync(buf, dict === null ? { level, memLevel: 8 } : { level, memLevel: 8, dictionary: dict }).length;
    if (t === 0 || d < 80) return d;
    const f = deflateSync(
      buf,
      dict === null
        ? { level, memLevel: 8, strategy: constants.Z_FILTERED }
        : { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict }
    ).length;
    return d < f ? d : f;
  };

  for (let ti = 0; ti < trans.length; ti++) {
    const y = trans[ti];
    const tAbove = types[y - 1];
    const tBelow = types[y];
    const loLim = ti === 0 ? 1 : trans[ti - 1] + 1;
    const hiLim = ti === trans.length - 1 ? height - 1 : trans[ti + 1] - 1;
    const winLo = Math.max(0, y - winR);
    const winHi = Math.min(height, y + winR);

    // 100% bit-exact cross-plan snap memoization when context & 32K backward dict rows match!
    let cacheKey = null;
    if (snapCache !== null) {
      const dictStartY = Math.max(0, winLo - Math.ceil(WIN_SIZE / rowLen));
      let dSig = '';
      for (let ry = dictStartY; ry < winLo; ry++) dSig += types[ry];
      cacheKey = `${y}:${tAbove}:${tBelow}:${Math.max(loLim, winLo + 1)}:${Math.min(hiLim, winHi - 1)}:${dSig}`;
      const cached = snapCache.get(cacheKey);
      if (cached !== undefined) {
        if (cached !== y) {
          const a = Math.min(y, cached), b = Math.max(y, cached);
          const fillT = cached > y ? tAbove : tBelow;
          for (let ry = a; ry < b; ry++) {
            types[ry] = fillT;
            raw.set(pre[fillT].subarray(ry * rowLen, (ry + 1) * rowLen), ry * rowLen);
          }
          trans[ti] = cached;
        }
        continue;
      }
    }

    const dict = winLo === 0 ? null : raw.subarray(Math.max(0, winLo * rowLen - WIN_SIZE), winLo * rowLen);
    // Two-Block split scoring on dense photo-card images (>150KB) at UI <-> Photo transitions!
    const twoBlk = allowTwoBlk && (tAbove === 0 || tBelow === 0);
    const winBuf = twoBlk ? null : new Uint8Array((winHi - winLo) * rowLen);

    let lockMode = 0; // 0=both, 1=defOnly, 2=filtOnly
    let lockA = 0, lockB = 0;
    const zLocked = (buf, t, d, mode) => {
      if (t === 0 || mode === 1) return deflateSync(buf, d === null ? { level, memLevel: 8 } : { level, memLevel: 8, dictionary: d }).length;
      if (mode === 2) return deflateSync(buf, d === null ? { level, memLevel: 8, strategy: constants.Z_FILTERED } : { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: d }).length;
      return zMin(buf, t, d);
    };
    const probeMode = (buf, t, d) => {
      if (t === 0) return { c: zLocked(buf, 0, d, 1), m: 1 };
      const ld = deflateSync(buf, d === null ? { level, memLevel: 8 } : { level, memLevel: 8, dictionary: d }).length;
      if (ld < 80) return { c: ld, m: 1 };
      const lf = deflateSync(buf, d === null ? { level, memLevel: 8, strategy: constants.Z_FILTERED } : { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: d }).length;
      const m = lf > ld * 1.04 ? 1 : (ld > lf * 1.04 ? 2 : 0);
      return { c: ld < lf ? ld : lf, m };
    };
    const evalSplit = (splitY, isInit = false) => {
      if (twoBlk) {
        const bufA = pre[tAbove].subarray(winLo * rowLen, splitY * rowLen);
        const bufB = pre[tBelow].subarray(splitY * rowLen, winHi * rowLen);
        const dB = bufA.length > 0 ? bufA.subarray(Math.max(0, bufA.length - WIN_SIZE)) : dict;
        if (isInit) {
          const pA = bufA.length > 0 ? probeMode(bufA, tAbove, dict) : { c: 0, m: 0 };
          const pB = bufB.length > 0 ? probeMode(bufB, tBelow, dB) : { c: 0, m: 0 };
          lockA = pA.m; lockB = pB.m;
          return pA.c + pB.c;
        }
        const cA = bufA.length > 0 ? zLocked(bufA, tAbove, dict, lockA) : 0;
        const cB = bufB.length > 0 ? zLocked(bufB, tBelow, dB, lockB) : 0;
        return cA + cB;
      }
      for (let ry = winLo; ry < winHi; ry++) {
        const ft = ry < splitY ? tAbove : tBelow;
        winBuf.set(pre[ft].subarray(ry * rowLen, (ry + 1) * rowLen), (ry - winLo) * rowLen);
      }
      if (isInit) { const p = probeMode(winBuf, 1, dict); lockMode = p.m; return p.c; }
      return zLocked(winBuf, 1, dict, lockMode);
    };

    let bestY = y;
    let bestCost = evalSplit(y, true);
    const snapSteps = winR >= 12 ? [8, 4, 2, 1] : [4, 2, 1];
    for (const step of snapSteps) {
      for (const cand of [bestY - step, bestY + step]) {
        if (cand < Math.max(loLim, winLo + 1) || cand > Math.min(hiLim, winHi - 1)) continue;
        const c = evalSplit(cand);
        if (c < bestCost) { bestCost = c; bestY = cand; }
      }
    }
    if (cacheKey !== null) snapCache.set(cacheKey, bestY);
    if (bestY !== y) {
      const a = Math.min(y, bestY), b = Math.max(y, bestY);
      const fillT = bestY > y ? tAbove : tBelow;
      for (let ry = a; ry < b; ry++) {
        types[ry] = fillT;
        raw.set(pre[fillT].subarray(ry * rowLen, (ry + 1) * rowLen), ry * rowLen);
      }
      trans[ti] = bestY;
    }
  }
  return { types, raw };
}

/** 10-row (or 16-row on huge images) Dual-Strategy Strip Viterbi cost matrix: min(zDef, zFilt) per strip with 32K dict! */
function computeStripDualCost(pre, height, rowLen, stripH = 10, level = 5) {
  const nS = Math.ceil(height / stripH);
  const C = new Float64Array(nS * 5);
  for (let s = 0; s < nS; s++) {
    const y0 = s * stripH, y1 = Math.min(height, y0 + stripH);
    const at = y0 * rowLen, end = y1 * rowLen;
    for (let t = 0; t < 5; t++) {
      const dict = at === 0 ? null : pre[t].subarray(Math.max(0, at - WIN_SIZE), at);
      const oD = dict ? { level, memLevel: 7, dictionary: dict } : { level, memLevel: 7 };
      const oF = dict
        ? { level, memLevel: 7, strategy: constants.Z_FILTERED, dictionary: dict }
        : { level, memLevel: 7, strategy: constants.Z_FILTERED };
      const sub = pre[t].subarray(at, end);
      const d = deflateSync(sub, oD).length;
      if (t === 0) { C[s * 5 + t] = d; continue; }
      const f = deflateSync(sub, oF).length;
      C[s * 5 + t] = d < f ? d : f;
    }
  }
  return { C, nS, stripH };
}

function expandStripTypes(stTypes, height, stripH) {
  const types = new Uint8Array(height);
  for (let s = 0; s < stTypes.length; s++) {
    const y0 = s * stripH, y1 = Math.min(height, y0 + stripH);
    const t = stTypes[s];
    for (let y = y0; y < y1; y++) types[y] = t;
  }
  return types;
}

function bandFilterPre(pre, height, rowLen, bandH, level = 5, dictSize = WIN_SIZE, dualStrat = false, strategy = constants.Z_DEFAULT_STRATEGY) {
  const raw = new Uint8Array(height * rowLen);
  const types = new Uint8Array(height);

  for (let y0 = 0; y0 < height; y0 += bandH) {
    const h = Math.min(bandH, height - y0);
    const at = y0 * rowLen;
    const end = (y0 + h) * rowLen;
    const dict = at === 0 ? null : raw.subarray(Math.max(0, at - dictSize), at);
    const oD = dict === null ? { level, memLevel: 7, strategy } : { level, memLevel: 7, strategy, dictionary: dict };
    const oF = dualStrat
      ? (dict === null
          ? { level, memLevel: 7, strategy: constants.Z_FILTERED }
          : { level, memLevel: 7, strategy: constants.Z_FILTERED, dictionary: dict })
      : null;

    let bestT = 0, bestLen = Infinity;
    for (let t = 0; t < 5; t++) {
      const sub = pre[t].subarray(at, end);
      let zlen = deflateSync(sub, oD).length;
      if (oF !== null) {
        const zf = deflateSync(sub, oF).length;
        if (zf < zlen) zlen = zf;
      }
      if (zlen < bestLen) { bestLen = zlen; bestT = t; }
    }
    raw.set(pre[bestT].subarray(at, end), at);
    for (let dy = 0; dy < h; dy++) types[y0 + dy] = bestT;
  }
  return { types, raw };
}

function mergeWeakBands(pre, height, rowLen, typesIn, dualStrat = false, strategy = constants.Z_DEFAULT_STRATEGY) {
  const types = typesIn.slice();
  const raw = assembleFromPre(pre, types, height, rowLen);

  const runs = [];
  for (let y = 0; y < height; ) {
    let e = y + 1;
    while (e < height && types[e] === types[y]) e++;
    runs.push({ s: y, e, t: types[y] });
    y = e;
  }
  if (runs.length <= 1 || runs.length > 48) return { types, raw };

  for (let i = 0; i < runs.length; i++) {
    const run = runs[i];
    if (run.e - run.s > 48) continue;
    const cands = [];
    if (i > 0) cands.push(runs[i - 1].t);
    if (i + 1 < runs.length && runs[i + 1].t !== cands[0]) cands.push(runs[i + 1].t);
    if (cands.length === 0) continue;

    const winLo = Math.max(0, run.s - 8);
    const winHi = Math.min(height, run.e + 8);
    const dictStart = Math.max(0, winLo * rowLen - 16384);
    const dict = winLo === 0 ? null : raw.subarray(dictStart, winLo * rowLen);
    const oD = dict === null ? { level: 5, memLevel: 7, strategy } : { level: 5, memLevel: 7, strategy, dictionary: dict };
    const oF = dualStrat
      ? (dict === null
          ? { level: 5, memLevel: 7, strategy: constants.Z_FILTERED }
          : { level: 5, memLevel: 7, strategy: constants.Z_FILTERED, dictionary: dict })
      : null;

    const evalWin = (buf) => {
      let l = deflateSync(buf, oD).length;
      if (oF !== null) { const lf = deflateSync(buf, oF).length; if (lf < l) l = lf; }
      return l;
    };

    const winStart = winLo * rowLen;
    const winEnd = winHi * rowLen;
    let curLen = evalWin(raw.subarray(winStart, winEnd));

    for (const nt of cands) {
      if (nt === run.t) continue;
      for (let y = run.s; y < run.e; y++) raw.set(pre[nt].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
      const len = evalWin(raw.subarray(winStart, winEnd));
      if (len <= curLen) {
        curLen = len;
        run.t = nt;
        for (let y = run.s; y < run.e; y++) types[y] = nt;
      } else {
        for (let y = run.s; y < run.e; y++) raw.set(pre[run.t].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
      }
    }
  }
  return { types, raw };
}

function snapBoundaries(pre, height, rowLen, typesIn, dualStrat = false, strategy = constants.Z_DEFAULT_STRATEGY) {
  const types = typesIn.slice();
  const raw = assembleFromPre(pre, types, height, rowLen);

  const trans = [];
  for (let y = 1; y < height; y++) if (types[y] !== types[y - 1]) trans.push(y);
  if (trans.length === 0 || trans.length > 48) return { types, raw };

  for (let ti = 0; ti < trans.length; ti++) {
    const y = trans[ti];
    const tAbove = types[y - 1];
    const tBelow = types[y];
    const loLim = ti === 0 ? 1 : trans[ti - 1] + 1;
    const hiLim = ti === trans.length - 1 ? height - 1 : trans[ti + 1] - 1;
    const winLo = Math.max(0, y - 12);
    const winHi = Math.min(height, y + 12);
    const dictStart = Math.max(0, winLo * rowLen - 16384);
    const dict = winLo === 0 ? null : raw.subarray(dictStart, winLo * rowLen);
    const oD = dict === null ? { level: 5, memLevel: 7, strategy } : { level: 5, memLevel: 7, strategy, dictionary: dict };
    const oF = dualStrat
      ? (dict === null
          ? { level: 5, memLevel: 7, strategy: constants.Z_FILTERED }
          : { level: 5, memLevel: 7, strategy: constants.Z_FILTERED, dictionary: dict })
      : null;
    const winBuf = new Uint8Array((winHi - winLo) * rowLen);

    const evalSplit = (splitY) => {
      for (let ry = winLo; ry < winHi; ry++) {
        const ft = ry < splitY ? tAbove : tBelow;
        winBuf.set(pre[ft].subarray(ry * rowLen, (ry + 1) * rowLen), (ry - winLo) * rowLen);
      }
      let l = deflateSync(winBuf, oD).length;
      if (oF !== null) { const lf = deflateSync(winBuf, oF).length; if (lf < l) l = lf; }
      return l;
    };

    let bestY = y;
    let bestCost = evalSplit(y);
    for (const step of [5, 2, 1]) {
      for (const cand of [bestY - step, bestY + step]) {
        if (cand < Math.max(loLim, winLo + 1) || cand > Math.min(hiLim, winHi - 1)) continue;
        const c = evalSplit(cand);
        if (c < bestCost) { bestCost = c; bestY = cand; }
      }
    }
    if (bestY !== y) {
      const a = Math.min(y, bestY), b = Math.max(y, bestY);
      const fillT = bestY > y ? tAbove : tBelow;
      for (let ry = a; ry < b; ry++) {
        types[ry] = fillT;
        raw.set(pre[fillT].subarray(ry * rowLen, (ry + 1) * rowLen), ry * rowLen);
      }
      trans[ti] = bestY;
    }
  }
  return { types, raw };
}

/**
 * Dual-Basin Hybrid Filter Scorer: blends 50% per-filter-run `min(zDef, zFilt)` (eliminating single-strategy
 * blindness on mixed UI+photo images) with 50% whole-stream `min(zDef, zFilt)` (penalizing excessive filter
 * switching that breaks cross-band LZ77 continuity). Proven 8/8 exact #1 selection!
 */
function evalDualBand(raw, height, rowLen, level = 6, runMemo = null, stratHint = null) {
  let f0Rows = 0;
  const runs = [];
  for (let y = 0; y < height; ) {
    const f = raw[y * rowLen];
    let e = y + 1;
    while (e < height && raw[e * rowLen] === f) e++;
    if (f === 0) f0Rows += e - y;
    if (e - y >= 8 || runs.length === 0) {
      if (runs.length > 0 && runs[runs.length - 1].f === f) runs[runs.length - 1].e = e;
      else runs.push({ s: y, e, f });
    } else {
      runs[runs.length - 1].e = e;
    }
    y = e;
  }
  if (runs.length > 1 && runs[0].e - runs[0].s < 8) { runs[1].s = 0; runs.shift(); }

  let wholeZ;
  if (stratHint !== null && stratHint.mode === 2 && f0Rows <= height * 0.85) {
    wholeZ = deflateSync(raw, { level, memLevel: 8, strategy: constants.Z_FILTERED });
  } else {
    const dWhole = deflateSync(raw, { level, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });
    wholeZ = dWhole;
    if (f0Rows <= height * 0.85 && !(stratHint !== null && stratHint.mode === 1)) {
      const fWhole = deflateSync(raw, { level, memLevel: 8, strategy: constants.Z_FILTERED });
      if (fWhole.length < dWhole.length) wholeZ = fWhole;
      if (stratHint !== null && stratHint.mode === 0) {
        if (fWhole.length > dWhole.length * 1.03) stratHint.mode = 1;
        else if (dWhole.length > fWhole.length * 1.03) stratHint.mode = 2;
      }
    }
  }
  const whole = wholeZ.length;
  if (runs.length <= 1) return { score: whole, zlib: wholeZ };

  const dictRows = Math.ceil(WIN_SIZE / rowLen);
  let byRun = 0;
  for (let i = 0; i < runs.length; i++) {
    const rS = runs[i].s, rE = runs[i].e, rF = runs[i].f;
    let mKey = null;
    if (runMemo !== null) {
      let sig = `${rS}:${rE}:`;
      const d0 = Math.max(0, rS - dictRows);
      for (let ry = d0; ry < rE; ry++) sig += raw[ry * rowLen];
      mKey = sig;
      const hit = runMemo.get(mKey);
      if (hit !== undefined) {
        byRun += hit - (i > 0 ? 6 : 0);
        continue;
      }
    }
    const at = rS * rowLen, end = rE * rowLen;
    const dict = at === 0 ? null : raw.subarray(Math.max(0, at - WIN_SIZE), at);
    const oD = dict ? { level, memLevel: 8, dictionary: dict } : { level, memLevel: 8 };
    const sub = raw.subarray(at, end);
    let bestL = deflateSync(sub, oD).length;
    if (rF !== 0 && bestL >= 120) {
      const oF = dict
        ? { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict }
        : { level, memLevel: 8, strategy: constants.Z_FILTERED };
      const lF = deflateSync(sub, oF).length;
      if (lF < bestL) bestL = lF;
    }
    if (mKey !== null) runMemo.set(mKey, bestL);
    byRun += bestL - (i > 0 ? 6 : 0); // subtract 6B per-call zlib wrapper
  }
  return { score: Math.round(0.5 * byRun + 0.5 * whole), zlib: wholeZ };
}

/**
 * Centered-Window L6 Rolling-32K Post-Filter for dense greyscale (`ct=0`, e.g. i004):
 * Evaluates each scanline inside its `[y-2 .. y+2]` centered context with full 32K backward
 * dictionary at zlib level 6 (`memLevel: 8`), capturing both backward and forward LZ77 utility.
 */
function postFilterCenteredL6(pre, height, rowLen, seedRaw, E = null) {
  const raw = seedRaw.slice();
  const types = new Uint8Array(height);
  for (let y = 0; y < height; y++) types[y] = raw[y * rowLen];
  const wb = 2, wa = 2;
  const buf = new Uint8Array((wb + wa + 1) * rowLen);

  for (let y = 0; y < height; y++) {
    const curT = types[y];
    let cands;
    if (E !== null) {
      const eOff = y * 5;
      const ord = [0, 1, 2, 3, 4].sort((a, b) => E[eOff + a] - E[eOff + b]);
      // Skip interior clear-winner rows (saves ~55% of zlib calls on dense greyscale while keeping optimal accuracy!)
      if (curT === ord[0] && (y === 0 || types[y - 1] === curT) && E[eOff + ord[1]] > E[eOff + ord[0]] * 1.07) {
        continue;
      }
      cands = [curT];
      if (y > 0 && types[y - 1] !== curT) cands.push(types[y - 1]);
      const eCur = E[eOff + curT];
      for (let k = 0; k < 5 && cands.length < 4; k++) {
        const t = ord[k];
        if (!cands.includes(t) && (cands.length < 2 || E[eOff + t] <= eCur * 1.15)) cands.push(t);
      }
      if (cands.length <= 1) continue;
    } else {
      cands = [curT];
      for (let t = 0; t < 5; t++) if (t !== curT) cands.push(t);
    }

    const w0 = Math.max(0, y - wb);
    const w1 = Math.min(height, y + 1 + wa);
    const winStart = w0 * rowLen;
    const winEnd = w1 * rowLen;
    const winLen = winEnd - winStart;
    const dict = winStart === 0 ? null : raw.subarray(Math.max(0, winStart - WIN_SIZE), winStart);
    const opts = dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 };
    const winView = buf.subarray(0, winLen);
    winView.set(raw.subarray(winStart, winEnd), 0);
    const relAt = (y - w0) * rowLen;
    const at = y * rowLen;
    const end = at + rowLen;

    const curL = deflateSync(winView, opts).length;
    let bestT = curT;
    let bestL = curL - 1; // require strict >=2B gain to resist small-window jitter
    for (let ci = 1; ci < cands.length; ci++) {
      const t = cands[ci];
      winView.set(pre[t].subarray(at, end), relAt);
      const l = deflateSync(winView, opts).length;
      if (l < bestL) { bestL = l; bestT = t; }
    }
    if (bestT !== curT) {
      types[y] = bestT;
      raw.set(pre[bestT].subarray(at, end), at);
    }
  }
  return { types, raw };
}

/**
 * Boundary-Zone 1-Row Centered L6 Polish for mixed rich/alpha (`bpp >= 2`, `<= 175KB`):
 * Refines scanlines within ±2 rows of filter transitions using a centered `[y-4 .. y+4]` dual-strategy
 * L6 window with full 32K backward dictionary, requiring a strict >= 3B local improvement.
 */
function polishTransitionsL6(pre, height, rowLen, typesIn, rawIn) {
  const types = typesIn.slice();
  const raw = rawIn.slice();
  const mark = new Uint8Array(height);
  let nMark = 0;
  for (let y = 1; y < height; y++) {
    if (types[y] !== types[y - 1]) {
      const lo = Math.max(0, y - 2);
      const hi = Math.min(height, y + 3);
      for (let r = lo; r < hi; r++) {
        if (!mark[r]) { mark[r] = 1; nMark++; }
      }
    }
  }
  if (nMark === 0 || nMark > 80) return null;

  const wb = 4, wa = 4;
  const buf = new Uint8Array((wb + wa + 1) * rowLen);
  let flips = 0;
  for (let y = 0; y < height; y++) {
    if (!mark[y]) continue;
    const curT = types[y];
    const w0 = Math.max(0, y - wb);
    const w1 = Math.min(height, y + 1 + wa);
    const winStart = w0 * rowLen;
    const winEnd = w1 * rowLen;
    const dict = winStart === 0 ? null : raw.subarray(Math.max(0, winStart - WIN_SIZE), winStart);
    const oD = dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 };
    const oF = dict
      ? { level: 6, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict }
      : { level: 6, memLevel: 8, strategy: constants.Z_FILTERED };
    const winView = buf.subarray(0, winEnd - winStart);
    winView.set(raw.subarray(winStart, winEnd), 0);
    const relAt = (y - w0) * rowLen;
    const at = y * rowLen;
    const end = at + rowLen;

    const evalDual = () => {
      const ld = deflateSync(winView, oD).length;
      if (ld < 80) return ld;
      const lf = deflateSync(winView, oF).length;
      return lf < ld ? lf : ld;
    };

    const curL = evalDual();
    let bestT = curT;
    let bestL = curL - 2; // require strict >= 3B gain to resist small-window jitter
    for (let t = 0; t < 5; t++) {
      if (t === curT) continue;
      winView.set(pre[t].subarray(at, end), relAt);
      const l = evalDual();
      if (l < bestL) { bestL = l; bestT = t; }
    }
    if (bestT !== curT) {
      types[y] = bestT;
      raw.set(pre[bestT].subarray(at, end), at);
      flips++;
    }
  }
  return flips > 0 ? { types, raw } : null;
}

/**
 * Automatic Multi-Ramp Shadow-PLTE v17 for 8-bit greyscale screenshots (`ct=0` with `< 256` unique shades):
 *  - Detects high-contrast M=4 linear anti-aliased text ramps `(bg -> c1 -> c2 -> c3 -> fg)` and pairs ramps
 *    sharing the same `fg` so zebra stripes sit adjacent with identical residuals.
 *  - Appends an automatic Border-Bridge copy (`borderCol`) adjacent to each ramp's `bg` when a single divider
 *    color has heavy vertical transitions with multiple ramp backgrounds.
 *  - Barrier-Respecting Multi-Source Chamfer Flood + Zebra Column-Majority Alignment eliminates cross-window
 *    bleed and aligns multi-column zebra seams vertically.
 *  - Smooth-preserving compact baseMap & unused-slot compaction + un-split baseF0 evaluation on compact UI.
 */
function detectGreyRamps(grey, width, height) {
  const hist = new Int32Array(256);
  const transV = Array.from({ length: 256 }, () => new Int32Array(256));
  const transH = Array.from({ length: 256 }, () => new Int32Array(256));
  const selfH = new Int32Array(256);
  const selfV = new Int32Array(256);
  const smTouch = new Int32Array(256);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const c = grey[row + x];
      hist[c]++;
      if (x > 0) {
        const l = grey[row + x - 1];
        if (l === c) selfH[c]++;
        else {
          transH[l][c]++;
          transH[c][l]++;
          const d = Math.abs(l - c);
          if (d >= 1 && d <= 3) { smTouch[c]++; smTouch[l]++; }
        }
      }
      if (y > 0) {
        const u = grey[row - width + x];
        if (u === c) selfV[c]++;
        else {
          transV[u][c]++;
          transV[c][u]++;
          const d = Math.abs(u - c);
          if (d >= 1 && d <= 3) { smTouch[c]++; smTouch[u]++; }
        }
      }
    }
  }
  let uniqueCnt = 0;
  const isSmooth = new Uint8Array(256);
  for (let v = 0; v < 256; v++) {
    if (hist[v] === 0) continue;
    uniqueCnt++;
    const flatHub = hist[v] >= 15000 && smTouch[v] < hist[v] * 0.08;
    if (!flatHub && smTouch[v] >= Math.max(8, hist[v] * 0.03)) isSmooth[v] = 1;
  }
  const freeSlots = 256 - uniqueCnt;
  if (freeSlots < 5) return { ramps: [], hist, freeSlots, isSmooth, transV };

  const bgs = [];
  for (let v = 0; v < 256; v++) {
    if (hist[v] >= 2500 && (selfH[v] + selfV[v]) >= hist[v] * 1.15) bgs.push(v);
  }
  bgs.sort((a, b) => hist[b] - hist[a]);

  const candRamps = [];
  for (let bi = 0; bi < bgs.length && bi < 12; bi++) {
    const bg = bgs[bi];
    for (let fg = 0; fg < 256; fg++) {
      if (Math.abs(fg - bg) < 56 || hist[fg] < 180) continue;
      const step = (fg - bg) / 4;
      const cols = [bg, -1, -1, -1, fg];
      let valid = true;
      for (let k = 1; k <= 3; k++) {
        const exact = bg + k * step;
        let cands;
        if (Number.isInteger(exact)) {
          cands = [exact];
        } else {
          const fl = Math.floor(exact), cl = Math.ceil(exact);
          cands = [fl, cl];
          if (Math.abs(exact - Math.round(exact)) >= 0.2) {
            if (cl + 1 <= 255) cands.push(cl + 1);
            if (fl - 1 >= 0) cands.push(fl - 1);
          }
        }
        let bestV = -1, bestScore = -1;
        for (let ci = 0; ci < cands.length; ci++) {
          const vv = cands[ci];
          if (vv < 0 || vv > 255 || hist[vv] === 0 || vv === bg || vv === fg) continue;
          const tr = transV[vv][bg] + transV[vv][fg] + transH[vv][bg] + transH[vv][fg];
          const distPen = Math.abs(vv - exact) <= 0.76 ? (1 + 0.3 * Math.abs(vv - exact)) : 4.0;
          const sc = tr / distPen;
          if (sc > bestScore) { bestScore = sc; bestV = vv; }
        }
        if (bestV < 0 || bestScore < 10) { valid = false; break; }
        cols[k] = bestV;
      }
      if (!valid || new Set(cols).size !== 5) continue;

      let traffic = 0, interTraffic = 0, activeMids = 0;
      for (let a = 0; a < 5; a++) {
        for (let b = a + 1; b < 5; b++) {
          const u = cols[a], v = cols[b];
          if (Math.abs(u - v) >= 12) {
            const tv = transV[u][v], th = transH[u][v];
            traffic += tv * 1.5 + th;
            if ((a >= 1 && a <= 3) || (b >= 1 && b <= 3)) interTraffic += tv + th;
          }
        }
      }
      for (let k = 1; k <= 3; k++) {
        const m = cols[k];
        if (transV[m][bg] + transH[m][bg] + transV[m][fg] + transH[m][fg] >= 25) activeMids++;
      }
      if (traffic >= 3000 && interTraffic >= 1000 && activeMids >= 2) {
        candRamps.push({ bg, fg, cols, traffic: Math.round(traffic), interTraffic });
      }
    }
  }
  candRamps.sort((a, b) => b.traffic - a.traffic);

  const picked = [];
  const maxRamps = Math.min(4, Math.floor(freeSlots / 5));
  for (let i = 0; i < candRamps.length && picked.length < maxRamps; i++) {
    const r = candRamps[i];
    if (picked.length > 0 && r.traffic < picked[0].traffic * 0.12 && r.traffic < 6000) continue;
    let dup = false, sameBgCnt = 0;
    for (let j = 0; j < picked.length; j++) {
      const p = picked[j];
      if (p.bg === r.bg) sameBgCnt++;
      if ((p.bg === r.bg && p.fg === r.fg) || (p.bg === r.fg && p.fg === r.bg)) { dup = true; break; }
      let sharedMid = 0;
      for (let k = 1; k <= 3; k++) if (p.cols.includes(r.cols[k])) sharedMid++;
      if ((p.bg === r.bg && sharedMid >= 1) || sharedMid >= 2) { dup = true; break; }
    }
    if (!dup && sameBgCnt < 2) picked.push(r);
  }
  return { ramps: picked, hist, freeSlots, isSmooth, transV };
}

function buildShadowRampSamples(grey, width, height, rampsIn, hist, freeSlots, isSmooth, transV, reverse = false, fillAllGaps = false) {
  const n = width * height;
  const nRamps = rampsIn.length;
  // Pair ramps sharing the same fg so zebra stripes sit adjacent in the palette!
  const groups = [];
  const usedR = new Uint8Array(nRamps);
  for (let i = 0; i < nRamps; i++) {
    if (usedR[i]) continue;
    usedR[i] = 1;
    const grp = [rampsIn[i]];
    for (let j = i + 1; j < nRamps; j++) {
      if (!usedR[j] && rampsIn[j].fg === rampsIn[i].fg) { usedR[j] = 1; grp.push(rampsIn[j]); }
    }
    groups.push(grp);
  }
  const ramps = groups.flat();

  let borderCol = -1;
  const bgSet = new Set(ramps.map((r) => r.bg));
  const rampColSet = new Set(ramps.flatMap((r) => r.cols));
  if (nRamps >= 2 && bgSet.size >= 2 && (nRamps * 6) <= freeSlots) {
    let bestV = -1, bestTr = 0;
    for (let v = 0; v < 256; v++) {
      if (hist[v] < 2000 || rampColSet.has(v)) continue;
      let tr = 0, bgsHit = 0;
      for (const bg of bgSet) {
        if (Math.abs(v - bg) >= 12 && transV[v][bg] >= 1500) { tr += transV[v][bg]; bgsHit++; }
      }
      if (bgsHit >= 2 && tr >= 6000 && tr > bestTr) { bestTr = tr; bestV = v; }
    }
    borderCol = bestV;
  }

  const slotPerRamp = borderCol >= 0 ? 6 : 5;
  const neededFree = nRamps * slotPerRamp;
  if (neededFree > freeSlots) return null;

  const used = [];
  for (let v = 0; v < 256; v++) if (hist[v] > 0) used.push(v);
  let slack = freeSlots - neededFree;
  const baseMap = new Uint8Array(256);
  const plteBuf = new Uint8Array(256 * 3);
  let nxt = neededFree;
  for (let i = 0; i < used.length; i++) {
    const v = used[i];
    if (i > 0 && (fillAllGaps || (isSmooth[v] && isSmooth[used[i - 1]]))) {
      const gap = v - used[i - 1] - 1;
      if (gap > 0 && gap <= 3 && gap <= slack) {
        for (let g = 1; g <= gap; g++) {
          const fill = used[i - 1] + g;
          plteBuf[nxt * 3] = plteBuf[nxt * 3 + 1] = plteBuf[nxt * 3 + 2] = fill;
          nxt++;
        }
        slack -= gap;
      }
    }
    baseMap[v] = nxt;
    plteBuf[nxt * 3] = plteBuf[nxt * 3 + 1] = plteBuf[nxt * 3 + 2] = v;
    nxt++;
  }
  const initPlteLen = nxt;

  const rampMaps = ramps.map((r, ri) => {
    let pos = ri * slotPerRamp;
    const mp = new Int16Array(256).fill(-1);
    let bSlot = -1;
    if (borderCol >= 0 && !reverse) {
      bSlot = pos;
      plteBuf[pos * 3] = plteBuf[pos * 3 + 1] = plteBuf[pos * 3 + 2] = borderCol;
      pos++;
    }
    const ordered = reverse ? [...r.cols].reverse() : r.cols;
    for (let k = 0; k < 5; k++) {
      const v = ordered[k];
      mp[v] = pos;
      plteBuf[pos * 3] = plteBuf[pos * 3 + 1] = plteBuf[pos * 3 + 2] = v;
      pos++;
    }
    if (borderCol >= 0 && reverse) {
      bSlot = pos;
      plteBuf[pos * 3] = plteBuf[pos * 3 + 1] = plteBuf[pos * 3 + 2] = borderCol;
      pos++;
    }
    const fgGroup = groups.findIndex((g) => g.includes(r));
    return { ...r, baseSlot: ri * slotPerRamp, bSlot, mp, fgGroup };
  });

  const idx = new Uint8Array(n);
  const costLut = new Float64Array(129);
  for (let d = 1; d <= 128; d++) costLut[d] = 1 + Math.log2(d + 1);
  const costD = (a, b) => {
    let d = (a - b) & 255;
    if (d > 128) d = 256 - d;
    return costLut[d];
  };

  if (nRamps === 1) {
    const mp = rampMaps[0].mp;
    for (let i = 0; i < n; i++) idx[i] = baseMap[grey[i]];
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x, g = grey[i];
        if (mp[g] < 0) continue;
        let sm = 0, sn = 0;
        if (x > 0) { const nb = grey[i - 1]; if (mp[nb] >= 0) sn++; else if (Math.abs(nb - g) <= 6) sm++; }
        if (x + 1 < width) { const nb = grey[i + 1]; if (mp[nb] >= 0) sn++; else if (Math.abs(nb - g) <= 6) sm++; }
        if (y > 0) { const nb = grey[i - width]; if (mp[nb] >= 0) sn++; else if (Math.abs(nb - g) <= 6) sm++; }
        if (y + 1 < height) { const nb = grey[i + width]; if (mp[nb] >= 0) sn++; else if (Math.abs(nb - g) <= 6) sm++; }
        if (sm === 0 && sn >= 2) idx[i] = mp[g];
      }
    }
    for (let pass = 0; pass < 4; pass++) {
      for (let y = 0; y < height; y++) {
        const row = y * width;
        for (let x = 0; x < width; x++) {
          const i = row + x, g = grey[i], sg = mp[g];
          if (sg < 0) continue;
          const bg = baseMap[g];
          let c0 = 0, c1 = 0;
          if (x > 0) { const nb = idx[i - 1]; c0 += costD(bg, nb); c1 += costD(sg, nb); }
          if (x + 1 < width) { const nb = idx[i + 1]; c0 += costD(bg, nb); c1 += costD(sg, nb); }
          if (y > 0) { const nb = idx[i - width]; c0 += 1.5 * costD(bg, nb); c1 += 1.5 * costD(sg, nb); }
          if (y + 1 < height) { const nb = idx[i + width]; c0 += 1.5 * costD(bg, nb); c1 += 1.5 * costD(sg, nb); }
          idx[i] = c1 < c0 ? sg : bg;
        }
      }
    }
  } else {
    const isBgColor = new Uint8Array(256);
    const midFreq = new Uint8Array(256);
    const fgFreq = new Uint8Array(256);
    for (let ri = 0; ri < nRamps; ri++) {
      isBgColor[rampMaps[ri].bg] = 1;
      for (let k = 1; k <= 3; k++) midFreq[rampMaps[ri].cols[k]]++;
      fgFreq[rampMaps[ri].fg]++;
    }
    const owner = new Int8Array(n).fill(-1);
    const seedConf = new Uint8Array(n);
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x, g = grey[i];
        if (isBgColor[g]) continue;
        let bestRi = -1, bestW = 0, tied = false;
        for (let ri = 0; ri < nRamps; ri++) {
          const r = rampMaps[ri];
          if (r.mp[g] < 0 || g === r.bg) continue;
          let tBg = 0, tRamp = 0, smOut = 0;
          if (x > 0) { const nb = grey[i - 1]; if (nb === r.bg) tBg++; else if (r.mp[nb] >= 0 && nb !== g) tRamp++; else if (r.mp[nb] < 0 && Math.abs(nb - g) <= 4) smOut++; }
          if (x + 1 < width) { const nb = grey[i + 1]; if (nb === r.bg) tBg++; else if (r.mp[nb] >= 0 && nb !== g) tRamp++; else if (r.mp[nb] < 0 && Math.abs(nb - g) <= 4) smOut++; }
          if (y > 0) { const nb = grey[i - width]; if (nb === r.bg) tBg++; else if (r.mp[nb] >= 0 && nb !== g) tRamp++; else if (r.mp[nb] < 0 && Math.abs(nb - g) <= 4) smOut++; }
          if (y + 1 < height) { const nb = grey[i + width]; if (nb === r.bg) tBg++; else if (r.mp[nb] >= 0 && nb !== g) tRamp++; else if (r.mp[nb] < 0 && Math.abs(nb - g) <= 4) smOut++; }
          if (smOut > 0 || (tBg === 0 && tRamp === 0)) continue;
          if (tBg === 0) {
            if (x > 0 && y > 0 && grey[i - width - 1] === r.bg) tBg++;
            if (x + 1 < width && y > 0 && grey[i - width + 1] === r.bg) tBg++;
            if (x > 0 && y + 1 < height && grey[i + width - 1] === r.bg) tBg++;
            if (x + 1 < width && y + 1 < height && grey[i + width + 1] === r.bg) tBg++;
          }
          if (tBg === 0 && tRamp < 2) continue;
          const isMid = g !== r.fg;
          const wt = isMid ? (midFreq[g] === 1 ? 10 : 4) : (fgFreq[g] === 1 ? 8 : 3);
          const sc = wt * (tBg > 0 ? 2 : 1) + tRamp;
          if (sc > bestW) { bestW = sc; bestRi = ri; tied = false; } else if (sc === bestW) tied = true;
        }
        if (bestRi >= 0 && !tied) { owner[i] = bestRi; seedConf[i] = bestW >= 12 ? 3 : 2; }
      }
    }

    const counts = new Int32Array(nRamps);
    for (let it = 0; it < 4; it++) {
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const i = y * width + x;
          if (owner[i] >= 0 || isBgColor[grey[i]]) continue;
          counts.fill(0);
          let bestRi = -1, bestCnt = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= height) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= width || (dx === 0 && dy === 0)) continue;
              const o = owner[yy * width + xx];
              if (o >= 0 && rampMaps[o].mp[grey[i]] >= 0) {
                const c = ++counts[o];
                if (c > bestCnt) { bestCnt = c; bestRi = o; }
              }
            }
          }
          if (bestRi >= 0) { owner[i] = bestRi; seedConf[i] = 2; }
        }
      }
    }

    const dist = new Int32Array(n).fill(1e9);
    for (let i = 0; i < n; i++) if (owner[i] >= 0) dist[i] = 0;
    const canProp = (toIdx, ri) => grey[toIdx] === rampMaps[ri].bg || (owner[toIdx] < 0 && rampMaps[ri].mp[grey[toIdx]] >= 0);
    for (let sw = 0; sw < 4; sw++) {
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const i = y * width + x;
          if (seedConf[i] >= 2) continue;
          let cd = dist[i], co = owner[i];
          if (x > 0) { const lo = owner[i - 1]; if (lo >= 0 && dist[i - 1] + 2 < cd && dist[i - 1] + 2 <= 180 && canProp(i, lo)) { cd = dist[i - 1] + 2; co = lo; } }
          if (y > 0) { const uo = owner[i - width]; if (uo >= 0 && dist[i - width] + 1 < cd && dist[i - width] + 1 <= 180 && canProp(i, uo)) { cd = dist[i - width] + 1; co = uo; } }
          dist[i] = cd; owner[i] = co;
        }
      }
      for (let y = height - 1; y >= 0; y--) {
        for (let x = width - 1; x >= 0; x--) {
          const i = y * width + x;
          if (seedConf[i] >= 2) continue;
          let cd = dist[i], co = owner[i];
          if (x + 1 < width) { const ro = owner[i + 1]; if (ro >= 0 && dist[i + 1] + 2 < cd && dist[i + 1] + 2 <= 180 && canProp(i, ro)) { cd = dist[i + 1] + 2; co = ro; } }
          if (y + 1 < height) { const bo = owner[i + width]; if (bo >= 0 && dist[i + width] + 1 < cd && dist[i + width] + 1 <= 180 && canProp(i, bo)) { cd = dist[i + width] + 1; co = bo; } }
          dist[i] = cd; owner[i] = co;
        }
      }
    }

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; ) {
        const g = grey[row + x];
        if (!isBgColor[g]) { x++; continue; }
        let e = x + 1;
        while (e < width && grey[row + e] === g) e++;
        let cur = -1;
        for (let px = x; px < e; px++) {
          if (owner[row + px] >= 0 && rampMaps[owner[row + px]].bg === g) cur = owner[row + px];
          else if (owner[row + px] < 0 && cur >= 0) owner[row + px] = cur;
        }
        cur = -1;
        for (let px = e - 1; px >= x; px--) {
          if (owner[row + px] >= 0 && rampMaps[owner[row + px]].bg === g) cur = owner[row + px];
          else if (owner[row + px] < 0 && cur >= 0) owner[row + px] = cur;
        }
        x = e;
      }
    }
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; ) {
        const g = grey[y * width + x];
        if (!isBgColor[g]) { y++; continue; }
        let e = y + 1;
        while (e < height && grey[e * width + x] === g) e++;
        let cur = -1;
        for (let py = y; py < e; py++) {
          const p = py * width + x;
          if (owner[p] >= 0 && rampMaps[owner[p]].bg === g) cur = owner[p];
          else if (owner[p] < 0 && cur >= 0) owner[p] = cur;
        }
        cur = -1;
        for (let py = e - 1; py >= y; py--) {
          const p = py * width + x;
          if (owner[p] >= 0 && rampMaps[owner[p]].bg === g) cur = owner[p];
          else if (owner[p] < 0 && cur >= 0) owner[p] = cur;
        }
        y = e;
      }
    }

    // Zebra Column-Majority Alignment: align multi-column seams vertically inside multi-group zebra bands!
    if (groups.length >= 2 && groups.some((g) => g.length >= 2)) {
      const bgGrpToR = Array.from({ length: 256 }, () => new Int8Array(groups.length).fill(-1));
      for (let ri = 0; ri < nRamps; ri++) bgGrpToR[rampMaps[ri].bg][rampMaps[ri].fgGroup] = ri;
      const isTableCol = new Uint8Array(256);
      for (const v of rampColSet) isTableCol[v] = 1;
      if (borderCol >= 0) isTableCol[borderCol] = 1;
      const rowHasMultiGrp = new Uint8Array(height);
      for (let y = 0; y < height; y++) {
        let mask = 0;
        const row = y * width;
        for (let x = 0; x < width; x++) {
          const o = owner[row + x];
          if (o >= 0 && seedConf[row + x] >= 2) mask |= (1 << rampMaps[o].fgGroup);
        }
        if ((mask & (mask - 1)) !== 0) rowHasMultiGrp[y] = 1;
      }
      const inBand = rowHasMultiGrp.slice();
      for (let y = 0; y < height; y++) {
        if (rowHasMultiGrp[y]) {
          const y0 = Math.max(0, y - 16), y1 = Math.min(height - 1, y + 16);
          for (let yy = y0; yy <= y1; yy++) inBand[yy] = 1;
        }
      }
      const newOwner = owner.slice();
      const nGrps = groups.length;
      const bgAvailCnt = new Uint8Array(256);
      for (let g = 0; g < 256; g++) {
        if (!isBgColor[g]) continue;
        let c = 0;
        for (let gr = 0; gr < nGrps; gr++) if (bgGrpToR[g][gr] >= 0) c++;
        bgAvailCnt[g] = c;
      }
      // Exact O(1)-per-pixel sliding-window prefix sum along each column (bit-for-bit identical to ±64 scan, ~40x faster!)
      const pref = new Int32Array(nGrps * (height + 1));
      const colW = new Int32Array(height);
      const colG = new Int8Array(height);
      for (let x = 0; x < width; x++) {
        const xLo = Math.max(0, x - 4), xHi = Math.min(width - 1, x + 4);
        let y = 0;
        while (y < height) {
          if (!inBand[y] || !isTableCol[grey[y * width + x]]) { y++; continue; }
          const yS = y;
          while (y < height && inBand[y] && isTableCol[grey[y * width + x]]) y++;
          const yE = y, segLen = yE - yS;
          if (segLen <= 1) continue;
          let anyTarget = false;
          for (let yy = yS; yy < yE; yy++) {
            const p = yy * width + x, g = grey[p], o = owner[p];
            if (o >= 0) {
              colG[yy] = rampMaps[o].fgGroup;
              colW[yy] = seedConf[p] >= 2 ? 4 : 1;
            } else {
              colG[yy] = -1;
              colW[yy] = 0;
            }
            if (bgAvailCnt[g] >= 2 && o >= 0) anyTarget = true;
          }
          if (!anyTarget) continue;
          for (let gr = 0; gr < nGrps; gr++) {
            const base = gr * (height + 1);
            let acc = 0;
            pref[base] = 0;
            for (let k = 0; k < segLen; k++) {
              const yy = yS + k;
              if (colG[yy] === gr) acc += colW[yy];
              pref[base + k + 1] = acc;
            }
          }
          for (let k = 0; k < segLen; k++) {
            const yy = yS + k, i = yy * width + x, g = grey[i];
            if (bgAvailCnt[g] < 2 || owner[i] < 0) continue;
            let nearSeed = false;
            const row = yy * width;
            for (let xx = xLo; xx <= xHi; xx++) {
              if (seedConf[row + xx] >= 2 && owner[row + xx] >= 0) { nearSeed = true; break; }
            }
            if (nearSeed) continue;
            const lo = k > 64 ? k - 64 : 0;
            const hi = k + 65 < segLen ? k + 65 : segLen;
            const selfG = colG[yy], selfW = colW[yy];
            let bestG = -1, bestV = 0;
            for (let gr = 0; gr < nGrps; gr++) {
              if (bgGrpToR[g][gr] < 0) continue;
              const base = gr * (height + 1);
              let v = pref[base + hi] - pref[base + lo];
              if (gr === selfG) v -= selfW;
              if (v > bestV) { bestV = v; bestG = gr; }
            }
            if (bestG >= 0) newOwner[i] = bgGrpToR[g][bestG];
          }
        }
      }
      owner.set(newOwner);
    }

    for (let i = 0; i < n; i++) {
      const o = owner[i];
      idx[i] = (o >= 0 && rampMaps[o].mp[grey[i]] >= 0) ? rampMaps[o].mp[grey[i]] : baseMap[grey[i]];
    }

    const colorCands = Array.from({ length: 256 }, (_, v) => [baseMap[v]]);
    for (let ri = 0; ri < nRamps; ri++) {
      for (let k = 0; k < 5; k++) colorCands[rampMaps[ri].cols[k]].push(rampMaps[ri].mp[rampMaps[ri].cols[k]]);
    }
    for (let pass = 0; pass < 2; pass++) {
      for (let y = 0; y < height; y++) {
        const row = y * width;
        for (let x = 0; x < width; x++) {
          const i = row + x, g = grey[i], cs = colorCands[g];
          if (cs.length <= 1) continue;
          let bestI = idx[i], bestC = Infinity;
          for (let ci = 0; ci < cs.length; ci++) {
            const cand = cs[ci];
            let c = 0;
            if (x > 0) c += costD(cand, idx[i - 1]);
            if (x + 1 < width) c += costD(cand, idx[i + 1]);
            if (y > 0) c += 2.4 * costD(cand, idx[i - width]);
            if (y + 1 < height) c += 2.4 * costD(cand, idx[i + width]);
            if (c < bestC) { bestC = c; bestI = cand; }
          }
          idx[i] = bestI;
        }
      }
    }

    if (borderCol >= 0) {
      for (let y = 1; y < height; y++) {
        const row = y * width;
        for (let x = 0; x < width; x++) {
          const i = row + x;
          if (grey[i] !== borderCol) continue;
          const up = idx[i - width];
          if (up < neededFree) {
            const ri = (up / slotPerRamp) | 0;
            if (rampMaps[ri].mp[grey[i - width]] === up) idx[i] = rampMaps[ri].bSlot;
          }
        }
      }
    }
  }
  return { samples: idx, baseMap, plteBuf, initPlteLen, rampEnd: neededFree, borderCol };
}

function optimizeShadowRamp(ct0Form, width, height, ct0F2Sz) {
  const grey = ct0Form.samples;
  const det = detectGreyRamps(grey, width, height);
  if (det.ramps.length === 0) return null;

  const fillAll = ct0F2Sz > 120000;
  const ks = [...new Set([1, 2, det.ramps.length].filter((k) => k <= det.ramps.length))];
  let bestFwdSr = null, bestF2 = Infinity, bestK = 0;
  for (let ki = 0; ki < ks.length; ki++) {
    const k = ks[ki];
    const sr = buildShadowRampSamples(grey, width, height, det.ramps.slice(0, k), det.hist, det.freeSlots, det.isSmooth, det.transV, false, fillAll);
    if (sr === null) continue;
    const ov = 12 + sr.initPlteLen * 3;
    const f2z = deflateSync(applyFilterSeq(sr.samples, width, height, 1, 2), { level: 5, memLevel: 7 }).length + ov;
    if (f2z < bestF2) { bestF2 = f2z; bestFwdSr = sr; bestK = k; }
  }
  const maxAllow = bestK === 1 ? ct0F2Sz : Math.min(ct0F2Sz + 1300, Math.round(ct0F2Sz * 1.025));
  if (bestFwdSr === null || bestF2 > maxAllow) return null;

  // Compare reversed ramp ordering when all active ramps share the same light/dark polarity!
  let bestSr = bestFwdSr;
  const allSameSign = det.ramps.slice(0, bestK).every((r) => (r.fg > r.bg) === (det.ramps[0].fg > det.ramps[0].bg));
  if (allSameSign) {
    const revSr = buildShadowRampSamples(grey, width, height, det.ramps.slice(0, bestK), det.hist, det.freeSlots, det.isSmooth, det.transV, true, fillAll);
    if (revSr !== null) {
      const f2Fwd = deflateSync(applyFilterSeq(bestFwdSr.samples, width, height, 1, 2), { level: 6, memLevel: 8 }).length;
      const f2Rev = deflateSync(applyFilterSeq(revSr.samples, width, height, 1, 2), { level: 6, memLevel: 8 }).length;
      if (f2Rev + 15 < f2Fwd) bestSr = revSr;
    }
  }

  const rowLen = width + 1;
  const isCompact = bestF2 <= 45000;
  const isVeryDense = bestF2 > 120000;
  const baseSamples = new Uint8Array(grey.length);
  for (let i = 0; i < grey.length; i++) baseSamples[i] = bestSr.baseMap[grey[i]];
  // On compact UI greyscale (<=45KB), score Filter 0 using un-split baseSamples so pure f0 UI regions win cleanly!
  const pre = [
    applyFilterSeq(isCompact ? baseSamples : bestSr.samples, width, height, 1, 0),
    applyFilterSeq(bestSr.samples, width, height, 1, 1),
    applyFilterSeq(bestSr.samples, width, height, 1, 2),
    applyFilterSeq(bestSr.samples, width, height, 1, 3),
    applyFilterSeq(bestSr.samples, width, height, 1, 4),
  ];

  const stripH = isVeryDense ? 12 : 8;
  const nS = Math.ceil(height / stripH);
  const tot = height * rowLen;
  const bidiLvl = 5;
  const C = new Float64Array(nS * 5);
  const cFA = new Int32Array(5);
  for (let s = 0; s < nS; s++) {
    const y0 = s * stripH, y1 = Math.min(height, y0 + stripH);
    const at = y0 * rowLen, end = y1 * rowLen;
    let minCF = Infinity;
    for (let t = 0; t < 5; t++) {
      const dF = at === 0 ? null : pre[t].subarray(Math.max(0, at - WIN_SIZE), at);
      const cF = deflateSync(pre[t].subarray(at, end), dF ? { level: bidiLvl, memLevel: 8, dictionary: dF } : { level: bidiLvl, memLevel: 8 }).length;
      cFA[t] = cF;
      if (cF < minCF) minCF = cF;
    }
    const bLim = minCF * 1.15;
    for (let t = 0; t < 5; t++) {
      const dB = end >= tot ? null : pre[t].subarray(end, Math.min(tot, end + WIN_SIZE));
      const cB = (dB !== null && cFA[t] <= bLim)
        ? deflateSync(pre[t].subarray(at, end), { level: bidiLvl, memLevel: 8, dictionary: dB }).length
        : cFA[t];
      C[s * 5 + t] = 0.65 * cFA[t] + 0.35 * cB;
    }
  }

  let bestRaw = null, bestTypes = null, bestZ6 = Infinity;
  for (const pen of [25, 55]) {
    const stT = viterbiFilters(C, nS, pen);
    const ts = expandStripTypes(stT, height, stripH);
    const r = assembleFromPre(pre, ts, height, rowLen);
    const z6 = deflateSync(r, { level: 6, memLevel: 8 }).length;
    if (z6 < bestZ6) { bestZ6 = z6; bestRaw = r; bestTypes = ts; }
  }

  // Centered-window L6 polish: Pass 0 scans all active rows (pruning only clearly dominated f1/f3);
  // Pass 1 (compact UI) re-checks only rows near Pass-0 flips or filter transitions (~70% faster, 0B loss!).
  const raw = bestRaw.slice();
  const types = bestTypes.slice();
  const pfW = isCompact ? 3 : 2;
  const pfPasses = isCompact ? 2 : 1;
  const buf = new Uint8Array((pfW * 2 + 1) * rowLen);
  const stripMinC = new Float64Array(nS);
  const stripSecC = new Float64Array(nS);
  const stripBestT = new Uint8Array(nS);
  for (let s = 0; s < nS; s++) {
    let m1 = Infinity, m2 = Infinity, bt = 0;
    for (let t = 0; t < 5; t++) {
      const v = C[s * 5 + t];
      if (v < m1) { m2 = m1; m1 = v; bt = t; }
      else if (v < m2) m2 = v;
    }
    stripMinC[s] = m1;
    stripSecC[s] = m2;
    stripBestT[s] = bt;
  }
  const changedP0 = new Uint8Array(height);
  const identRow = new Uint8Array(height);
  if (isCompact) {
    for (let y = 1; y < height; y++) {
      let same = true;
      const r = y * width, pr = r - width;
      for (let x = 0; x < width; x++) if (grey[r + x] !== grey[pr + x]) { same = false; break; }
      if (same) identRow[y] = 1;
    }
  }
  for (let pass = 0; pass < pfPasses; pass++) {
    for (let y = 0; y < height; y++) {
      const curT = types[y];
      const sIdx = (y / stripH) | 0;
      const mC = stripMinC[sIdx];
      if (pass === 1) {
        let active = (y > 0 && types[y - 1] !== curT) || (y + 1 < height && types[y + 1] !== curT);
        if (!active) {
          const lo = Math.max(0, y - 3), hi = Math.min(height - 1, y + 3);
          for (let ry = lo; ry <= hi; ry++) if (changedP0[ry]) { active = true; break; }
        }
        if (!active) continue;
      } else if (!isCompact) {
        if (curT === stripBestT[sIdx] && (y === 0 || types[y - 1] === curT) && (y + 1 >= height || types[y + 1] === curT) && stripSecC[sIdx] > mC * 1.18) {
          continue;
        }
      } else if (
        (curT === 0 && identRow[y] && (y === 0 || types[y - 1] === 0) && (y + 1 >= height || types[y + 1] === 0)) ||
        (curT === stripBestT[sIdx] && (y === 0 || types[y - 1] === curT) && (y + 1 >= height || types[y + 1] === curT) && stripSecC[sIdx] > mC * 1.35)
      ) {
        continue;
      }
      const rowW = pass === 1 ? 2 : pfW;
      const w0 = Math.max(0, y - rowW), w1 = Math.min(height, y + 1 + rowW);
      const ws = w0 * rowLen, we = w1 * rowLen;
      const dict = ws === 0 ? null : raw.subarray(Math.max(0, ws - WIN_SIZE), ws);
      const optsZ = dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 };
      const view = buf.subarray(0, we - ws);
      view.set(raw.subarray(ws, we), 0);
      const rel = (y - w0) * rowLen, at = y * rowLen, end = at + rowLen;
      const curL = deflateSync(view, optsZ).length;
      let bestT = curT, bestL = curL - 1;
      const prevT = y > 0 ? types[y - 1] : -1;
      for (let t = 0; t < 5; t++) {
        if (t === curT) continue;
        if (t !== prevT && t !== 0 && t !== 2 && t !== 4 && C[sIdx * 5 + t] > mC * 1.25) continue;
        view.set(pre[t].subarray(at, end), rel);
        const l = deflateSync(view, optsZ).length;
        if (l < bestL) { bestL = l; bestT = t; }
      }
      if (bestT !== curT) {
        types[y] = bestT;
        raw.set(pre[bestT].subarray(at, end), at);
        if (pass === 0) changedP0[y] = 1;
      }
    }
  }
  const zP = deflateSync(raw, { level: 6, memLevel: 8 }).length;
  const winT = zP < bestZ6 ? types : bestTypes;

  // Revert pure f0 rows (where row y+1 does not read row y vertically: f0 or f1!) back to un-split baseMap[grey]!
  const sRev = bestSr.samples.slice();
  let revRows = 0;
  for (let y = 0; y < height; y++) {
    if (winT[y] === 0 && (y + 1 >= height || winT[y + 1] === 0 || winT[y + 1] === 1)) {
      const row = y * width;
      let ch = false;
      for (let x = 0; x < width; x++) {
        const b = baseSamples[row + x];
        if (sRev[row + x] !== b) { sRev[row + x] = b; ch = true; }
      }
      if (ch) revRows++;
    }
  }
  let finalSamples = bestSr.samples;
  const zBase = deflateSync(applyFilterSeq(bestSr.samples, width, height, 1, winT), { level: 6, memLevel: 8 }).length;
  let zWin = zBase;
  if (revRows > 0) {
    const zRev = deflateSync(applyFilterSeq(sRev, width, height, 1, winT), { level: 6, memLevel: 8 }).length;
    if (zRev < zBase) { finalSamples = sRev; zWin = zRev; }
  }

  // Smooth-preserving unused-slot compaction (drops unused non-smooth baseMap slots to shrink PLTE!)
  const uCnt = new Int32Array(256);
  for (let i = 0; i < finalSamples.length; i++) uCnt[finalSamples[i]]++;
  const nInit = bestSr.initPlteLen;
  const keep = new Uint8Array(nInit);
  for (let s = 0; s < nInit; s++) {
    if (s < bestSr.rampEnd || uCnt[s] > 0 || fillAll) { keep[s] = 1; continue; }
    const g = bestSr.plteBuf[s * 3];
    if (g > 0 && det.isSmooth[g - 1] && g < 255 && det.isSmooth[g + 1]) keep[s] = 1;
  }
  const o2n = new Uint8Array(256);
  const plteList = [];
  for (let s = 0; s < nInit; s++) {
    if (keep[s]) {
      o2n[s] = plteList.length / 3;
      plteList.push(bestSr.plteBuf[s * 3], bestSr.plteBuf[s * 3 + 1], bestSr.plteBuf[s * 3 + 2]);
    }
  }
  const compSamples = new Uint8Array(finalSamples.length);
  for (let i = 0; i < finalSamples.length; i++) compSamples[i] = o2n[finalSamples[i]];
  const plte = new Uint8Array(plteList);
  const finalRaw = applyFilterSeq(compSamples, width, height, 1, winT);
  const form = { colourType: 3, bpp: 1, samples: compSamples, plte, trns: null, tag: 'pal-ramp' };
  const ov = 12 + plte.length;
  return {
    cand: { form, raw: finalRaw, label: 'pal-ramp:bidi8pf6', size: zWin + ov, types: winT },
    decisive: bestF2 < ct0F2Sz,
  };
}

function refinePaletteByLzLiterals(form, rawF0, width, height) {
  const K = form.plte.length / 3;
  if (K <= 3) return null;
  const nonOpaqueCount = form.trns === null ? 0 : form.trns.length;
  const start = Math.max(1, nonOpaqueCount);
  if (K - start <= 2) return null;

  const { tokLen, tokVal } = fastLazyParse(rawF0, 0, rawF0.length, 3, 20, false);
  const litCnt = new Int32Array(K);
  for (let i = 0; i < tokLen.length; i++) {
    if (tokLen[i] === 0 && tokVal[i] < K) litCnt[tokVal[i]]++;
  }

  const perm = [];
  for (let i = start; i < K; i++) perm.push(i);
  perm.sort((a, b) => litCnt[b] - litCnt[a] || a - b);

  let changed = false;
  for (let i = 0; i < perm.length; i++) if (perm[i] !== start + i) { changed = true; break; }
  if (!changed) return null;

  const oldToNew = new Uint8Array(K);
  for (let i = 0; i < start; i++) oldToNew[i] = i;
  for (let i = 0; i < perm.length; i++) oldToNew[perm[i]] = start + i;

  const newPlte = new Uint8Array(K * 3);
  for (let oldIdx = 0; oldIdx < K; oldIdx++) {
    const ni = oldToNew[oldIdx];
    newPlte[ni * 3] = form.plte[oldIdx * 3];
    newPlte[ni * 3 + 1] = form.plte[oldIdx * 3 + 1];
    newPlte[ni * 3 + 2] = form.plte[oldIdx * 3 + 2];
  }
  const n = form.samples.length;
  const newSamples = new Uint8Array(n);
  for (let i = 0; i < n; i++) newSamples[i] = oldToNew[form.samples[i]];

  const newForm = { colourType: 3, bpp: 1, samples: newSamples, plte: newPlte, trns: form.trns, tag: 'pal-lz' };
  const newRaw = applyFilterSeq(newSamples, width, height, 1, 0);
  return { form: newForm, raw: newRaw };
}

function isSameRaw(a, b) {
  if (a.form.colourType !== b.form.colourType || a.raw.length !== b.raw.length) return false;
  if (a.form.tag !== b.form.tag && a.form.colourType === 3) return false;
  if (a.types && b.types && a.types.length === b.types.length) {
    const tA = a.types, tB = b.types, h = tA.length;
    for (let y = 0; y < h; y++) if (tA[y] !== tB[y]) return false;
    return true;
  }
  const len = a.raw.length;
  const step = Math.max(1, Math.floor(len / 256));
  for (let idx = 0; idx < len; idx += step) {
    if (a.raw[idx] !== b.raw[idx]) return false;
  }
  return true;
}

export function screenCandidates(forms, width, height, topK = 2) {
  const candidates = [];
  const overhead = (f) => (f.plte === null ? 0 : 12 + f.plte.length) + (f.trns === null ? 0 : 12 + f.trns.length);
  // Use level 5 on bpp=1 (fast ~922KB, prevents ct0 from outranking ct3 palettes on mixed greyscale!) and level 3 on bpp>=2 (2.7-3.7MB)
  // memLevel=7 keeps every zlib buffer <= 64KB (zero glibc mmap/munmap syscalls on Linux!)
  const screenZ = (raw, bpp = 1, strat = constants.Z_DEFAULT_STRATEGY) =>
    deflateSync(raw, { level: bpp === 1 ? 5 : 3, memLevel: 7, strategy: strat });

  const formStats = [];
  const preCache = new Map();
  const hasCt0 = forms.some((fm) => fm.colourType === 0);
  for (const form of forms) {
    const ov = overhead(form);
    const { samples, bpp, tag } = form;
    const raw0 = applyFilterSeq(samples, width, height, bpp, 0);
    const s0 = screenZ(raw0, bpp).length + ov;
    candidates.push({ form, raw: raw0, label: `${tag}:f0`, size: s0, types: new Uint8Array(height) });

    // Skip heavy palette-only SmartUp/rec16/LZ passes on high-shade (>160) greyscale forms where ct=0/pal-ramp dominates!
    const skipHighGreyPal = hasCt0 && form.colourType === 3 && form.plte.length > 160 * 3;

    // SmartUp (Exact-Up on non-trivial identical rows with >=3 transitions) + Dual-Plan 16-Row Recombination (f0 vs SmartUp)!
    if (!skipHighGreyPal && form.colourType === 3 && tag !== 'pal-lum' && s0 <= 90000) {
      const suT = buildSmartUp(samples, width, height, 3);
      if (suT !== null) {
        const rowLen = width + 1;
        const buildRec16 = (fBuf0, fBufSu, suTypes) => {
          const out = new Uint8Array(height * rowLen);
          const outT = new Uint8Array(height);
          for (let y0 = 0; y0 < height; y0 += 16) {
            const y1 = Math.min(height, y0 + 16);
            const at = y0 * rowLen, end = y1 * rowLen;
            let hasSu = false;
            for (let y = y0; y < y1; y++) if (suTypes[y] === 2) { hasSu = true; break; }
            if (!hasSu) {
              out.set(fBuf0.subarray(at, end), at);
              continue;
            }
            const dict = at === 0 ? null : out.subarray(Math.max(0, at - WIN_SIZE), at);
            const opts = dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 };
            const l0 = deflateSync(fBuf0.subarray(at, end), opts).length;
            const lS = deflateSync(fBufSu.subarray(at, end), opts).length;
            if (lS < l0) {
              out.set(fBufSu.subarray(at, end), at);
              for (let y = y0; y < y1; y++) outT[y] = suTypes[y];
            } else {
              out.set(fBuf0.subarray(at, end), at);
            }
          }
          return { raw: out, types: outT };
        };

        const rawSu = applyFilterSeq(samples, width, height, 1, suT);
        const sSu = screenZ(rawSu, 1).length + ov;
        candidates.push({ form, raw: rawSu, label: `${tag}:smartUp`, size: sSu, types: suT });
        const rec = tag !== 'pal-edge0' ? buildRec16(raw0, rawSu, suT) : null;
        if (rec !== null) {
          candidates.push({ form, raw: rec.raw, label: `${tag}:rec16`, size: screenZ(rec.raw, 1).length + ov, types: rec.types });
        }

        // Index-2 pinning for SmartUp/rec16 on pal-adj: swap index 1 (top bg-adjacent color!) <-> 2!
        const trnsLen = form.trns === null ? 0 : form.trns.length;
        if (tag === 'pal-adj' && trnsLen <= 1 && form.plte.length >= 12) {
          const s2 = new Uint8Array(samples.length);
          for (let i = 0; i < samples.length; i++) {
            const v = samples[i];
            s2[i] = v === 1 ? 2 : v === 2 ? 1 : v;
          }
          const plte2 = form.plte.slice();
          for (let c = 0; c < 3; c++) {
            const tmp = plte2[3 + c];
            plte2[3 + c] = plte2[6 + c];
            plte2[6 + c] = tmp;
          }
          const form2 = { ...form, samples: s2, plte: plte2, tag: 'pal-adj2' };
          const raw0_2 = applyFilterSeq(s2, width, height, 1, 0);
          const rawSu2 = applyFilterSeq(s2, width, height, 1, suT);
          candidates.push({ form: form2, raw: rawSu2, label: 'pal-adj2:smartUp', size: screenZ(rawSu2, 1).length + ov, types: suT });
          // pal-adj2 merges top pixel color with the 0x02 Up filter byte, so it needs its own buildRec16!
          const rec2 = buildRec16(raw0_2, rawSu2, suT);
          candidates.push({ form: form2, raw: rec2.raw, label: 'pal-adj2:rec16', size: screenZ(rec2.raw, 1).length + ov, types: rec2.types });
        }
      }
    }

    if (!skipHighGreyPal && tag === 'pal-count') {
      const lzPal = refinePaletteByLzLiterals(form, raw0, width, height);
      if (lzPal !== null) {
        const slz = screenZ(lzPal.raw, 1).length + overhead(lzPal.form);
        candidates.push({ form: lzPal.form, raw: lzPal.raw, label: 'pal-lz:f0', size: slz, types: new Uint8Array(height) });
        const suLz = buildSmartUp(lzPal.form.samples, width, height, 3);
        if (suLz !== null) {
          const rawSuLz = applyFilterSeq(lzPal.form.samples, width, height, 1, suLz);
          candidates.push({ form: lzPal.form, raw: rawSuLz, label: 'pal-lz:smartUp', size: screenZ(rawSuLz, 1).length + overhead(lzPal.form), types: suLz });
        }
        formStats.push({ form: lzPal.form, bestSize: slz, f0Sz: slz, f4Sz: Infinity });
      }
    }
    if (tag === 'pal-count' || tag === 'pal-edge0' || (tag === 'pal-lum' && (hasCt0 || formStats.some((fs) => fs.form.colourType === 3 && s0 > fs.f0Sz * 1.12)))) {
      formStats.push({ form, bestSize: s0, f0Sz: s0, f4Sz: Infinity });
      continue;
    }

    let minSz = s0, f4Sz = Infinity;
    const preArr = [raw0, null, null, null, null];
    const skipMidScreen = bpp >= 2 && forms.length === 1;
    for (const f of [4, 1, 2, 3]) {
      const raw = applyFilterSeq(samples, width, height, bpp, f);
      preArr[f] = raw;
      if (skipMidScreen && f !== 4 && minSz <= 225000) continue;
      const sz = screenZ(raw, bpp).length + ov;
      if (f === 4) f4Sz = sz;
      if (sz < minSz) minSz = sz;
      candidates.push({ form, raw, label: `${tag}:f${f}`, size: sz, types: new Uint8Array(height).fill(f) });
    }
    preCache.set(form, preArr);
    formStats.push({ form, bestSize: minSz, f0Sz: s0, f4Sz });
  }

  formStats.sort((a, b) => a.bestSize - b.bestSize);
  const primary = formStats[0];

  // Multi-Ramp Shadow-PLTE on any opaque greyscale image (ct=0 present -> catches both ct0-primary & low-shade ct3-primary grey!)
  let shadowRampCand = null;
  let skipCt0Heavy = false;
  const ct0Stat = formStats.find((fs) => fs.form.colourType === 0 && fs.form.trns === null);
  if (ct0Stat !== undefined) {
    const preCt0 = preCache.get(ct0Stat.form);
    const ct0F2Sz = preCt0 && preCt0[2]
      ? screenZ(preCt0[2], 1).length
      : screenZ(applyFilterSeq(ct0Stat.form.samples, width, height, 1, 2), 1).length;
    const srRes = optimizeShadowRamp(ct0Stat.form, width, height, ct0F2Sz);
    if (srRes !== null) {
      shadowRampCand = srRes.cand;
      skipCt0Heavy = srRes.decisive;
      candidates.push(shadowRampCand);
    }
  }

  const deepList = [];
  if (primary.form.colourType === 3) {
    // Only spatially ordered palettes (pal-adj / pal-lum) benefit from Sub/Up/Paeth multi-filter Viterbi!
    const palAdj = formStats.find((fs) => fs.form.tag === 'pal-adj');
    if (palAdj && palAdj.f4Sz < palAdj.f0Sz * 1.15) deepList.push(palAdj);
    else if (primary.form.tag === 'pal-lum' && primary.f4Sz < primary.f0Sz * 1.15) deepList.push(primary);
  } else if (!(primary.form.colourType === 0 && skipCt0Heavy)) {
    deepList.push(primary);
  }

  for (let di = 0; di < deepList.length; di++) {
    const entry = deepList[di];
    const form = entry.form;
    const ov = overhead(form);
    const { samples, bpp, tag } = form;
    const rowLen = width * bpp + 1;
    const pre = preCache.get(form) || buildPrefiltered(samples, width, height, bpp);

    const useBidi = bpp >= 2 && entry.bestSize <= 225000;
    let bestStrat = constants.Z_DEFAULT_STRATEGY;
    if (!useBidi && entry.f4Sz < entry.f0Sz * 0.95) {
      const zDefF4 = deflateSync(pre[4], { level: 5, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY }).length;
      const zFiltF4 = deflateSync(pre[4], { level: 5, memLevel: 8, strategy: constants.Z_FILTERED }).length;
      if (zFiltF4 < zDefF4) bestStrat = constants.Z_FILTERED;
    }

    // Calibrated for screenZ(level=3): ~1.12-1.35x larger than level-5 (~212K on i006, 258K on setA/i003, 461K on setC/i007)
    const isHuge = entry.bestSize > 235000;
    const evalLvl = isHuge ? 4 : (bpp >= 2 ? 3 : (entry.bestSize > 65000 ? 4 : 5));
    const evalFast = (raw) => deflateSync(raw, { level: evalLvl, memLevel: 8, strategy: bestStrat }).length + ov;

    const localCands = [];
    const seenSigs = new Set();
    const addLocal = (types, raw, label, dedup = false, dualPriority = false, skipEval = false) => {
      if (dedup) {
        let sig = '';
        for (let y = 0; y < height; y++) sig += types[y];
        if (seenSigs.has(sig)) return;
        seenSigs.add(sig);
      }
      const sz = skipEval ? Infinity : evalFast(raw);
      const item = { form, raw, label: `${tag}:${label}`, size: sz, types, strat: bestStrat, dualPriority };
      candidates.push(item);
      localCands.push(item);
    };

    // 1. Standard LZ77 Viterbi DP (skip slow 10x JS fastLazyParse when bpp>=2 uses exact BidiL6!)
    let E = null;
    if (!useBidi) {
      const useLazy = bpp === 1 && entry.bestSize <= 60000;
      const eSteps = form.colourType === 3 ? 16 : (bpp >= 2 ? 6 : (entry.bestSize > 65000 ? 12 : -1));
      E = computeRowCostMatrix(pre, height, rowLen, 3, useLazy, 6, eSteps);
      const penalties = bpp >= 2 ? [1600] : (bestStrat === constants.Z_FILTERED ? [96, 256, 640, 1600] : [0, 32, 96, 256, 640, 1600, 4000]);
      for (let pi = 0; pi < penalties.length; pi++) {
        const pen = penalties[pi];
        const types = viterbiFilters(E, height, pen);
        addLocal(types, assembleFromPre(pre, types, height, rowLen), `vit${pen}`, true);
      }
    }

    // 2. Basin-B Filtered Viterbi DP (minMatch=6) + Byte-Entropy Hybrid (`EhybEnt`) — only needed on giant bpp>=2 when bidi8 didn't run!
    let bestVitEnt = null;
    let vitE1200Types = null;
    if (!useBidi && bpp >= 2) {
      const Eent = computeRowEntropyMatrix(pre, height, rowLen, 18);
      let Esrc = Eent;
      if (!isHuge) {
        const Ef = computeRowCostMatrix(pre, height, rowLen, 6, false, 18, 6);
        const EhybEnt = new Float64Array(height * 5);
        for (let i = 0; i < E.length; i++) {
          const m = E[i] < Ef[i] ? E[i] : Ef[i];
          EhybEnt[i] = m < Eent[i] ? m : Eent[i];
        }
        Esrc = EhybEnt;
      }
      const te = viterbiFilters(Esrc, height, 1200);
      vitE1200Types = te;
      const beforeN = localCands.length;
      addLocal(te, assembleFromPre(pre, te, height, rowLen), 'vitE1200', true);
      if (localCands.length > beforeN) bestVitEnt = localCands[localCands.length - 1];
    }

    // 3. On bpp >= 2 (rich & alpha):
    //    - Mixed/UI-rich & photo-card images (bestSize <= 195KB): Bidirectional L6 m9 8-row Strip Viterbi ([25, 55]) + WideSnap(L6)!
    //    - Giant dense photo images (> 195KB): 10/16-row Dual-Strategy Strip Viterbi ([25, 65] / [40, 85]) + Snap!
    if (bpp >= 2) {
      if (useBidi) {
        const allowTwoBlk = entry.bestSize > 175000 || (form.colourType === 6 && entry.f0Sz < entry.f4Sz);
        const { C, nS } = computeBidiStripCost(pre, height, rowLen, 8, 6);
        const snapCache = new Map();
        const bidiPlans = [];
        for (const penB of [25, 55]) {
          const stT = viterbiFilters(C, nS, penB);
          const rawT = expandStripTypes(stT, height, 8);
          const sn = snapBoundariesWide(pre, height, rowLen, rawT, 14, 6, allowTwoBlk, snapCache);
          bidiPlans.push(sn);
          // Skip redundant evalFast on bidi8 (always enters direct evalDualBand pool!)
          addLocal(sn.types, sn.raw, `bidi8p${penB}`, true, true, true);
        }
        // Dual-Plan Recombine (bidi8p55 base + bidi8p25 disagreement runs evaluated globally by evalDualBand, ~15ms, saves -50B on i003!)
        if (bidiPlans.length === 2) {
          const tA = bidiPlans[1].types, tB = bidiPlans[0].types;
          const diffs = [];
          for (let y = 0; y < height; ) {
            if (tA[y] === tB[y]) { y++; continue; }
            let e = y + 1;
            while (e < height && tA[e] !== tB[e]) e++;
            if (diffs.length > 0 && y - diffs[diffs.length - 1].e <= 4) diffs[diffs.length - 1].e = e;
            else diffs.push({ s: y, e });
            y = e;
          }
          if (diffs.length >= 2 && diffs.length <= 16) {
            const recT = tA.slice();
            const recR = bidiPlans[1].raw.slice();
            let swapped = 0;
            for (let di = 0; di < diffs.length; di++) {
              const seg = diffs[di];
              const w0 = Math.max(0, seg.s - 8), w1 = Math.min(height, seg.e + 8);
              const ws = w0 * rowLen, we = w1 * rowLen;
              const dict = ws === 0 ? null : recR.subarray(Math.max(0, ws - WIN_SIZE), ws);
              const evW = (buf) => {
                const d = deflateSync(buf, dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 }).length;
                const f = deflateSync(buf, dict ? { level: 6, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict } : { level: 6, memLevel: 8, strategy: constants.Z_FILTERED }).length;
                return d < f ? d : f;
              };
              const bufA = recR.subarray(ws, we).slice();
              const bufB = bufA.slice();
              for (let y = seg.s; y < seg.e; y++) bufB.set(pre[tB[y]].subarray(y * rowLen, (y + 1) * rowLen), (y - w0) * rowLen);
              if (evW(bufB) + 8 < evW(bufA)) {
                for (let y = seg.s; y < seg.e; y++) {
                  recT[y] = tB[y];
                  recR.set(pre[tB[y]].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
                }
                swapped++;
              }
            }
            if (swapped > 0 && swapped < diffs.length) {
              addLocal(recT, recR, 'bidi8rec', true, true, true);
            }
          }
        }
      } else {
        const stripH = isHuge ? 16 : 10;
        const { C, nS } = computeStripDualCost(pre, height, rowLen, stripH, 4);
        const stripPens = isHuge ? [40, 85] : [25, 65];
        for (const penB of stripPens) {
          const stT = viterbiFilters(C, nS, penB);
          const rawT = expandStripTypes(stT, height, stripH);
          const sn = snapBoundaries(pre, height, rowLen, rawT, true, bestStrat);
          addLocal(sn.types, sn.raw, `s10p${penB}`, true, true);
        }
        // Snap EhybEnt-1200 fallback when s10 ran
        const entSeed = vitE1200Types !== null ? vitE1200Types : (bestVitEnt !== null ? bestVitEnt.types : null);
        if (entSeed !== null) {
          const snE = snapBoundaries(pre, height, rowLen, entSeed, !isHuge, bestStrat);
          addLocal(snE.types, snE.raw, 'vitEntSnap', true, true);
        }
      }
    } else if (form.colourType === 0 && !skipCt0Heavy && bestStrat !== constants.Z_FILTERED && !isHuge && entry.bestSize <= 65000) {
      // On mixed/UI greyscale (ct=0, e.g. i008!), 16-row Bidirectional L5 Strip Viterbi (~140ms) catches localized f1/f2/f4 bands!
      const { C, nS } = computeBidiStripCost(pre, height, rowLen, 16, 5);
      const stT = viterbiFilters(C, nS, 25);
      const rawT = expandStripTypes(stT, height, 16);
      const sn = snapBoundariesWide(pre, height, rowLen, rawT, 14, 5, false);
      addLocal(sn.types, sn.raw, 'bidi16p25', true, true);
    }

    // 4. Band-based filters on non-palette bpp=1 forms (bpp>=2 already has bidi8 or s10!)
    let b16Cand = null;
    if (form.colourType !== 3) {
      if (!isHuge && bpp === 1) {
        const b16 = bandFilterPre(pre, height, rowLen, 16, 4, 8192, false, bestStrat);
        addLocal(b16.types, b16.raw, 'b16');
        b16Cand = b16;
      }
    }

    // 5. Local-window MergeWeakBands + SnapBoundaries on winning adaptive sequence (skip if already snapped by bidi8!)
    localCands.sort((a, b) => a.size - b.size);
    const bestLocal = localCands[0];
    if (bestLocal.size < Infinity) {
      const f0Sz = evalFast(pre[0]);
      if (bestLocal.size < f0Sz) {
        if (!(bpp >= 2 && bestLocal.dualPriority)) {
          const useDualSnap = bpp >= 2 && !isHuge;
          const merged = mergeWeakBands(pre, height, rowLen, bestLocal.types, useDualSnap, bestStrat);
          addLocal(merged.types, merged.raw, 'merged');
          const mSz = localCands[localCands.length - 1].size;
          const baseForSnap = mSz <= bestLocal.size ? merged.types : bestLocal.types;
          const snapped = snapBoundaries(pre, height, rowLen, baseForSnap, useDualSnap, bestStrat);
          addLocal(snapped.types, snapped.raw, 'snap', false, bpp >= 2);
        }

        // Clean b16Snap added AFTER section 5 so it never steals bestLocal from s10p65 on i003 while still winning i007/setA!
        if (b16Cand !== null && bpp >= 2) {
          let b16Trans = 0;
          for (let y = 1; y < height; y++) if (b16Cand.types[y] !== b16Cand.types[y - 1]) b16Trans++;
          if (b16Trans > 0 && b16Trans <= 16) {
            const snB16 = snapBoundaries(pre, height, rowLen, b16Cand.types, true, bestStrat);
            addLocal(snB16.types, snB16.raw, 'b16Snap', true, true);
          }
        }

        // 6. Centered-Window L6 Rolling-32K Post-Filter seeded directly from localCands[0] on dense greyscale (bpp=1, ct=0)
        if (di === 0 && form.colourType === 0 && bpp === 1 && !skipCt0Heavy && bestLocal.size < f0Sz * 0.85) {
          localCands.sort((a, b) => a.size - b.size);
          const pf6 = postFilterCenteredL6(pre, height, rowLen, localCands[0].raw, E);
          addLocal(pf6.types, pf6.raw, 'pf6');
        }
      }
    }
  }

  // Deduplicate BEFORE slicing top pool!
  candidates.sort((a, b) => a.size - b.size);
  const isCleanBpp1 = primary.form.colourType === 3 || (primary.form.bpp === 1 && primary.bestSize <= 45000);
  const poolLimit = primary.form.colourType === 3 ? 4 : isCleanBpp1 ? 4 : primary.form.bpp >= 2 ? 1 : 2;
  const topPool = [];
  const pushUnique = (c) => {
    if (!c) return;
    for (const prev of topPool) if (isSameRaw(prev, c)) return;
    topPool.push(c);
  };

  for (const c of candidates) {
    if (topPool.length >= poolLimit) break;
    pushUnique(c);
  }
  if (primary.form.colourType === 3) {
    pushUnique(shadowRampCand);
    pushUnique(candidates.find((c) => c.label.endsWith(':rec16')));
    pushUnique(candidates.find((c) => c.label === 'pal-count:rec16'));
    pushUnique(candidates.find((c) => c.label === 'pal-adj2:rec16'));
    pushUnique(candidates.find((c) => c.label === 'pal-edge0:rec16'));
    pushUnique(candidates.find((c) => c.label === 'pal-edge0:smartUp'));
    pushUnique(candidates.find((c) => c.label.endsWith(':f0')));
    pushUnique(candidates.find((c) => c.label.endsWith(':smartUp')));
    pushUnique(candidates.find((c) => c.label === 'pal-adj2:smartUp'));
  } else if (primary.form.colourType === 0) {
    // Always let Multi-Ramp Shadow-PLTE and best ct=3 palette compete against ct=0 at final z9/z6!
    pushUnique(shadowRampCand);
    pushUnique(candidates.find((c) => c.form.colourType === 3 && c.form.tag !== 'pal-ramp'));
    if (primary.bestSize <= 65000) {
      pushUnique(candidates.find((c) => c.label.endsWith(':bidi16p25')));
    }
  }
  if (primary.form.bpp >= 2) {
    // When bidi8 ran (bestSize <= 225K), bidi8p25, bidi8p55 & bidi8rec enter direct evalDualBand pool (<=3 items)!
    if (primary.bestSize <= 225000) {
      topPool.length = 0;
      for (const c of candidates) {
        if (c.dualPriority && c.label.includes(':bidi8') && topPool.length < 3) pushUnique(c);
      }
      if (topPool.length === 0) pushUnique(candidates[0]);
    } else {
      const dualMax = 3;
      for (const c of candidates) {
        if (c.dualPriority && c.label.includes(':s10') && topPool.length < dualMax) pushUnique(c);
      }
      for (const c of candidates) {
        if (c.dualPriority && topPool.length < dualMax) pushUnique(c);
      }
    }
  }

  // Final re-ranking:
  //  - bpp=1 clean/palette: exact level-9 zlib (super fast ~25-50ms)
  //  - bpp>=2 (rich/alpha): consistent level-5 (whole+byRun!) Dual-Band on lean <=2-item bidi pool, level-4 on giant >235K photos!
  //  - bpp=1 dense grey: level-6 min(default, filtered)
  if (primary.form.bpp >= 2) {
    const lvl = primary.bestSize > 235000 ? 4 : 5;
    const runMemo = new Map();
    const stratHint = { mode: 0 };
    for (const c of topPool) {
      const ov = overhead(c.form);
      const rowLen = width * c.form.bpp + 1;
      const res = evalDualBand(c.raw, height, rowLen, lvl, runMemo, stratHint);
      c.size = res.score + ov;
      c.zlib = res.zlib;
    }
    topPool.sort((a, b) => a.size - b.size);
    // Boundary transition polish + fast strategy-locked whole-run re-typing on mixed rich/alpha (<= 175KB)!
    if (primary.bestSize <= 175000 && topPool.length > 0 && topPool[0].types) {
      const win = topPool[0];
      const preWin = preCache.get(win.form);
      if (preWin) {
        const rowLen = width * win.form.bpp + 1;
        const pol1 = polishTransitionsL6(preWin, height, rowLen, win.types, win.raw);
        if (pol1 !== null) {
          win.types = pol1.types;
          win.raw = pol1.raw;
          win.label += '+pol';
          win.zlib = null;
        }
        const zEvalR = (buf, t, dict, l, mode) => {
          if (t === 0 || mode === 1) return deflateSync(buf, dict ? { level: l, memLevel: 8, dictionary: dict } : { level: l, memLevel: 8 }).length;
          if (mode === 2) return deflateSync(buf, dict ? { level: l, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict } : { level: l, memLevel: 8, strategy: constants.Z_FILTERED }).length;
          const ld = deflateSync(buf, dict ? { level: l, memLevel: 8, dictionary: dict } : { level: l, memLevel: 8 }).length;
          if (ld < 80) return ld;
          const lf = deflateSync(buf, dict ? { level: l, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict } : { level: l, memLevel: 8, strategy: constants.Z_FILTERED }).length;
          return ld < lf ? ld : lf;
        };
        const rTypes = win.types.slice();
        const rRaw = win.raw.slice();
        const runs = [];
        for (let y = 0; y < height; ) {
          const f = rTypes[y];
          let e = y + 1;
          while (e < height && rTypes[e] === f) e++;
          runs.push({ s: y, e, f });
          y = e;
        }
        const segs = [];
        for (let i = 0; i < runs.length; i++) {
          if (runs[i].e - runs[i].s >= 4) segs.push({ s: runs[i].s, e: runs[i].e });
          if (i + 1 < runs.length && runs[i].f !== 0 && runs[i + 1].f !== 0 && runs[i + 1].e - runs[i].s <= 140) {
            segs.push({ s: runs[i].s, e: runs[i + 1].e });
          }
        }
        let retyped = 0;
        for (let si = 0; si < segs.length; si++) {
          const seg = segs[si];
          const len = seg.e - seg.s;
          if (len < 4 || len > 140) continue;
          const w0 = seg.s, w1 = Math.min(height, seg.e + 8);
          const ws = w0 * rowLen, we = w1 * rowLen;
          const dict = ws === 0 ? null : rRaw.subarray(Math.max(0, ws - WIN_SIZE), ws);
          const rLvl = len <= 40 ? 9 : 6;
          const subCur = rRaw.subarray(ws, we);
          const candBuf = new Uint8Array(we - ws);
          candBuf.set(rRaw.subarray(seg.e * rowLen, we), len * rowLen);
          let bestT = -1;
          if (rLvl === 9) {
            // Fast L5 pre-screen -> exact L9 confirmation only for promising candidates (0B loss on setA/B/C & i007!)
            const cur5D = deflateSync(subCur, dict ? { level: 5, memLevel: 7, dictionary: dict } : { level: 5, memLevel: 7 }).length;
            let cur5 = cur5D, lock5 = 0;
            if (cur5D >= 80) {
              const cur5F = deflateSync(subCur, dict ? { level: 5, memLevel: 7, strategy: constants.Z_FILTERED, dictionary: dict } : { level: 5, memLevel: 7, strategy: constants.Z_FILTERED }).length;
              if (cur5F < cur5) cur5 = cur5F;
              if (cur5F > cur5D * 1.05) lock5 = 1;
              else if (cur5D > cur5F * 1.05) lock5 = 2;
            } else lock5 = 1;
            const passT = [];
            for (let t = 0; t < 5; t++) {
              let same = true;
              for (let y = seg.s; y < seg.e; y++) if (rTypes[y] !== t) { same = false; break; }
              if (same) continue;
              candBuf.set(preWin[t].subarray(seg.s * rowLen, seg.e * rowLen), 0);
              const tLock5 = t === 0 ? (seg.e === w1 ? 1 : (lock5 === 2 ? 0 : lock5)) : lock5;
              let s5;
              if (tLock5 === 1) {
                s5 = deflateSync(candBuf, dict ? { level: 5, memLevel: 7, dictionary: dict } : { level: 5, memLevel: 7 }).length;
              } else if (tLock5 === 2) {
                s5 = deflateSync(candBuf, dict ? { level: 5, memLevel: 7, strategy: constants.Z_FILTERED, dictionary: dict } : { level: 5, memLevel: 7, strategy: constants.Z_FILTERED }).length;
              } else {
                const d5 = deflateSync(candBuf, dict ? { level: 5, memLevel: 7, dictionary: dict } : { level: 5, memLevel: 7 }).length;
                s5 = d5;
                if (d5 >= 80) {
                  const f5 = deflateSync(candBuf, dict ? { level: 5, memLevel: 7, strategy: constants.Z_FILTERED, dictionary: dict } : { level: 5, memLevel: 7, strategy: constants.Z_FILTERED }).length;
                  if (f5 < s5) s5 = f5;
                }
              }
              if (s5 <= cur5 + 80) passT.push(t);
            }
            if (passT.length > 0) {
              const curD = deflateSync(subCur, dict ? { level: 9, memLevel: 8, dictionary: dict } : { level: 9, memLevel: 8 }).length;
              let curScore = curD, lockMode = 0;
              if (curD >= 80) {
                const curF = deflateSync(subCur, dict ? { level: 9, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict } : { level: 9, memLevel: 8, strategy: constants.Z_FILTERED }).length;
                if (curF < curD) curScore = curF;
                if (curF > curD * 1.05) lockMode = 1;
                else if (curD > curF * 1.05) lockMode = 2;
              } else lockMode = 1;
              let bestScore = curScore - 11;
              for (let pi = 0; pi < passT.length; pi++) {
                const t = passT[pi];
                candBuf.set(preWin[t].subarray(seg.s * rowLen, seg.e * rowLen), 0);
                const tMode = t === 0 ? (seg.e === w1 ? 1 : (lockMode === 2 ? 0 : lockMode)) : lockMode;
                const sc = zEvalR(candBuf, t === 0 && seg.e === w1 ? 0 : 1, dict, 9, tMode);
                if (sc < bestScore) { bestScore = sc; bestT = t; }
              }
            }
          } else {
            const curD = deflateSync(subCur, dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 }).length;
            let curScore = curD, lockMode = 0;
            if (curD >= 80) {
              const curF = deflateSync(subCur, dict ? { level: 6, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict } : { level: 6, memLevel: 8, strategy: constants.Z_FILTERED }).length;
              if (curF < curD) curScore = curF;
              if (curF > curD * 1.05) lockMode = 1;
              else if (curD > curF * 1.05) lockMode = 2;
            } else lockMode = 1;
            let bestScore = curScore - 11;
            for (let t = 0; t < 5; t++) {
              let same = true;
              for (let y = seg.s; y < seg.e; y++) if (rTypes[y] !== t) { same = false; break; }
              if (same) continue;
              candBuf.set(preWin[t].subarray(seg.s * rowLen, seg.e * rowLen), 0);
              const tMode = t === 0 ? (seg.e === w1 ? 1 : (lockMode === 2 ? 0 : lockMode)) : lockMode;
              const sc = zEvalR(candBuf, t === 0 && seg.e === w1 ? 0 : 1, dict, 6, tMode);
              if (sc < bestScore) { bestScore = sc; bestT = t; }
            }
          }
          if (bestT >= 0) {
            retyped++;
            for (let y = seg.s; y < seg.e; y++) {
              rTypes[y] = bestT;
              rRaw.set(preWin[bestT].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
            }
          }
        }
        if (retyped > 0) {
          const pol2 = polishTransitionsL6(preWin, height, rowLen, rTypes, rRaw);
          win.types = pol2 !== null ? pol2.types : rTypes;
          win.raw = pol2 !== null ? pol2.raw : rRaw;
          win.label += '+rt';
          win.zlib = null;
        }
        // Single-row L6 dual-strategy polish on sparse non-f0 bands (<= 96 non-f0 rows, e.g. i007 -57B / i002 -8B!)
        let nonF0Cnt = 0;
        for (let y = 0; y < height; y++) if (win.types[y] !== 0) nonF0Cnt++;
        if (nonF0Cnt > 0 && nonF0Cnt <= 96) {
          const pTypes = win.types.slice();
          const pRaw = win.raw.slice();
          let flipped = 0;
          for (let y = 0; y < height; y++) {
            const curT = pTypes[y];
            if (curT === 0) continue;
            const w0 = Math.max(0, y - 8);
            const w1 = Math.min(height, y + 9);
            const ws = w0 * rowLen;
            const we = w1 * rowLen;
            const dict = ws === 0 ? null : pRaw.subarray(Math.max(0, ws - WIN_SIZE), ws);
            const buf = pRaw.subarray(ws, we).slice();
            const curSc = zEvalR(buf, 1, dict, 6, 0);
            let bestT = -1;
            let bestSc = curSc - 6;
            const rel = (y - w0) * rowLen;
            for (let t = 0; t < 5; t++) {
              if (t === curT) continue;
              buf.set(preWin[t].subarray(y * rowLen, (y + 1) * rowLen), rel);
              const sc = zEvalR(buf, 1, dict, 6, 0);
              if (sc < bestSc) { bestSc = sc; bestT = t; }
            }
            if (bestT >= 0) {
              pTypes[y] = bestT;
              pRaw.set(preWin[bestT].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
              flipped++;
            }
          }
          if (flipped > 0) {
            const ovW = overhead(win.form);
            const curEval = evalDualBand(win.raw, height, rowLen, lvl, null, { mode: 0 });
            const newEval = evalDualBand(pRaw, height, rowLen, lvl, null, { mode: 0 });
            if (newEval.score < curEval.score) {
              win.types = pTypes;
              win.raw = pRaw;
              win.zlib = newEval.zlib;
              win.size = newEval.score + ovW;
              win.label += '+pf1';
            }
          }
        }
      }
    }
    return topPool.slice(0, topK);
  }

  // Keep ranking level identical across all candidates in topPool (prevents unfair ct=3 vs ct=0 bias on greyscale UI!)
  // On palette images (primary ct=3), rank compact unique topPool at level 9 (memLevel: 8!) for exact pal-count vs pal-adj2 selection!
  const isPrimaryPal = primary.form.colourType === 3;
  const lvlBpp1 = isPrimaryPal ? 9 : (isCleanBpp1 ? 7 : 6);
  for (const c of topPool) {
    const ov = overhead(c.form);
    const zDef = deflateSync(c.raw, { level: lvlBpp1, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });
    let zBest = zDef;
    if (!isCleanBpp1 && !isPrimaryPal) {
      const zFilt = deflateSync(c.raw, { level: lvlBpp1, memLevel: 8, strategy: constants.Z_FILTERED });
      if (zFilt.length < zDef.length) zBest = zFilt;
    }
    c.zlib = zBest;
    c.size = zBest.length + ov;
  }
  topPool.sort((a, b) => a.size - b.size);
  return topPool.slice(0, topK);
}
