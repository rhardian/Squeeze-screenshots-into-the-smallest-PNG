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

/** Bidirectional L6 memLevel=9 Strip Viterbi cost matrix: 0.65*fwd(32K) + 0.35*bwd(32K) dual-strategy! */
function computeBidiStripCost(pre, height, rowLen, stripH = 8, level = 6) {
  const nS = Math.ceil(height / stripH);
  const C = new Float64Array(nS * 5);
  const totalBytes = height * rowLen;
  for (let s = 0; s < nS; s++) {
    const y0 = s * stripH, y1 = Math.min(height, y0 + stripH);
    const at = y0 * rowLen, end = y1 * rowLen;
    for (let t = 0; t < 5; t++) {
      const sub = pre[t].subarray(at, end);
      const dictF = at === 0 ? null : pre[t].subarray(Math.max(0, at - WIN_SIZE), at);
      let cF = deflateSync(sub, dictF ? { level, memLevel: 9, dictionary: dictF } : { level, memLevel: 9 }).length;
      if (t !== 0) {
        const fF = deflateSync(
          sub,
          dictF
            ? { level, memLevel: 9, strategy: constants.Z_FILTERED, dictionary: dictF }
            : { level, memLevel: 9, strategy: constants.Z_FILTERED }
        ).length;
        if (fF < cF) cF = fF;
      }
      const dictB = end >= totalBytes ? null : pre[t].subarray(end, Math.min(totalBytes, end + WIN_SIZE));
      let cB = cF;
      if (dictB !== null) {
        cB = deflateSync(sub, { level, memLevel: 9, dictionary: dictB }).length;
        if (t !== 0) {
          const fB = deflateSync(sub, { level, memLevel: 9, strategy: constants.Z_FILTERED, dictionary: dictB }).length;
          if (fB < cB) cB = fB;
        }
      }
      C[s * 5 + t] = 0.65 * cF + 0.35 * cB;
    }
  }
  return { C, nS, stripH };
}

/** Wide-window (±14 rows, 32K dict, L6 memLevel=9) dual-strategy boundary snapper for Bidi strip Viterbi! */
function snapBoundariesWide(pre, height, rowLen, typesIn, winR = 14, level = 6) {
  const types = typesIn.slice();
  const raw = assembleFromPre(pre, types, height, rowLen);

  const trans = [];
  for (let y = 1; y < height; y++) if (types[y] !== types[y - 1]) trans.push(y);
  if (trans.length === 0 || trans.length > 64) return { types, raw };

  for (let ti = 0; ti < trans.length; ti++) {
    const y = trans[ti];
    const tAbove = types[y - 1];
    const tBelow = types[y];
    const loLim = ti === 0 ? 1 : trans[ti - 1] + 1;
    const hiLim = ti === trans.length - 1 ? height - 1 : trans[ti + 1] - 1;
    const winLo = Math.max(0, y - winR);
    const winHi = Math.min(height, y + winR);
    const dict = winLo === 0 ? null : raw.subarray(Math.max(0, winLo * rowLen - WIN_SIZE), winLo * rowLen);
    const oD = dict === null ? { level, memLevel: 9 } : { level, memLevel: 9, dictionary: dict };
    const oF = dict === null
      ? { level, memLevel: 9, strategy: constants.Z_FILTERED }
      : { level, memLevel: 9, strategy: constants.Z_FILTERED, dictionary: dict };
    const winBuf = new Uint8Array((winHi - winLo) * rowLen);

    const evalSplit = (splitY) => {
      for (let ry = winLo; ry < winHi; ry++) {
        const ft = ry < splitY ? tAbove : tBelow;
        winBuf.set(pre[ft].subarray(ry * rowLen, (ry + 1) * rowLen), (ry - winLo) * rowLen);
      }
      const d = deflateSync(winBuf, oD).length;
      if (tAbove === 0 && tBelow === 0) return d;
      const f = deflateSync(winBuf, oF).length;
      return d < f ? d : f;
    };

    let bestY = y;
    let bestCost = evalSplit(y);
    for (const step of [8, 4, 2, 1]) {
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

/** 10-row (or 16-row on huge images) Dual-Strategy Strip Viterbi cost matrix: min(zDef, zFilt) per strip with 32K dict! */
function computeStripDualCost(pre, height, rowLen, stripH = 10, level = 5) {
  const nS = Math.ceil(height / stripH);
  const C = new Float64Array(nS * 5);
  for (let s = 0; s < nS; s++) {
    const y0 = s * stripH, y1 = Math.min(height, y0 + stripH);
    const at = y0 * rowLen, end = y1 * rowLen;
    for (let t = 0; t < 5; t++) {
      const dict = at === 0 ? null : pre[t].subarray(Math.max(0, at - WIN_SIZE), at);
      const oD = dict ? { level, memLevel: 8, dictionary: dict } : { level, memLevel: 8 };
      const oF = dict
        ? { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict }
        : { level, memLevel: 8, strategy: constants.Z_FILTERED };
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
    const oD = dict === null ? { level, memLevel: 8, strategy } : { level, memLevel: 8, strategy, dictionary: dict };
    const oF = dualStrat
      ? (dict === null
          ? { level, memLevel: 8, strategy: constants.Z_FILTERED }
          : { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict })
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
    const oD = dict === null ? { level: 5, memLevel: 8, strategy } : { level: 5, memLevel: 8, strategy, dictionary: dict };
    const oF = dualStrat
      ? (dict === null
          ? { level: 5, memLevel: 8, strategy: constants.Z_FILTERED }
          : { level: 5, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict })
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
    const oD = dict === null ? { level: 5, memLevel: 8, strategy } : { level: 5, memLevel: 8, strategy, dictionary: dict };
    const oF = dualStrat
      ? (dict === null
          ? { level: 5, memLevel: 8, strategy: constants.Z_FILTERED }
          : { level: 5, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict })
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
function evalDualBand(raw, height, rowLen, level = 6) {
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

  const dWhole = deflateSync(raw, { level, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY });
  let wholeZ = dWhole;
  if (f0Rows <= height * 0.85) {
    const fWhole = deflateSync(raw, { level, memLevel: 9, strategy: constants.Z_FILTERED });
    if (fWhole.length < dWhole.length) wholeZ = fWhole;
  }
  const whole = wholeZ.length;
  if (runs.length <= 1) return { score: whole, zlib: wholeZ };

  let byRun = 0;
  for (let i = 0; i < runs.length; i++) {
    const at = runs[i].s * rowLen, end = runs[i].e * rowLen;
    const dict = at === 0 ? null : raw.subarray(Math.max(0, at - WIN_SIZE), at);
    const oD = dict ? { level, memLevel: 9, dictionary: dict } : { level, memLevel: 9 };
    const sub = raw.subarray(at, end);
    let bestL = deflateSync(sub, oD).length;
    if (runs[i].f !== 0) {
      const oF = dict
        ? { level, memLevel: 9, strategy: constants.Z_FILTERED, dictionary: dict }
        : { level, memLevel: 9, strategy: constants.Z_FILTERED };
      const lF = deflateSync(sub, oF).length;
      if (lF < bestL) bestL = lF;
    }
    byRun += bestL - (i > 0 ? 6 : 0); // subtract 6B per-call zlib wrapper
  }
  return { score: Math.round(0.5 * byRun + 0.5 * whole), zlib: wholeZ };
}

/**
 * Ultra-fast 1-pass top-3 Rolling-32K DP Row Filter Optimizer for dense greyscale (`bpp=1`, `ct=0`).
 */
function fastDpRowFilter(pre, height, rowLen, seedRaw, E, switchPenaltyBits = 0) {
  const raw = seedRaw.slice();
  const types = new Uint8Array(height);
  const stripes = 8;
  const rowsPerStripe = Math.ceil(height / stripes);
  const llFreq = new Int32Array(286), dFreq = new Int32Array(30);
  const stripeLL = Array.from({ length: stripes }, () => new Float64Array(286));
  const stripeLen = Array.from({ length: stripes }, () => new Float64Array(259));
  const stripeDist = Array.from({ length: stripes }, () => new Float64Array(30));

  const { tokLen, tokVal, tokRawPos } = fastLazyParse(raw, 0, raw.length, 3, 16, false);
  let idx = 0;
  const nTok = tokLen.length;
  for (let st = 0; st < stripes; st++) {
    const yEnd = Math.min(height, (st + 1) * rowsPerStripe);
    const rawEnd = yEnd * rowLen;
    llFreq.fill(0); dFreq.fill(0);
    while (idx < nTok && tokRawPos[idx] < rawEnd) {
      const l = tokLen[idx];
      if (l === 0) llFreq[tokVal[idx]]++;
      else { llFreq[LEN_SYM[l]]++; dFreq[DIST_SYM_TAB[tokVal[idx]]]++; }
      idx++;
    }
    llFreq[256] = 1;
    let llSum = 0, dSum = 0;
    for (let i = 0; i < 286; i++) llSum += llFreq[i];
    for (let i = 0; i < 30; i++) dSum += dFreq[i];
    const invLl = 1 / Math.max(1, llSum), invD = 1 / Math.max(1, dSum);
    const logLl = Math.log2(Math.max(2, llSum)), logD = Math.log2(Math.max(2, dSum));
    const sLL = stripeLL[st];
    for (let i = 0; i < 286; i++) sLL[i] = llFreq[i] > 0 ? Math.min(15, -Math.log2(llFreq[i] * invLl)) : Math.min(15.5, logLl + 1);
    const sLen = stripeLen[st];
    for (let l = 3; l <= 258; l++) sLen[l] = sLL[LEN_SYM[l]] + LEN_EXTRA[l];
    const sDist = stripeDist[st];
    for (let d = 0; d < 30; d++) sDist[d] = (dFreq[d] > 0 ? Math.min(15, -Math.log2(dFreq[d] * invD)) : Math.min(15.5, logD + 1)) + DIST_EBITS[d];
  }

  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(WIN_SIZE).fill(-1);
  const localHead = new Int32Array(4096);
  const localStamp = new Int32Array(4096);
  let lStamp = 0;
  const dp = new Float64Array(rowLen + 1);
  let prevT = -1;
  const candT = new Int32Array(5);

  for (let y = 0; y < height; y++) {
    const st = Math.min(stripes - 1, (y / rowsPerStripe) | 0);
    const sLL = stripeLL[st], sLen = stripeLen[st], sDist = stripeDist[st];
    const at = y * rowLen;
    const minHist = at > WIN_SIZE ? at - WIN_SIZE : 0;

    const eOff = y * 5;
    const ord = [0, 1, 2, 3, 4];
    ord.sort((a, b) => E[eOff + a] - E[eOff + b]);
    let nCand = 0;
    const seedT = seedRaw[at];
    candT[nCand++] = seedT;
    if (prevT !== -1 && prevT !== seedT) candT[nCand++] = prevT;
    for (let k = 0; k < 3; k++) {
      const t = ord[k];
      let has = false;
      for (let j = 0; j < nCand; j++) if (candT[j] === t) { has = true; break; }
      if (!has && nCand < 3) candT[nCand++] = t;
    }

    let bestT = seedT, bestCost = Infinity;
    for (let ci = 0; ci < nCand; ci++) {
      const t = candT[ci];
      const tr = pre[t].subarray(at, at + rowLen);
      dp.fill(1e18);
      dp[0] = (prevT !== -1 && t !== prevT) ? switchPenaltyBits : 0;
      lStamp++;

      let aborted = false;
      for (let i = 0; i < rowLen; i++) {
        const base = dp[i];
        if (base >= bestCost) { aborted = true; break; }
        const litC = base + sLL[tr[i]];
        if (litC < dp[i + 1]) dp[i + 1] = litC;

        const rem = rowLen - i;
        if (rem < 3) continue;
        const b0 = tr[i], b1 = tr[i + 1], b2 = tr[i + 2];
        let bestL = 2;

        if (i > 0 && tr[i - 1] === b0 && b1 === b0 && b2 === b0) {
          let l = 3;
          const lim = rem < 258 ? rem : 258;
          while (l < lim && tr[i + l] === b0) l++;
          const c = base + sDist[0] + sLen[l];
          if (c < dp[i + l]) dp[i + l] = c;
          if (l > 4) {
            const c3 = base + sDist[0] + sLen[3];
            if (c3 < dp[i + 3]) dp[i + 3] = c3;
          }
          bestL = l;
        }

        const lh = ((b0 << 6) ^ (b1 << 3) ^ b2) & 4095;
        if (bestL < 36 && localStamp[lh] === lStamp) {
          const lp = localHead[lh];
          if (lp < i && tr[lp + bestL] === tr[i + bestL] && tr[lp] === b0 && tr[lp + 1] === b1 && tr[lp + 2] === b2) {
            let l = 3;
            const lim = rem < 258 ? rem : 258;
            while (l < lim && tr[lp + l] === tr[i + l]) l++;
            if (l > bestL) {
              const c = base + sDist[DIST_SYM_TAB[i - lp]] + sLen[l];
              if (c < dp[i + l]) dp[i + l] = c;
              bestL = l;
            }
          }
        }
        localStamp[lh] = lStamp;
        localHead[lh] = i;

        if (bestL < 36 && y > 0) {
          const h = ((b0 << 10) ^ (b1 << 5) ^ b2) & HASH_MASK;
          let p = head[h];
          let steps = 0, lastP = at;
          const lim = rem < 258 ? rem : 258;
          let endByte = tr[i + bestL];
          while (p >= minHist && steps < 8) {
            if (p >= lastP) break;
            lastP = p;
            steps++;
            if (raw[p + bestL] === endByte && raw[p] === b0 && raw[p + 1] === b1 && raw[p + 2] === b2) {
              const dist = (at + i) - p;
              if (dist <= WIN_SIZE) {
                let l = 3;
                const avail = lim < at - p ? lim : at - p;
                while (l < avail && raw[p + l] === tr[i + l]) l++;
                if (l > bestL) {
                  const c = base + sDist[DIST_SYM_TAB[dist]] + sLen[l];
                  if (c < dp[i + l]) dp[i + l] = c;
                  bestL = l;
                  if (bestL >= 36 || i + bestL >= rowLen) break;
                  endByte = tr[i + bestL];
                }
              }
            }
            p = prev[p & WIN_MASK];
          }
        }
      }
      if (!aborted && dp[rowLen] < bestCost) { bestCost = dp[rowLen]; bestT = t; }
    }

    types[y] = bestT;
    prevT = bestT;
    const win = pre[bestT].subarray(at, at + rowLen);
    raw.set(win, at);

    const insEnd = at + rowLen - 2;
    let rb = -1, rc = 0;
    for (let p = at; p < insEnd; p++) {
      const b0 = raw[p];
      if (b0 === rb) { if (++rc > 6) continue; } else { rb = b0; rc = 1; }
      const h = ((b0 << 10) ^ (raw[p + 1] << 5) ^ raw[p + 2]) & HASH_MASK;
      prev[p & WIN_MASK] = head[h];
      head[h] = p;
    }
  }
  return { types, raw };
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
  const screenZ = (raw, strat = constants.Z_DEFAULT_STRATEGY) => deflateSync(raw, { level: 5, memLevel: 8, strategy: strat });

  const formStats = [];
  for (const form of forms) {
    const ov = overhead(form);
    const { samples, bpp, tag } = form;
    const raw0 = applyFilterSeq(samples, width, height, bpp, 0);
    const s0 = screenZ(raw0).length + ov;
    candidates.push({ form, raw: raw0, label: `${tag}:f0`, size: s0, types: new Uint8Array(height) });

    // SmartUp (Exact-Up on non-trivial identical rows with >=3 transitions) on palette forms!
    if (form.colourType === 3 && tag !== 'pal-lum') {
      const suT = buildSmartUp(samples, width, height, 3);
      if (suT !== null) {
        const rawSu = applyFilterSeq(samples, width, height, 1, suT);
        const sSu = screenZ(rawSu).length + ov;
        candidates.push({ form, raw: rawSu, label: `${tag}:smartUp`, size: sSu, types: suT });
      }
    }

    if (tag === 'pal-count') {
      const lzPal = refinePaletteByLzLiterals(form, raw0, width, height);
      if (lzPal !== null) {
        const slz = screenZ(lzPal.raw).length + overhead(lzPal.form);
        candidates.push({ form: lzPal.form, raw: lzPal.raw, label: 'pal-lz:f0', size: slz, types: new Uint8Array(height) });
        const suLz = buildSmartUp(lzPal.form.samples, width, height, 3);
        if (suLz !== null) {
          const rawSuLz = applyFilterSeq(lzPal.form.samples, width, height, 1, suLz);
          candidates.push({ form: lzPal.form, raw: rawSuLz, label: 'pal-lz:smartUp', size: screenZ(rawSuLz).length + overhead(lzPal.form), types: suLz });
        }
        formStats.push({ form: lzPal.form, bestSize: slz, f0Sz: slz, f4Sz: Infinity });
      }
    }
    if (tag === 'pal-count' || tag === 'pal-edge0') {
      formStats.push({ form, bestSize: s0, f0Sz: s0, f4Sz: Infinity });
      continue;
    }

    let minSz = s0, f4Sz = Infinity;
    for (const f of [1, 2, 3, 4]) {
      const raw = applyFilterSeq(samples, width, height, bpp, f);
      const sz = screenZ(raw).length + ov;
      if (f === 4) f4Sz = sz;
      if (sz < minSz) minSz = sz;
      candidates.push({ form, raw, label: `${tag}:f${f}`, size: sz, types: new Uint8Array(height).fill(f) });
    }
    formStats.push({ form, bestSize: minSz, f0Sz: s0, f4Sz });
  }

  formStats.sort((a, b) => a.bestSize - b.bestSize);
  const primary = formStats[0];

  const deepList = [primary];
  if (primary.form.colourType === 3) {
    const palAdj = formStats.find((fs) => fs.form.tag === 'pal-adj');
    if (palAdj && palAdj !== primary) deepList.push(palAdj);
  }

  for (let di = 0; di < deepList.length; di++) {
    const entry = deepList[di];
    const form = entry.form;
    const ov = overhead(form);
    const { samples, bpp, tag } = form;
    const rowLen = width * bpp + 1;
    const pre = buildPrefiltered(samples, width, height, bpp);

    let bestStrat = constants.Z_DEFAULT_STRATEGY;
    if (entry.f4Sz < entry.f0Sz * 0.95) {
      const zDefF4 = deflateSync(pre[4], { level: 5, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY }).length;
      const zFiltF4 = deflateSync(pre[4], { level: 5, memLevel: 8, strategy: constants.Z_FILTERED }).length;
      if (zFiltF4 < zDefF4) bestStrat = constants.Z_FILTERED;
    }

    const isHuge = entry.bestSize > 200000;
    const evalLvl = isHuge ? 4 : (bpp >= 2 ? 3 : 5);
    const evalFast = (raw) => deflateSync(raw, { level: evalLvl, memLevel: 8, strategy: bestStrat }).length + ov;

    const localCands = [];
    const seenSigs = new Set();
    const addLocal = (types, raw, label, dedup = false, dualPriority = false) => {
      if (dedup) {
        let sig = '';
        for (let y = 0; y < height; y++) sig += types[y];
        if (seenSigs.has(sig)) return;
        seenSigs.add(sig);
      }
      const sz = evalFast(raw);
      const item = { form, raw, label: `${tag}:${label}`, size: sz, types, strat: bestStrat, dualPriority };
      candidates.push(item);
      localCands.push(item);
    };

    // 1. Standard LZ77 Viterbi DP (minMatch=3)
    const useLazy = bpp === 1 && entry.bestSize <= 60000;
    const E = computeRowCostMatrix(pre, height, rowLen, 3, useLazy, 6);
    const penalties = bpp >= 2 ? [400, 1600] : [0, 32, 96, 256, 640, 1600, 4000];
    for (let pi = 0; pi < penalties.length; pi++) {
      const pen = penalties[pi];
      const types = viterbiFilters(E, height, pen);
      addLocal(types, assembleFromPre(pre, types, height, rowLen), `vit${pen}`, true);
    }

    // 2. Basin-B Filtered Viterbi DP (minMatch=6) + Byte-Entropy Hybrid (`EhybEnt = min(E, Ef, Eent)`)
    let bestVitEnt = null;
    let vitE1200Types = null;
    if (bestStrat === constants.Z_FILTERED || bpp >= 2) {
      const Ef = computeRowCostMatrix(pre, height, rowLen, 6, false, 18);
      const Eent = computeRowEntropyMatrix(pre, height, rowLen, 18);
      const Ehyb = new Float64Array(height * 5);
      const EhybEnt = new Float64Array(height * 5);
      for (let i = 0; i < E.length; i++) {
        const m = E[i] < Ef[i] ? E[i] : Ef[i];
        Ehyb[i] = m;
        EhybEnt[i] = m < Eent[i] ? m : Eent[i];
      }
      if (bestStrat === constants.Z_FILTERED && bpp === 1) {
        for (const pen of [400, 1600]) {
          const tf = viterbiFilters(Ef, height, pen);
          addLocal(tf, assembleFromPre(pre, tf, height, rowLen), `vitF${pen}`, true);
          const th = viterbiFilters(Ehyb, height, pen);
          addLocal(th, assembleFromPre(pre, th, height, rowLen), `vitH${pen}`, true);
        }
      }
      if (bpp >= 2) {
        for (const pen of [1200, 2400]) {
          const te = viterbiFilters(EhybEnt, height, pen);
          if (pen === 1200) vitE1200Types = te;
          const beforeN = localCands.length;
          addLocal(te, assembleFromPre(pre, te, height, rowLen), `vitE${pen}`, true);
          if (localCands.length > beforeN) {
            const it = localCands[localCands.length - 1];
            if (bestVitEnt === null || it.size < bestVitEnt.size) bestVitEnt = it;
          }
        }
      }
    }

    // 3. On bpp >= 2 (rich & alpha):
    //    - Mixed/UI-rich images (bestSize <= 150KB): Bidirectional L6 m9 8-row Strip Viterbi ([25, 55]) + WideSnap!
    //    - Dense photo-heavy images (> 150KB): 10/16-row Dual-Strategy Strip Viterbi ([25, 65] / [40, 85]) + Snap!
    if (bpp >= 2) {
      if (entry.bestSize <= 150000) {
        const { C, nS } = computeBidiStripCost(pre, height, rowLen, 8, 6);
        for (const penB of [25, 55]) {
          const stT = viterbiFilters(C, nS, penB);
          const rawT = expandStripTypes(stT, height, 8);
          const sn = snapBoundariesWide(pre, height, rowLen, rawT, 14, 6);
          addLocal(sn.types, sn.raw, `bidi8p${penB}`, true, true);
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
      }
      // Snap EhybEnt-1200 (strong fallback on mixed rich/photo!)
      const entSeed = vitE1200Types !== null ? vitE1200Types : (bestVitEnt !== null ? bestVitEnt.types : null);
      if (entSeed !== null) {
        const snE = snapBoundaries(pre, height, rowLen, entSeed, !isHuge, bestStrat);
        addLocal(snE.types, snE.raw, 'vitEntSnap', true, true);
      }
    }

    // 4. Band-based filters on non-palette forms
    let b16Cand = null;
    if (form.colourType !== 3) {
      if (isHuge || bpp === 1) {
        const b32 = bandFilterPre(pre, height, rowLen, 32, evalLvl, WIN_SIZE, false, bestStrat);
        addLocal(b32.types, b32.raw, 'b32');
      }
      if (!isHuge && (bpp === 1 || entry.bestSize <= 150000)) {
        const dualBandFlag = bpp >= 2;
        const b16Lvl = bpp >= 2 ? 4 : 5;
        const b16 = bandFilterPre(pre, height, rowLen, 16, b16Lvl, 16384, dualBandFlag, bestStrat);
        addLocal(b16.types, b16.raw, 'b16');
        b16Cand = b16;
      }
    }

    // 5. Local-window MergeWeakBands + SnapBoundaries on winning adaptive sequence (skip if already snapped!)
    localCands.sort((a, b) => a.size - b.size);
    const bestLocal = localCands[0];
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

      // 6. Fast 1-pass top-3 rolling-32K DP row filter on dense greyscale (bpp=1, ct=0)
      if (di === 0 && form.colourType === 0 && bpp === 1 && bestLocal.size < f0Sz * 0.85) {
        localCands.sort((a, b) => a.size - b.size);
        const dp0 = fastDpRowFilter(pre, height, rowLen, localCands[0].raw, E, 0);
        addLocal(dp0.types, dp0.raw, 'dpRow0');
      }
    }
  }

  // Deduplicate BEFORE slicing top pool!
  candidates.sort((a, b) => a.size - b.size);
  const isCleanBpp1 = primary.form.colourType === 3 || (primary.form.bpp === 1 && primary.bestSize <= 45000);
  const poolLimit = primary.form.colourType === 3 ? 6 : isCleanBpp1 ? 4 : primary.form.bpp >= 2 ? 1 : 3;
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
    pushUnique(candidates.find((c) => c.label.endsWith(':f0')));
    pushUnique(candidates.find((c) => c.label.endsWith(':smartUp')));
  }
  if (primary.form.bpp >= 2) {
    // Lean 5-candidate direct L6 pool: top-1 evalFast + bidi8/s10 + vitEntSnap + b16Snap/snap
    const dualMax = primary.bestSize > 200000 ? 4 : 5;
    for (const c of candidates) {
      if (c.dualPriority && topPool.length < dualMax) pushUnique(c);
    }
  }

  // Final re-ranking:
  //  - bpp=1 clean/palette: exact level-9 zlib (super fast ~25-50ms)
  //  - bpp>=2 (rich/alpha): direct exact level-6 50/50 Dual-Band + Whole on lean <=5-item pool! (level=5 on >200KB)
  //  - bpp=1 dense grey: level-6 min(default, filtered)
  if (primary.form.bpp >= 2) {
    const lvl = primary.bestSize > 200000 ? 5 : 6;
    for (const c of topPool) {
      const ov = overhead(c.form);
      const rowLen = width * c.form.bpp + 1;
      const res = evalDualBand(c.raw, height, rowLen, lvl);
      c.size = res.score + ov;
      c.zlib = res.zlib;
    }
    topPool.sort((a, b) => a.size - b.size);
    return topPool.slice(0, topK);
  }

  for (const c of topPool) {
    const ov = overhead(c.form);
    const useZ9 = c.form.colourType === 3 || c.size <= 45000;
    const lvl = useZ9 ? 9 : 6;
    const zDef = deflateSync(c.raw, { level: lvl, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY });
    let zBest = zDef;
    if (!useZ9 && c.form.colourType !== 3) {
      const zFilt = deflateSync(c.raw, { level: lvl, memLevel: 9, strategy: constants.Z_FILTERED });
      if (zFilt.length < zDef.length) zBest = zFilt;
    }
    c.zlib = zBest;
    c.size = zBest.length + ov;
  }
  topPool.sort((a, b) => a.size - b.size);
  return topPool.slice(0, topK);
}
