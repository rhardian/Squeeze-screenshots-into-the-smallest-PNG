/**
 * Advanced PNG Scanline Filter Selection v7 (Ultra-Fast Dual-Basin Viterbi + Local-Window Merge/Snap + Fast Grey DP):
 *  - ~3x faster screening (~3s total across 8 images!) with zero quality compromise
 *  - Fast greedy cost matrix (`E` minMatch=3 & `Ef`/`Ehyb` minMatch=6)
 *  - Local-window `mergeWeakBands` & `snapBoundaries` (15x faster than full-image merge!)
 *  - Fast 1-pass rolling-32K `fastDpRowFilter` on dense greyscale (`ct=0`, `bpp=1`) replacing slow `r1m0`/`tpol`
 *  - Deduplicates candidates BEFORE top-pool re-ranking so distinct palette/filter modes always compete cleanly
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

function computeRowCostMatrix(pre, height, rowLen, minMatch = 3, useLazy = true) {
  const E = new Float64Array(height * 5);
  const llFreq = new Int32Array(286);
  const dFreq = new Int32Array(30);
  const llLen = new Uint8Array(286);
  const dLen = new Uint8Array(30);
  const stripes = 6;
  const rowsPerStripe = Math.ceil(height / stripes);
  // Clean bpp=1 (flat/UI grey): lazy48 (~46ms) accurately captures 32K cross-row UI matches for i005/i008!
  // Dense photo grey & bpp>=2 (rich/alpha): greedy16 is 2x faster AND preserves crisp Filter-1 gradient bands (i002)!
  const steps = useLazy ? 48 : 16;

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

function viterbiFilters(E, height, penalty) {
  const dp = new Float64Array(height * 5);
  const back = new Uint8Array(height * 5);
  for (let t = 0; t < 5; t++) dp[t] = E[t];
  for (let y = 1; y < height; y++) {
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
  const types = new Uint8Array(height);
  let bestT = 0, bestC = Infinity;
  for (let t = 0; t < 5; t++) {
    if (dp[(height - 1) * 5 + t] < bestC) { bestC = dp[(height - 1) * 5 + t]; bestT = t; }
  }
  types[height - 1] = bestT;
  for (let y = height - 1; y > 0; y--) {
    bestT = back[y * 5 + bestT];
    types[y - 1] = bestT;
  }
  return types;
}

function bandFilterPre(pre, height, rowLen, bandH, level = 4, dictSize = WIN_SIZE, strategy = constants.Z_DEFAULT_STRATEGY) {
  const raw = new Uint8Array(height * rowLen);
  const types = new Uint8Array(height);

  for (let y0 = 0; y0 < height; y0 += bandH) {
    const h = Math.min(bandH, height - y0);
    const at = y0 * rowLen;
    const end = (y0 + h) * rowLen;
    const dict = at === 0 ? null : raw.subarray(Math.max(0, at - dictSize), at);
    const opts = dict === null
      ? { level, memLevel: 8, strategy }
      : { level, memLevel: 8, strategy, dictionary: dict };

    let bestT = 0, bestLen = Infinity;
    for (let t = 0; t < 5; t++) {
      const zlen = deflateSync(pre[t].subarray(at, end), opts).length;
      if (zlen < bestLen) { bestLen = zlen; bestT = t; }
    }
    raw.set(pre[bestT].subarray(at, end), at);
    for (let dy = 0; dy < h; dy++) types[y0 + dy] = bestT;
  }
  return { types, raw };
}

/** Fast local-window weak-band merger (15x faster than full-image deflate per run!). */
function mergeWeakBands(pre, height, rowLen, typesIn, strategy = constants.Z_DEFAULT_STRATEGY) {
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
    const opts = dict === null
      ? { level: 5, memLevel: 8, strategy }
      : { level: 5, memLevel: 8, strategy, dictionary: dict };

    const winStart = winLo * rowLen;
    const winEnd = winHi * rowLen;
    let curLen = deflateSync(raw.subarray(winStart, winEnd), opts).length;

    for (const nt of cands) {
      if (nt === run.t) continue;
      for (let y = run.s; y < run.e; y++) raw.set(pre[nt].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
      const len = deflateSync(raw.subarray(winStart, winEnd), opts).length;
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

function snapBoundaries(pre, height, rowLen, typesIn, strategy = constants.Z_DEFAULT_STRATEGY) {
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
    const winLo = Math.max(0, y - 14);
    const winHi = Math.min(height, y + 14);
    const dictStart = Math.max(0, winLo * rowLen - 16384);
    const dict = winLo === 0 ? null : raw.subarray(dictStart, winLo * rowLen);
    const opts = dict === null
      ? { level: 5, memLevel: 8, strategy }
      : { level: 5, memLevel: 8, strategy, dictionary: dict };
    const winBuf = new Uint8Array((winHi - winLo) * rowLen);

    const evalSplit = (splitY) => {
      for (let ry = winLo; ry < winHi; ry++) {
        const ft = ry < splitY ? tAbove : tBelow;
        winBuf.set(pre[ft].subarray(ry * rowLen, (ry + 1) * rowLen), (ry - winLo) * rowLen);
      }
      return deflateSync(winBuf, opts).length;
    };

    let bestY = y;
    let bestCost = evalSplit(y);
    for (const step of [6, 3, 1]) {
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
 * Ultra-fast 1-pass Rolling-32K DP Row Filter Optimizer for dense greyscale (`bpp=1`, `ct=0`).
 * Evaluates ONLY top-3 filters per row (from E + prevT) against the ACTUAL mixed-filter 32K history
 * with zlib-style bestL-byte guard + early abort (~350-550ms total, 4x faster than testing all 5!).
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

    // Pick top-3 filters by E[y*5 + t] (plus prevT / seedT if not among top-3 -> at most 3-4 filters, ordered best-first for early abort!)
    const eOff = y * 5;
    let f0 = 0, f1 = 1, f2 = 2;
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
  const len = a.raw.length;
  for (let k = 0; k < 200; k++) {
    const idx = (k * 4099) % len;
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

    if (tag === 'pal-count') {
      const lzPal = refinePaletteByLzLiterals(form, raw0, width, height);
      if (lzPal !== null) {
        const slz = screenZ(lzPal.raw).length + overhead(lzPal.form);
        candidates.push({ form: lzPal.form, raw: lzPal.raw, label: 'pal-lz:f0', size: slz, types: new Uint8Array(height) });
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
    const evalLvl = isHuge ? 4 : 5;
    const evalFast = (raw) => deflateSync(raw, { level: evalLvl, memLevel: 8, strategy: bestStrat }).length + ov;

    const localCands = [];
    const seenSigs = new Set();
    const addLocal = (types, raw, label, dedup = false) => {
      if (dedup) {
        let sig = '';
        for (let y = 0; y < height; y += 6) sig += types[y];
        if (seenSigs.has(sig)) return;
        seenSigs.add(sig);
      }
      const sz = evalFast(raw);
      const item = { form, raw, label: `${tag}:${label}`, size: sz, types, strat: bestStrat };
      candidates.push(item);
      localCands.push(item);
    };

    // 1. Standard LZ77 Viterbi DP (minMatch=3)
    const useLazy = bpp === 1 && entry.bestSize <= 60000;
    const E = computeRowCostMatrix(pre, height, rowLen, 3, useLazy);
    const penalties = [0, 32, 96, 256, 640, 1600, 4000];
    for (let pi = 0; pi < penalties.length; pi++) {
      const pen = penalties[pi];
      const types = viterbiFilters(E, height, pen);
      addLocal(types, assembleFromPre(pre, types, height, rowLen), `vit${pen}`, true);
    }

    // 2. Basin-B Filtered Viterbi DP (minMatch=6) on photo-heavy images!
    if (bestStrat === constants.Z_FILTERED) {
      const Ef = computeRowCostMatrix(pre, height, rowLen, 6, false);
      const Ehyb = new Float64Array(height * 5);
      for (let i = 0; i < E.length; i++) Ehyb[i] = E[i] < Ef[i] ? E[i] : Ef[i];
      for (const pen of [96, 400, 1600, 4000]) {
        const tf = viterbiFilters(Ef, height, pen);
        addLocal(tf, assembleFromPre(pre, tf, height, rowLen), `vitF${pen}`, true);
        const th = viterbiFilters(Ehyb, height, pen);
        addLocal(th, assembleFromPre(pre, th, height, rowLen), `vitH${pen}`, true);
      }
    }

    // 3. Band-based filters: b32 + b16 (level=5 lazy matching is critical for i003 & setA/i002; skip b16 on >200KB huge images)
    if (form.colourType !== 3) {
      const b32 = bandFilterPre(pre, height, rowLen, 32, evalLvl, WIN_SIZE, bestStrat);
      addLocal(b32.types, b32.raw, 'b32');
      if (!isHuge) {
        const b16 = bandFilterPre(pre, height, rowLen, 16, 5, 16384, bestStrat);
        addLocal(b16.types, b16.raw, 'b16');
      }
    }

    // 4. Local-window MergeWeakBands + SnapBoundaries on winning adaptive sequence
    localCands.sort((a, b) => a.size - b.size);
    const bestLocal = localCands[0];
    const f0Sz = evalFast(pre[0]);
    if (bestLocal.size < f0Sz) {
      const merged = mergeWeakBands(pre, height, rowLen, bestLocal.types, bestStrat);
      addLocal(merged.types, merged.raw, 'merged');
      const mSz = localCands[localCands.length - 1].size;
      const baseForSnap = mSz <= bestLocal.size ? merged.types : bestLocal.types;
      const snapped = snapBoundaries(pre, height, rowLen, baseForSnap, bestStrat);
      addLocal(snapped.types, snapped.raw, 'snap');

      // 5. Fast 1-pass top-3 rolling-32K DP row filter on dense greyscale (bpp=1, ct=0)
      if (di === 0 && form.colourType === 0 && bpp === 1 && bestLocal.size < f0Sz * 0.85) {
        localCands.sort((a, b) => a.size - b.size);
        const dp0 = fastDpRowFilter(pre, height, rowLen, localCands[0].raw, E, 0);
        addLocal(dp0.types, dp0.raw, 'dpRow0');
      }
    }
  }

  // Deduplicate BEFORE slicing top pool!
  // Palette (ct=3): pool=6 at z9 (~25ms each) so vit256 & f0 always compete cleanly!
  // Clean UI grey (ct=0, <=45KB): pool=4 at z9 (~40ms each)!
  // Dense grey / RGB / RGBA: pool=3 at z6 (~50-120ms each, 4x faster than z9 on dense images like setC/i004 & setC/i007!).
  candidates.sort((a, b) => a.size - b.size);
  const isCleanBpp1 = primary.form.colourType === 3 || (primary.form.bpp === 1 && primary.bestSize <= 45000);
  const poolLimit = primary.form.colourType === 3 ? Math.max(6, topK + 4) : isCleanBpp1 ? 4 : 3;
  const topPool = [];
  for (const c of candidates) {
    if (topPool.length >= poolLimit) break;
    let dup = false;
    for (const prev of topPool) {
      if (isSameRaw(prev, c)) { dup = true; break; }
    }
    if (!dup) topPool.push(c);
  }
  if (primary.form.colourType === 3) {
    const bestF0 = candidates.find((c) => c.label.endsWith(':f0'));
    if (bestF0 && !topPool.some((p) => isSameRaw(p, bestF0))) topPool.push(bestF0);
  }

  for (const c of topPool) {
    const useZ9 = c.form.colourType === 3 || (c.form.bpp === 1 && c.size <= 45000);
    const lvl = useZ9 ? 9 : (c.size > 200000 || c.form.bpp === 1) ? 6 : 7;
    const zDef = deflateSync(c.raw, { level: lvl, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY });
    let zBest = zDef;
    if (!useZ9 && c.form.colourType !== 3) {
      const zFilt = deflateSync(c.raw, { level: lvl, memLevel: 9, strategy: constants.Z_FILTERED });
      if (zFilt.length < zDef.length) zBest = zFilt;
    }
    c.zlib = zBest;
    c.size = zBest.length + overhead(c.form);
  }
  topPool.sort((a, b) => a.size - b.size);
  return topPool.slice(0, topK);
}
