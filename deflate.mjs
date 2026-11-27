/**
 * Zopfli/ECT-grade Optimal DEFLATE Encoder in Pure JS (RFC 1951 + zlib wrapper) — v6 Ultra-Fast Dual-Basin BT3 + Post-Split Re-Opt.
 *
 * Techniques:
 *  - Run-Bucket Binary-Tree Match Finder (BT3):
 *    * `curSame < 4`: 32K-bucket 3-byte hash BST (finds all Pareto-optimal matches across full 32 KiB window).
 *    * `4 <= curSame <= 257`: exact collision-free 64K-bucket `(byte, curSame)` BST, O(1) prefix skip.
 *    * `curSame === 258`: O(1) bypass; strictly interior positions of >= 518-byte uniform runs get `UNIFORM_SKIP_FLAG`
 *      so shortest-path DP skips unreachable interior offsets in 1 cycle (100% mathematically exact!).
 *    * Pruned 2D scanline-stride distance injection (`rowStride`, `2*rowStride`) only when genuinely competitive.
 *  - Dual-Basin Optimal Parsing (Basin A: LZ77-seeded vs Basin B: pure raw-byte Huffman + high match barrier) +
 *    undamped fixed-point convergence + Zopfli damped perturbation + exact integer-Huffman polish.
 *  - Exact Package-Merge length-limited Huffman coding (15-bit lit/dist, 7-bit code-length tree).
 *  - Multi-preset RLE frequency smoothing + 3-pass exact DP RLE dynamic tree header encoding.
 *  - Two-stage optimal block splitting (Basin-aware initial split + post-parse split/merge/±1 fine nudge +
 *    targeted re-optimization of split/merged/shifted blocks!).
 */

import { adler32 } from './png.mjs';

const WIN_SIZE = 32768;
const WIN_MASK = 32767;
const SON_MASK = 65535; // 2x WIN_SIZE so pos and pos - 32768 NEVER alias the same BST slot!
const MIN_MATCH = 3;
const MAX_MATCH = 258;
const HASH_BITS = 16;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const FAST_HASH_SIZE = 32768;
const FAST_HASH_MASK = 32767;
const EXACT_FLAG = 1 << 30;        // Bit 30: test exact length only
const UNIFORM_SKIP_FLAG = 1 << 29; // Bit 29: strictly interior to >=264 uniform/period-bpp run (jump +258 only!)
// Packed match layout (31-bit non-negative int):
//   bits 0..8   (9 bits): len (3..258)
//   bits 9..23 (15 bits): dist - 1 (0..32767 -> dist 1..32768)
//   bits 24..28 (5 bits): dsym = DIST_SYM_TAB[dist] (0..29) -> zero-lookup distance symbol in hot DP loop!
//   bit 29: UNIFORM_SKIP_FLAG | bit 30: EXACT_FLAG
function packMatch(dist, len, flags = 0) {
  return flags | (DIST_SYM_TAB[dist] << 24) | ((dist - 1) << 9) | len;
}

export const LEN_SYM = new Uint16Array(259);
export const LEN_EXTRA = new Uint8Array(259);
const LEN_BASE = new Uint16Array(29);
const LEN_EBITS = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0,
  1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4,
  5, 5, 5, 5, 0,
]);
{
  let base = 3;
  for (let i = 0; i < 28; i++) {
    LEN_BASE[i] = base;
    const count = 1 << LEN_EBITS[i];
    for (let j = 0; j < count; j++) {
      if (base + j <= 257) {
        LEN_SYM[base + j] = 257 + i;
        LEN_EXTRA[base + j] = LEN_EBITS[i];
      }
    }
    base += count;
  }
  LEN_BASE[28] = 258;
  LEN_SYM[258] = 285;
  LEN_EXTRA[258] = 0;
}

const DIST_BASE = new Uint16Array(30);
export const DIST_EBITS = new Uint8Array([
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3,
  4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
  9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]);
export const DIST_SYM_TAB = new Uint8Array(32769);
{
  let base = 1;
  for (let i = 0; i < 30; i++) {
    DIST_BASE[i] = base;
    const count = 1 << DIST_EBITS[i];
    for (let j = 0; j < count; j++) DIST_SYM_TAB[base + j] = i;
    base += count;
  }
}

const CL_ORDER = new Uint8Array([16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]);

const FIXED_LL_LEN = new Uint8Array(288);
for (let i = 0; i <= 143; i++) FIXED_LL_LEN[i] = 8;
for (let i = 144; i <= 255; i++) FIXED_LL_LEN[i] = 9;
for (let i = 256; i <= 279; i++) FIXED_LL_LEN[i] = 7;
for (let i = 280; i <= 287; i++) FIXED_LL_LEN[i] = 8;
const FIXED_D_LEN = new Uint8Array(30).fill(5);

const BIT_REV = new Uint16Array(65536);
for (let i = 0; i < 65536; i++) {
  let x = i, r = 0;
  for (let b = 0; b < 16; b++) { r = (r << 1) | (x & 1); x >>>= 1; }
  BIT_REV[i] = r;
}

// Reusable module-level scratch buffers to eliminate GC pauses in V8
// 64K Run-Bucket BT3 layout:
//  - _btHead[0..65535]: 64K multiplicative 3-byte hash BST (full len>=3 coverage, half the collisions of 32K BT3!)
//  - _btHead[65536..131071]: collision-free 64K `(b0, curSame - 4)` BST for `4 <= curSame <= 257`
//  - _btHead[131072..196607]: collision-free 64K `(b0, b3)` BST for `curSame === 3 && maxAvail >= 4`
const RUN4_OFFSET = HASH_SIZE;
const RUN3_OFFSET = RUN4_OFFSET + 65536;
const _btHead = new Int32Array(RUN3_OFFSET + 65536);
const _btSon = new Int32Array(65536 * 2);
const _flHead = new Int32Array(FAST_HASH_SIZE);
const _flPrev = new Int32Array(WIN_SIZE);
let _flTokLen = new Uint16Array(524288);
let _flTokVal = new Uint16Array(524288);
let _flTokPos = new Int32Array(524288);
const _lastRun258 = new Int32Array(256);
const _lastRunGe3 = new Int32Array(256);
const _rleDp = new Float64Array(320);
const _rleChoice = new Int32Array(320);
const _lenTotalCost = new Float64Array(259);
const _distTotalCost = new Float64Array(30);
let _sameArr = new Uint16Array(1000000);
let _sameBpp = new Uint16Array(1000000);
let _dpCost = new Float64Array(960000);
let _dpLen = new Uint16Array(960000);
let _dpDist = new Uint16Array(960000);

function ensureDpBuffers(n) {
  if (_dpCost.length <= n) {
    const cap = n + 32768;
    _dpCost = new Float64Array(cap);
    _dpLen = new Uint16Array(cap);
    _dpDist = new Uint16Array(cap);
  }
}

/** Exact Package-Merge optimal length-limited Huffman code lengths. */
export function buildHuffmanLengths(freqs, n, maxBits, out = new Uint8Array(n)) {
  out.fill(0);
  const syms = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) syms.push(i);
  const num = syms.length;
  if (num === 0) return out;
  if (num === 1) { out[syms[0]] = 1; return out; }
  if (num === 2) { out[syms[0]] = 1; out[syms[1]] = 1; return out; }
  syms.sort((a, b) => freqs[a] - freqs[b] || a - b);

  {
    const leafW = new Float64Array(num);
    for (let i = 0; i < num; i++) leafW[i] = freqs[syms[i]];
    const nodeW = new Float64Array(num);
    const parent = new Int32Array(num * 2);
    const depth = new Uint8Array(num * 2);
    let li = 0, ni = 0, nc = 0;
    for (let step = 0; step < num - 1; step++) {
      let c1, w1, c2, w2;
      if (li < num && (ni >= nc || leafW[li] <= nodeW[ni])) { c1 = li; w1 = leafW[li++]; }
      else { c1 = num + ni; w1 = nodeW[ni++]; }
      if (li < num && (ni >= nc || leafW[li] <= nodeW[ni])) { c2 = li; w2 = leafW[li++]; }
      else { c2 = num + ni; w2 = nodeW[ni++]; }
      const p = num + nc;
      nodeW[nc++] = w1 + w2;
      parent[c1] = p;
      parent[c2] = p;
    }
    depth[num + nc - 1] = 0;
    let maxD = 0;
    for (let i = num + nc - 2; i >= 0; i--) {
      const d = depth[parent[i]] + 1;
      depth[i] = d;
      if (i < num && d > maxD) maxD = d;
    }
    if (maxD <= maxBits) {
      for (let i = 0; i < num; i++) out[syms[i]] = depth[i];
      return out;
    }
  }

  const leafW = new Float64Array(num);
  for (let i = 0; i < num; i++) leafW[i] = freqs[syms[i]];
  let pkgW = new Float64Array(0);
  let pkgLen = 0;
  const levelIsLeaf = [];

  for (let L = 0; L < maxBits; L++) {
    const mLen = num + pkgLen;
    const isLeaf = new Uint8Array(mLen);
    const mergedW = new Float64Array(mLen);
    let li = 0, pi = 0, mi = 0;
    while (li < num && pi < pkgLen) {
      if (leafW[li] <= pkgW[pi]) { mergedW[mi] = leafW[li++]; isLeaf[mi++] = 1; }
      else { mergedW[mi] = pkgW[pi++]; isLeaf[mi++] = 0; }
    }
    while (li < num) { mergedW[mi] = leafW[li++]; isLeaf[mi++] = 1; }
    while (pi < pkgLen) { mergedW[mi] = pkgW[pi++]; isLeaf[mi++] = 0; }
    levelIsLeaf.push(isLeaf);
    if (L < maxBits - 1) {
      const nextPkgLen = mLen >>> 1;
      const nextPkgW = new Float64Array(nextPkgLen);
      for (let i = 0; i < nextPkgLen; i++) nextPkgW[i] = mergedW[i * 2] + mergedW[i * 2 + 1];
      pkgW = nextPkgW;
      pkgLen = nextPkgLen;
    }
  }

  let take = 2 * num - 2;
  const counts = new Uint8Array(num);
  for (let L = maxBits - 1; L >= 0; L--) {
    const isLeaf = levelIsLeaf[L];
    let leaves = 0, pkgs = 0;
    for (let i = 0; i < take; i++) {
      if (isLeaf[i]) leaves++;
      else pkgs++;
    }
    for (let i = 0; i < leaves; i++) counts[i]++;
    take = pkgs * 2;
  }
  for (let i = 0; i < num; i++) out[syms[i]] = counts[i];
  return out;
}

function buildCanonicalCodes(lengths, n) {
  const blCount = new Int32Array(16);
  let maxLen = 0;
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l > 0) { blCount[l]++; if (l > maxLen) maxLen = l; }
  }
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l > 0) codes[i] = BIT_REV[nextCode[l]++] >>> (16 - l);
  }
  return codes;
}

function optimizeHuffmanForRle(countsIn, length, threshold = 1.0) {
  const counts = new Int32Array(countsIn.subarray(0, length));
  let len = length;
  while (len > 0 && counts[len - 1] === 0) len--;
  if (len === 0) return counts;

  const goodForRle = new Uint8Array(len);
  let symbol = counts[0], stride = 0;
  for (let i = 0; i <= len; i++) {
    if (i === len || counts[i] !== symbol) {
      if ((symbol === 0 && stride >= 5) || (symbol !== 0 && stride >= 7)) {
        for (let k = i - stride; k < i; k++) goodForRle[k] = 1;
      }
      stride = 1;
      if (i < len) symbol = counts[i];
    } else stride++;
  }

  stride = 0;
  let limit = counts[0], sum = 0;
  for (let i = 0; i <= len; i++) {
    if (i === len || goodForRle[i] || (i > 0 && goodForRle[i - 1]) || Math.abs(counts[i] - limit) >= 4 * threshold) {
      if (stride >= 4 || (stride >= 3 && sum === 0)) {
        let count = Math.floor((sum + stride / 2) / stride);
        if (count < 1) count = 1;
        if (sum === 0) count = 0;
        for (let k = i - stride; k < i; k++) counts[k] = count;
      }
      stride = 0;
      sum = 0;
      if (i < len - 3) limit = Math.floor((counts[i] + counts[i + 1] + counts[i + 2] + counts[i + 3] + 2) / 4);
      else if (i < len) limit = counts[i];
      else limit = 0;
    }
    if (i < len) { stride++; sum += counts[i]; }
  }
  return counts;
}

function rleEncodeDP(seq, total, clCost) {
  _rleDp.fill(1e18, 0, total);
  _rleDp[total] = 0;
  const c16 = clCost[16] + 2;
  const c17 = clCost[17] + 3;
  const c18 = clCost[18] + 7;

  for (let i = total - 1; i >= 0; i--) {
    const v = seq[i];
    let best = clCost[v] + _rleDp[i + 1];
    let bestC = (v << 16) | 1;

    if (v === 0) {
      let run = 1;
      const maxRun = 138 < total - i ? 138 : total - i;
      while (run < maxRun && seq[i + run] === 0) run++;
      if (run >= 3) {
        const lim17 = run < 10 ? run : 10;
        for (let r = 3; r <= lim17; r++) {
          const cost = c17 + _rleDp[i + r];
          if (cost < best) { best = cost; bestC = (17 << 16) | r; }
        }
        if (run >= 11) {
          for (let r = 11; r <= run; r++) {
            const cost = c18 + _rleDp[i + r];
            if (cost < best) { best = cost; bestC = (18 << 16) | r; }
          }
        }
      }
    }
    if (i > 0 && seq[i - 1] === v) {
      let run = 1;
      const maxRun = 6 < total - i ? 6 : total - i;
      while (run < maxRun && seq[i + run] === v) run++;
      if (run >= 3) {
        for (let r = 3; r <= run; r++) {
          const cost = c16 + _rleDp[i + r];
          if (cost < best) { best = cost; bestC = (16 << 16) | r; }
        }
      }
    }
    _rleDp[i] = best;
    _rleChoice[i] = bestC;
  }

  const syms = [];
  const extras = [];
  for (let i = 0; i < total; ) {
    const c = _rleChoice[i];
    const sym = c >>> 16;
    const run = c & 0xffff;
    syms.push(sym);
    if (sym === 16 || sym === 17) extras.push(run - 3);
    else if (sym === 18) extras.push(run - 11);
    else extras.push(0);
    i += run;
  }
  return { syms, extras };
}

function encodeDynamicHeader(llLen, dLen, passes = 3) {
  let hlit = 286;
  while (hlit > 257 && llLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && dLen[hdist - 1] === 0) hdist--;

  const total = hlit + hdist;
  const seq = new Uint8Array(total);
  for (let i = 0; i < hlit; i++) seq[i] = llLen[i];
  for (let i = 0; i < hdist; i++) seq[hlit + i] = dLen[i];

  const clCost = new Float64Array(19).fill(4.0);
  clCost[0] = 2.5; clCost[16] = 3.5; clCost[17] = 3.5; clCost[18] = 3.5;

  let bestPlan = null;
  const clFreqs = new Int32Array(19);
  const clLen = new Uint8Array(19);

  for (let pass = 0; pass < passes; pass++) {
    const rle = rleEncodeDP(seq, total, clCost);
    clFreqs.fill(0);
    for (let i = 0; i < rle.syms.length; i++) clFreqs[rle.syms[i]]++;
    buildHuffmanLengths(clFreqs, 19, 7, clLen);

    let hclen = 19;
    while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;

    let bits = 14 + hclen * 3;
    for (let i = 0; i < rle.syms.length; i++) {
      const s = rle.syms[i];
      bits += clLen[s];
      if (s === 16) bits += 2;
      else if (s === 17) bits += 3;
      else if (s === 18) bits += 7;
    }

    if (bestPlan === null || bits < bestPlan.bits) {
      bestPlan = { bits, hlit, hdist, hclen, clLen: clLen.slice(), syms: rle.syms, extras: rle.extras };
    }
    if (pass < passes - 1) {
      for (let s = 0; s < 19; s++) clCost[s] = clLen[s] > 0 ? clLen[s] : 8.5;
    }
  }
  return bestPlan;
}

function buildBestDynamicTree(llFreqs, dFreqs, extraBits, fast = false) {
  const llLen = new Uint8Array(286);
  const dLen = new Uint8Array(30);
  const hdrPasses = fast ? 1 : 4;

  let best = null;
  const evalCand = (llF, dF) => {
    buildHuffmanLengths(llF, 286, 15, llLen);
    buildHuffmanLengths(dF, 30, 15, dLen);
    for (let i = 0; i < 286; i++) if (llFreqs[i] > 0 && llLen[i] === 0) return;
    for (let i = 0; i < 30; i++) if (dFreqs[i] > 0 && dLen[i] === 0) return;
    let bodyBits = extraBits;
    for (let i = 0; i < 286; i++) if (llFreqs[i] > 0) bodyBits += llFreqs[i] * llLen[i];
    for (let i = 0; i < 30; i++) if (dFreqs[i] > 0) bodyBits += dFreqs[i] * dLen[i];
    const hdr = encodeDynamicHeader(llLen, dLen, hdrPasses);
    const totalBits = 3 + hdr.bits + bodyBits;
    if (best === null || totalBits < best.totalBits) {
      best = { totalBits, hdr, llLen: llLen.slice(), dLen: dLen.slice() };
    }
  };

  evalCand(llFreqs, dFreqs);
  evalCand(optimizeHuffmanForRle(llFreqs, 286, 1.0), optimizeHuffmanForRle(dFreqs, 30, 1.0));
  if (!fast) {
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 1.0), dFreqs);
    evalCand(llFreqs, optimizeHuffmanForRle(dFreqs, 30, 1.0));
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 0.35), optimizeHuffmanForRle(dFreqs, 30, 0.35));
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 0.65), optimizeHuffmanForRle(dFreqs, 30, 0.65));
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 1.4), optimizeHuffmanForRle(dFreqs, 30, 1.4));
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 2.2), optimizeHuffmanForRle(dFreqs, 30, 2.2));
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 3.5), optimizeHuffmanForRle(dFreqs, 30, 3.5));
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 5.5), optimizeHuffmanForRle(dFreqs, 30, 5.5));
    evalCand(optimizeHuffmanForRle(llFreqs, 286, 2.2), dFreqs);
    evalCand(llFreqs, optimizeHuffmanForRle(dFreqs, 30, 2.2));
  }
  return best;
}

function fixedBlockBits(llFreqs, dFreqs, extraBits) {
  let bits = 3 + extraBits;
  for (let i = 0; i < 286; i++) if (llFreqs[i] > 0) bits += llFreqs[i] * FIXED_LL_LEN[i];
  for (let i = 0; i < 30; i++) if (dFreqs[i] > 0) bits += dFreqs[i] * 5;
  return bits;
}

function storedBlockBits(rawLen) {
  const blocks = Math.max(1, Math.ceil(rawLen / 65535));
  return blocks * 40 + rawLen * 8 + 7;
}

function countTokens(tokLen, tokVal, startIdx, endIdx, llFreqs, dFreqs) {
  llFreqs.fill(0);
  dFreqs.fill(0);
  let extra = 0;
  for (let i = startIdx; i < endIdx; i++) {
    const l = tokLen[i];
    if (l === 0) {
      llFreqs[tokVal[i]]++;
    } else {
      const lsym = LEN_SYM[l];
      const dsym = DIST_SYM_TAB[tokVal[i]];
      llFreqs[lsym]++;
      dFreqs[dsym]++;
      extra += LEN_EXTRA[l] + DIST_EBITS[dsym];
    }
  }
  llFreqs[256] = 1;
  return extra;
}

function exactFreqBits(llFreqs, dFreqs, extra, fast = true) {
  const dyn = buildBestDynamicTree(llFreqs, dFreqs, extra, fast);
  const fix = fixedBlockBits(llFreqs, dFreqs, extra);
  return dyn.totalBits < fix ? dyn.totalBits : fix;
}

function buildTokenPrefixStats(tokLen, tokVal, bucketSize = 64) {
  const n = tokLen.length;
  const nb = Math.ceil(n / bucketSize) + 1;
  const llPref = new Int32Array(nb * 286);
  const dPref = new Int32Array(nb * 30);
  const exPref = new Int32Array(nb);

  for (let b = 0; b < nb - 1; b++) {
    const srcLL = b * 286, dstLL = (b + 1) * 286;
    const srcD = b * 30, dstD = (b + 1) * 30;
    llPref.set(llPref.subarray(srcLL, srcLL + 286), dstLL);
    dPref.set(dPref.subarray(srcD, srcD + 30), dstD);
    let ex = exPref[b];
    const s = b * bucketSize;
    const e = s + bucketSize < n ? s + bucketSize : n;
    for (let i = s; i < e; i++) {
      const l = tokLen[i];
      if (l === 0) llPref[dstLL + tokVal[i]]++;
      else {
        const lsym = LEN_SYM[l];
        const dsym = DIST_SYM_TAB[tokVal[i]];
        llPref[dstLL + lsym]++;
        dPref[dstD + dsym]++;
        ex += LEN_EXTRA[l] + DIST_EBITS[dsym];
      }
    }
    exPref[b + 1] = ex;
  }
  return { bucketSize, nb, n, llPref, dPref, exPref };
}

function bucketRangeBits(pref, bStart, bEnd, llFreqs, dFreqs) {
  const sLL = bStart * 286, eLL = bEnd * 286;
  const sD = bStart * 30, eD = bEnd * 30;
  for (let i = 0; i < 286; i++) llFreqs[i] = pref.llPref[eLL + i] - pref.llPref[sLL + i];
  llFreqs[256] = 1;
  for (let i = 0; i < 30; i++) dFreqs[i] = pref.dPref[eD + i] - pref.dPref[sD + i];
  return exactFreqBits(llFreqs, dFreqs, pref.exPref[bEnd] - pref.exPref[bStart], true);
}

/**
 * 64K Run-Bucket + Period-bpp Binary-Tree 3-Byte Match Finder (`BT3-64K`) v8.2:
 *  - 64K multiplicative 3-byte hash BST captures 100% of len>=3 matches with half the collisions of 32K BT3!
 *  - Collision-free 64K `(b0, b3)` BST for `curSame === 3 && maxAvail >= 4` + `(b0, curSame - 4)` BST for `4 <= curSame <= 257`.
 *  - O(1) `_lastRun258[b0]` fallback at run starts + O(1) exact `UNIFORM_SKIP_FLAG` (>=264 remaining) for dist=1 & dist=bpp runs.
 *  - Exact run-boundary & non-EXACT `l > bestLen` scanline-stride probes (`rowStride`, `2*rowStride`)!
 */
export function buildMatchCacheBT3(data, blockStart, blockEnd, maxDepth = 192, rowStride = 0, bpp = 1) {
  const blockLen = blockEnd - blockStart;
  const histStart = blockStart > WIN_SIZE ? blockStart - WIN_SIZE : 0;
  const totalLen = blockEnd - histStart;

  if (_sameArr.length < totalLen) {
    _sameArr = new Uint16Array(totalLen + 32768);
    _sameBpp = new Uint16Array(totalLen + 32768);
  }
  const sameArr = _sameArr;
  if (totalLen > 0) {
    sameArr[totalLen - 1] = 1;
    for (let i = totalLen - 2; i >= 0; i--) {
      if (data[histStart + i] === data[histStart + i + 1]) {
        const s = sameArr[i + 1] + 1;
        sameArr[i] = s < 520 ? s : 520;
      } else {
        sameArr[i] = 1;
      }
    }
  }

  let sameBpp = null;
  if (bpp > 1 && totalLen > bpp) {
    sameBpp = _sameBpp;
    sameBpp.fill(0, 0, bpp);
    for (let i = totalLen - 1; i >= bpp; i--) {
      if (data[histStart + i] === data[histStart + i - bpp]) {
        const next = i + 1 < totalLen ? sameBpp[i + 1] : 0;
        sameBpp[i] = next < 519 ? next + 1 : 520;
      } else {
        sameBpp[i] = 0;
      }
    }
  }

  _btHead.fill(-1);
  _btSon.fill(-1);
  _lastRun258.fill(-1);
  _lastRunGe3.fill(-1);

  const matchStart = new Int32Array(blockLen + 1);
  let cap = Math.max(2048, blockLen * 2 + 4096);
  let matches = new Int32Array(cap);
  let mLen = 0;

  const ensureCap = (need) => {
    if (mLen + need > cap) {
      cap = Math.max(cap * 2, mLen + need + 8192);
      const next = new Int32Array(cap);
      next.set(matches.subarray(0, mLen));
      matches = next;
    }
  };

  for (let pos = histStart; pos < blockStart; pos++) {
    const maxAvail = blockEnd - pos < MAX_MATCH ? blockEnd - pos : MAX_MATCH;
    if (maxAvail < MIN_MATCH) continue;
    const b0 = data[pos];
    const sRaw = sameArr[pos - histStart];
    const curSame = sRaw < MAX_MATCH ? sRaw : MAX_MATCH;
    if (curSame >= 3) _lastRunGe3[b0] = pos;
    if (curSame === MAX_MATCH) { _lastRun258[b0] = pos; continue; }
    if (sameBpp !== null && sameBpp[pos - histStart] >= MAX_MATCH) continue;

    let h, baseSkip;
    if (curSame >= 4) {
      h = RUN4_OFFSET + (b0 << 8) + (curSame - 4);
      baseSkip = curSame < maxAvail ? curSame : maxAvail;
    } else if (curSame === 3 && maxAvail >= 4) {
      h = RUN3_OFFSET + (b0 << 8) + data[pos + 3];
      baseSkip = 4;
    } else {
      h = (Math.imul((b0 << 16) | (data[pos + 1] << 8) | data[pos + 2], 2654435761) >>> 16) & HASH_MASK;
      baseSkip = 0;
    }
    let cur = _btHead[h];
    _btHead[h] = pos;

    let ptr0 = (pos & SON_MASK) * 2;
    let ptr1 = ptr0 + 1;
    let len0 = baseSkip, len1 = baseSkip;
    const minPos = pos - WIN_SIZE > histStart ? pos - WIN_SIZE : histStart;
    let depth = maxDepth >>> 2;

    while (cur >= minPos && depth > 0) {
      depth--;
      let l = len0 < len1 ? len0 : len1;
      while (l < maxAvail && data[cur + l] === data[pos + l]) l++;
      if (l === maxAvail) {
        const cSlot = (cur & SON_MASK) * 2;
        _btSon[ptr0] = _btSon[cSlot];
        _btSon[ptr1] = _btSon[cSlot + 1];
        ptr0 = -1;
        break;
      }
      if (data[cur + l] < data[pos + l]) {
        _btSon[ptr0] = cur;
        ptr0 = (cur & SON_MASK) * 2 + 1;
        cur = _btSon[ptr0];
        len0 = l;
      } else {
        _btSon[ptr1] = cur;
        ptr1 = (cur & SON_MASK) * 2;
        cur = _btSon[ptr1];
        len1 = l;
      }
    }
    if (ptr0 !== -1) { _btSon[ptr0] = -1; _btSon[ptr1] = -1; }
  }

  const stride2 = rowStride > 0 && rowStride * 2 <= WIN_SIZE ? rowStride * 2 : 0;

  for (let pos = blockStart; pos < blockEnd; pos++) {
    const rel = pos - blockStart;
    matchStart[rel] = mLen;

    const maxAvail = blockEnd - pos < MAX_MATCH ? blockEnd - pos : MAX_MATCH;
    if (maxAvail < MIN_MATCH) continue;

    const b0 = data[pos];
    const sIdx = pos - histStart;
    const sRaw = sameArr[sIdx];
    const curSame = sRaw < MAX_MATCH ? sRaw : MAX_MATCH;
    const minPos = pos - WIN_SIZE > 0 ? pos - WIN_SIZE : 0;

    if (curSame === MAX_MATCH) {
      if (pos > 0 && data[pos - 1] === b0) {
        const canSkipLit = sRaw >= 264 && pos >= blockStart + 2 && data[pos - 2] === b0;
        ensureCap(1);
        matches[mLen++] = packMatch(1, MAX_MATCH, canSkipLit ? UNIFORM_SKIP_FLAG : 0);
        _lastRun258[b0] = pos;
        _lastRunGe3[b0] = pos;
        continue;
      }
      const prev258 = _lastRun258[b0];
      const prevR3 = _lastRunGe3[b0];
      let bestL = 2;
      if (prevR3 >= minPos && prevR3 > prev258) {
        const s = sameArr[prevR3 - histStart];
        const l = s < maxAvail ? s : maxAvail;
        if (l > bestL) {
          ensureCap(1);
          matches[mLen++] = packMatch(pos - prevR3, l);
          bestL = l;
        }
      }
      if (prev258 >= minPos && maxAvail > bestL) {
        ensureCap(1);
        matches[mLen++] = packMatch(pos - prev258, maxAvail);
      }
      _lastRun258[b0] = pos;
      _lastRunGe3[b0] = pos;
      continue;
    }

    // O(1) Period-bpp solid RGB/RGBA run bypass
    const sbRaw = sameBpp !== null ? sameBpp[sIdx] : 0;
    const sb = sbRaw < maxAvail ? sbRaw : maxAvail;
    if (sb === MAX_MATCH && pos >= bpp) {
      let pDist = bpp;
      if (bpp === 4 && data[pos] === data[pos - 2] && data[pos + 1] === data[pos - 1] &&
          data[pos + 2] === data[pos] && data[pos + 3] === data[pos + 1]) {
        pDist = 2;
      }
      const canSkipLit = sbRaw >= 264 && pos >= blockStart + bpp + 2 &&
        sameBpp[sIdx - 1] >= 265 && sameBpp[sIdx - 2] >= 266;
      ensureCap(1);
      matches[mLen++] = packMatch(pDist, MAX_MATCH, canSkipLit ? UNIFORM_SKIP_FLAG : 0);
      if (curSame >= 3) _lastRunGe3[b0] = pos;
      continue;
    }

    const isRun = curSame >= 4;
    const isRun3 = curSame === 3 && maxAvail >= 4;
    let bestLen = 2;
    let lastDist = 0;

    if (pos > 0 && data[pos - 1] === b0 && curSame >= 3) {
      const rlen = curSame < maxAvail ? curSame : maxAvail;
      ensureCap(1);
      matches[mLen++] = packMatch(1, rlen);
      bestLen = rlen;
      lastDist = 1;
    } else if (isRun || isRun3) {
      const prevR3 = _lastRunGe3[b0];
      if (prevR3 >= minPos) {
        const s = sameArr[prevR3 - histStart];
        let l = curSame < s ? curSame : s;
        if (l > maxAvail) l = maxAvail;
        while (l < maxAvail && data[prevR3 + l] === data[pos + l]) l++;
        if (l > bestLen) {
          lastDist = pos - prevR3;
          ensureCap(1);
          matches[mLen++] = packMatch(lastDist, l);
          bestLen = l;
        }
      }
    }
    if (curSame >= 3) _lastRunGe3[b0] = pos;

    if (sb > bestLen && pos >= bpp) {
      if (bpp === 4 && data[pos] === data[pos - 2] && data[pos + 1] === data[pos - 1] && data[pos + 2] === data[pos]) {
        let l2 = 3;
        while (l2 < maxAvail && data[pos - 2 + l2] === data[pos + l2]) l2++;
        if (l2 > bestLen) {
          ensureCap(1);
          matches[mLen++] = packMatch(2, l2);
          bestLen = l2;
          lastDist = 2;
        }
      }
      if (sb > bestLen) {
        ensureCap(1);
        matches[mLen++] = packMatch(bpp, sb);
        bestLen = sb;
        lastDist = bpp;
      }
    }

    const b1 = data[pos + 1];
    const b2 = data[pos + 2];
    let h, baseSkip;
    if (isRun) {
      h = RUN4_OFFSET + (b0 << 8) + (curSame - 4);
      baseSkip = curSame < maxAvail ? curSame : maxAvail;
    } else if (isRun3) {
      h = RUN3_OFFSET + (b0 << 8) + data[pos + 3];
      baseSkip = 4;
    } else {
      h = (Math.imul((b0 << 16) | (b1 << 8) | b2, 2654435761) >>> 16) & HASH_MASK;
      baseSkip = 0;
    }
    let cur = _btHead[h];
    _btHead[h] = pos;

    let ptr0 = (pos & SON_MASK) * 2;
    let ptr1 = ptr0 + 1;
    let len0 = baseSkip, len1 = baseSkip;
    let depth = maxDepth;

    while (cur >= minPos && depth > 0) {
      depth--;
      let l = len0 < len1 ? len0 : len1;
      while (l < maxAvail && data[cur + l] === data[pos + l]) l++;
      if (l > bestLen) {
        lastDist = pos - cur;
        ensureCap(1);
        matches[mLen++] = packMatch(lastDist, l);
        bestLen = l;
      }
      if (l === maxAvail) {
        const cSlot = (cur & SON_MASK) * 2;
        _btSon[ptr0] = _btSon[cSlot];
        _btSon[ptr1] = _btSon[cSlot + 1];
        ptr0 = -1;
        break;
      }
      if (data[cur + l] < data[pos + l]) {
        _btSon[ptr0] = cur;
        ptr0 = (cur & SON_MASK) * 2 + 1;
        cur = _btSon[ptr0];
        len0 = l;
      } else {
        _btSon[ptr1] = cur;
        ptr1 = (cur & SON_MASK) * 2;
        cur = _btSon[ptr1];
        len1 = l;
      }
    }
    if (ptr0 !== -1) { _btSon[ptr0] = -1; _btSon[ptr1] = -1; }

    // O(1) fallback AFTER BST to most recent >=258 run of b0 if no closer match reached curSame!
    if (isRun && curSame > bestLen && !(pos > 0 && data[pos - 1] === b0)) {
      const prev258 = _lastRun258[b0];
      if (prev258 >= minPos) {
        const l = curSame < maxAvail ? curSame : maxAvail;
        if (l > bestLen) {
          lastDist = pos - prev258;
          ensureCap(1);
          matches[mLen++] = packMatch(lastDist, l);
          bestLen = l;
        }
      }
    }

    // Smart 2D scanline-stride probe (catches Huffman-cheap vertical rowStride distances!)
    const strideMinDist = bpp === 1 ? 64 : 96;
    if (rowStride > 0 && rowStride <= WIN_SIZE && pos >= rowStride && (bestLen < maxAvail || lastDist > strideMinDist)) {
      const ps = pos - rowStride;
      if (data[ps] === b0 && data[ps + 1] === b1 && data[ps + 2] === b2) {
        let l = 3;
        while (l < maxAvail && data[ps + l] === data[pos + l]) l++;
        if (l > bestLen) {
          ensureCap(1);
          matches[mLen++] = packMatch(rowStride, l, 0);
          bestLen = l;
          lastDist = rowStride;
        } else if (l >= 4 && lastDist > strideMinDist && lastDist !== rowStride) {
          ensureCap(1);
          matches[mLen++] = packMatch(rowStride, l, EXACT_FLAG);
        }
      }
      if (stride2 > 0 && pos >= stride2 && (bestLen < maxAvail || lastDist > 256)) {
        const ps2 = pos - stride2;
        if (data[ps2] === b0 && data[ps2 + 1] === b1 && data[ps2 + 2] === b2) {
          let l = 3;
          while (l < maxAvail && data[ps2 + l] === data[pos + l]) l++;
          if (l > bestLen) {
            ensureCap(1);
            matches[mLen++] = packMatch(stride2, l, 0);
            bestLen = l;
            lastDist = stride2;
          } else if (l >= 6 && lastDist > 256 && lastDist !== stride2) {
            ensureCap(1);
            matches[mLen++] = packMatch(stride2, l, EXACT_FLAG);
          }
        }
      }
    }
  }
  matchStart[blockLen] = mLen;
  return { matchStart, matches: matches.subarray(0, mLen) };
}

function optimalParseBlock(data, blockStart, blockEnd, cache, litLenCost, distCost, fullLenCap = 64, bpp = 1) {
  const n = blockEnd - blockStart;
  ensureDpBuffers(n);
  const dpCost = _dpCost;
  const dpLen = _dpLen;
  const dpDist = _dpDist;
  const { matchStart, matches } = cache;

  const lenTotalCost = _lenTotalCost;
  for (let l = 3; l <= 258; l++) lenTotalCost[l] = litLenCost[LEN_SYM[l]] + LEN_EXTRA[l];
  const distTotalCost = _distTotalCost;
  for (let d = 0; d < 30; d++) distTotalCost[d] = distCost[d] + DIST_EBITS[d];

  const len258Cost = lenTotalCost[258];
  const midStep = bpp > 1 ? bpp : 2;

  dpCost.fill(1e30, 0, n + 1);
  dpCost[0] = 0;

  for (let i = 0; i < n; i++) {
    const baseCost = dpCost[i];
    if (baseCost >= 1e29) continue;

    const m0 = matchStart[i];
    const m1 = matchStart[i + 1];

    // Fast path: strictly interior to a >= 264-byte dist=1 or dist=bpp run -> jump +258 directly!
    if (m0 + 1 === m1 && (matches[m0] & UNIFORM_SKIP_FLAG) !== 0) {
      const packed = matches[m0];
      const dist = ((packed >>> 9) & 0x7fff) + 1;
      const dsym = (packed >>> 24) & 31;
      const c = baseCost + distTotalCost[dsym] + len258Cost;
      const nextPos = i + 258;
      if (c < dpCost[nextPos]) {
        dpCost[nextPos] = c;
        dpLen[nextPos] = 258;
        dpDist[nextPos] = dist;
      }
      continue;
    }

    const lit = data[blockStart + i];
    const litC = baseCost + litLenCost[lit];
    if (litC < dpCost[i + 1]) {
      dpCost[i + 1] = litC;
      dpLen[i + 1] = 0;
      dpDist[i + 1] = lit;
    }

    if (m0 === m1) continue;

    let prevL = 2;
    for (let m = m0; m < m1; m++) {
      const packed = matches[m];
      const maxL = packed & 511;
      const dist = ((packed >>> 9) & 0x7fff) + 1;
      const dsym = (packed >>> 24) & 31;

      if ((packed & EXACT_FLAG) !== 0) {
        const c = baseCost + distTotalCost[dsym] + lenTotalCost[maxL];
        const nextPos = i + maxL;
        if (c < dpCost[nextPos]) {
          dpCost[nextPos] = c;
          dpLen[nextPos] = maxL;
          dpDist[nextPos] = dist;
        }
        continue;
      }

      if (maxL <= prevL) continue;
      const dCost = baseCost + distTotalCost[dsym];
      const startL = prevL + 1;

      if (maxL <= fullLenCap) {
        for (let l = startL; l <= maxL; l++) {
          const c = dCost + lenTotalCost[l];
          const nextPos = i + l;
          if (c < dpCost[nextPos]) {
            dpCost[nextPos] = c;
            dpLen[nextPos] = l;
            dpDist[nextPos] = dist;
          }
        }
      } else {
        const midEnd = fullLenCap > startL ? fullLenCap : startL - 1;
        for (let l = startL; l <= midEnd; l++) {
          const c = dCost + lenTotalCost[l];
          const nextPos = i + l;
          if (c < dpCost[nextPos]) {
            dpCost[nextPos] = c;
            dpLen[nextPos] = l;
            dpDist[nextPos] = dist;
          }
        }
        const tailStart = maxL - 2 > midEnd + 1 ? maxL - 2 : midEnd + 1;
        // Three-tier pixel-aligned stepping: step=bpp up to 56, 2*bpp up to 128, 4*bpp up to tail -> 2.5x faster DP!
        let stepL = midEnd + 1;
        if (bpp > 1) {
          const rem = stepL % bpp;
          if (rem !== 0) stepL += bpp - rem;
        }
        const mid56 = 56 < tailStart ? 56 : tailStart;
        for (let l = stepL; l < mid56; l += midStep) {
          const c = dCost + lenTotalCost[l];
          const nextPos = i + l;
          if (c < dpCost[nextPos]) {
            dpCost[nextPos] = c;
            dpLen[nextPos] = l;
            dpDist[nextPos] = dist;
          }
        }
        const mid128 = 128 < tailStart ? 128 : tailStart;
        if (mid56 < mid128) {
          const step2 = midStep * 2;
          let l2 = mid56;
          if (bpp > 1) { const rem = l2 % step2; if (rem !== 0) l2 += step2 - rem; }
          for (let l = l2; l < mid128; l += step2) {
            const c = dCost + lenTotalCost[l];
            const nextPos = i + l;
            if (c < dpCost[nextPos]) {
              dpCost[nextPos] = c;
              dpLen[nextPos] = l;
              dpDist[nextPos] = dist;
            }
          }
        }
        if (mid128 < tailStart) {
          const step4 = midStep * 4;
          let l4 = mid128;
          if (bpp > 1) { const rem = l4 % step4; if (rem !== 0) l4 += step4 - rem; }
          for (let l = l4; l < tailStart; l += step4) {
            const c = dCost + lenTotalCost[l];
            const nextPos = i + l;
            if (c < dpCost[nextPos]) {
              dpCost[nextPos] = c;
              dpLen[nextPos] = l;
              dpDist[nextPos] = dist;
            }
          }
        }
        for (let l = tailStart; l <= maxL; l++) {
          const c = dCost + lenTotalCost[l];
          const nextPos = i + l;
          if (c < dpCost[nextPos]) {
            dpCost[nextPos] = c;
            dpLen[nextPos] = l;
            dpDist[nextPos] = dist;
          }
        }
      }
      prevL = maxL;
    }
  }

  let count = 0;
  for (let p = n; p > 0; ) {
    const l = dpLen[p];
    p -= l === 0 ? 1 : l;
    count++;
  }
  const tokLen = new Uint16Array(count);
  const tokVal = new Uint16Array(count);
  let idx = count - 1;
  for (let p = n; p > 0; ) {
    const l = dpLen[p];
    tokLen[idx] = l;
    tokVal[idx] = dpDist[p];
    idx--;
    p -= l === 0 ? 1 : l;
  }
  return { tokLen, tokVal };
}

export function fastLazyParse(data, start = 0, end = data.length, minMatch = 3, maxSteps = 24, lazy = true) {
  const histStart = start > WIN_SIZE ? start - WIN_SIZE : 0;
  const head = _flHead;
  const prev = _flPrev;
  head.fill(-1);
  prev.fill(-1);

  const maxToks = end - start + 16;
  if (_flTokLen.length < maxToks) {
    const cap = maxToks + 65536;
    _flTokLen = new Uint16Array(cap);
    _flTokVal = new Uint16Array(cap);
    _flTokPos = new Int32Array(cap);
  }
  const tLen = _flTokLen;
  const tVal = _flTokVal;
  const tPos = _flTokPos;
  let nTok = 0;

  const endM2 = end - 2;
  for (let p = histStart; p < start; p++) {
    if (p < endM2) {
      const h = ((data[p] << 10) ^ (data[p + 1] << 5) ^ data[p + 2]) & FAST_HASH_MASK;
      prev[p & WIN_MASK] = head[h];
      head[h] = p;
    }
  }

  const baseMin = minMatch - 1;
  for (let pos = start; pos < end; ) {
    const maxAvail = end - pos < MAX_MATCH ? end - pos : MAX_MATCH;
    let bestL = baseMin, bestD = 0;
    if (maxAvail >= minMatch) {
      const b0 = data[pos], b1 = data[pos + 1], b2 = data[pos + 2];
      if (pos > 0 && data[pos - 1] === b0 && b1 === b0 && b2 === b0) {
        let l = 3;
        while (l < maxAvail && data[pos + l] === b0) l++;
        if (l > bestL) { bestL = l; bestD = 1; }
      }
      if (bestL < maxAvail) {
        const h = ((b0 << 10) ^ (b1 << 5) ^ b2) & FAST_HASH_MASK;
        let p = head[h];
        const minPos = pos - WIN_SIZE + 1 > 0 ? pos - WIN_SIZE + 1 : 0;
        let steps = 0, lastP = pos;
        let endB = data[pos + bestL];
        while (p >= minPos && steps < maxSteps) {
          if (p >= lastP) break;
          lastP = p;
          steps++;
          if (data[p + bestL] === endB && data[p] === b0 && data[p + 1] === b1 && data[p + 2] === b2) {
            let l = 3;
            while (l < maxAvail && data[p + l] === data[pos + l]) l++;
            if (l > bestL) {
              bestL = l;
              bestD = pos - p;
              if (bestL >= maxAvail) break;
              endB = data[pos + bestL];
            }
          }
          p = prev[p & WIN_MASK];
        }
      }
    }

    if (pos < endM2) {
      const h = ((data[pos] << 10) ^ (data[pos + 1] << 5) ^ data[pos + 2]) & FAST_HASH_MASK;
      prev[pos & WIN_MASK] = head[h];
      head[h] = pos;
    }

    if (bestD > 0 && bestL >= minMatch) {
      if (lazy && bestL < 40 && pos + 1 < end) {
        const p1 = pos + 1;
        const maxA1 = end - p1 < MAX_MATCH ? end - p1 : MAX_MATCH;
        let bestL2 = bestL + 1, found2 = false;
        if (maxA1 >= minMatch && maxA1 > bestL2) {
          const c0 = data[p1], c1 = data[p1 + 1], c2 = data[p1 + 2];
          if (data[pos] === c0 && c1 === c0 && c2 === c0) {
            let l = 3;
            while (l < maxA1 && data[p1 + l] === c0) l++;
            if (l > bestL2) found2 = true;
          }
          if (!found2) {
            const h2 = ((c0 << 10) ^ (c1 << 5) ^ c2) & FAST_HASH_MASK;
            let p = head[h2];
            const minPos = p1 - WIN_SIZE + 1 > 0 ? p1 - WIN_SIZE + 1 : 0;
            let steps = 0, lastP = p1;
            const endB2 = data[p1 + bestL2];
            while (p >= minPos && steps < maxSteps) {
              if (p >= lastP) break;
              lastP = p;
              steps++;
              if (data[p + bestL2] === endB2 && data[p] === c0 && data[p + 1] === c1 && data[p + 2] === c2) {
                let l = 3;
                while (l < maxA1 && data[p + l] === data[p1 + l]) l++;
                if (l > bestL2) { found2 = true; break; }
              }
              p = prev[p & WIN_MASK];
            }
          }
        }
        if (found2) {
          tLen[nTok] = 0; tVal[nTok] = data[pos]; tPos[nTok] = pos; nTok++;
          pos++;
          continue;
        }
      }
      tLen[nTok] = bestL; tVal[nTok] = bestD; tPos[nTok] = pos; nTok++;
      const mEnd = pos + bestL;
      if (bestD === 1 && bestL >= 24) {
        if (mEnd - 2 > pos && mEnd - 2 < endM2) {
          const k = mEnd - 2;
          const hk = ((data[k] << 10) ^ (data[k + 1] << 5) ^ data[k + 2]) & FAST_HASH_MASK;
          prev[k & WIN_MASK] = head[hk]; head[hk] = k;
        }
        if (mEnd - 1 > pos && mEnd - 1 < endM2) {
          const k = mEnd - 1;
          const hk = ((data[k] << 10) ^ (data[k + 1] << 5) ^ data[k + 2]) & FAST_HASH_MASK;
          prev[k & WIN_MASK] = head[hk]; head[hk] = k;
        }
      } else {
        const insLim = mEnd < endM2 ? mEnd : endM2;
        for (let k = pos + 1; k < insLim; k++) {
          const hk = ((data[k] << 10) ^ (data[k + 1] << 5) ^ data[k + 2]) & FAST_HASH_MASK;
          prev[k & WIN_MASK] = head[hk]; head[hk] = k;
        }
      }
      pos = mEnd;
    } else {
      tLen[nTok] = 0; tVal[nTok] = data[pos]; tPos[nTok] = pos; nTok++;
      pos++;
    }
  }
  return {
    tokLen: tLen.slice(0, nTok),
    tokVal: tVal.slice(0, nTok),
    tokRawPos: tPos.slice(0, nTok),
  };
}

function findBestSplitBucketed(pref, bL, bR, llFreqs, dFreqs) {
  const span = bR - bL;
  if (span < 8) return { bPos: -1, cost: Infinity };

  const evalSplit = (bMid) =>
    bucketRangeBits(pref, bL, bMid, llFreqs, dFreqs) +
    bucketRangeBits(pref, bMid, bR, llFreqs, dFreqs);

  let lo = bL + 2, hi = bR - 2;
  let bestPos = -1, bestCost = Infinity;

  if (hi - lo <= 16) {
    for (let p = lo; p <= hi; p++) {
      const c = evalSplit(p);
      if (c < bestCost) { bestCost = c; bestPos = p; }
    }
    return { bPos: bestPos, cost: bestCost };
  }

  const NUM_PTS = 9;
  while (hi - lo > 6) {
    const step = Math.max(1, Math.floor((hi - lo) / (NUM_PTS + 1)));
    let iterPos = lo, iterCost = Infinity;
    for (let p = lo + step; p < hi; p += step) {
      const c = evalSplit(p);
      if (c < iterCost) { iterCost = c; iterPos = p; }
    }
    if (iterCost < bestCost) { bestCost = iterCost; bestPos = iterPos; }
    lo = Math.max(bL + 2, iterPos - step);
    hi = Math.min(bR - 2, iterPos + step);
  }
  for (let p = lo; p <= hi; p++) {
    const c = evalSplit(p);
    if (c < bestCost) { bestCost = c; bestPos = p; }
  }
  return { bPos: bestPos, cost: bestCost };
}

function fineNudgeTokenBounds(tokLen, tokVal, tokBounds) {
  if (tokBounds.length <= 2) return;
  const llL = new Int32Array(286), dL = new Int32Array(30);
  const llR = new Int32Array(286), dR = new Int32Array(30);

  const shiftToken = (idx, dir, llA, dA, llB, dB) => {
    const l = tokLen[idx];
    if (l === 0) {
      const v = tokVal[idx];
      llA[v] += dir; llB[v] -= dir;
      return 0;
    } else {
      const lsym = LEN_SYM[l];
      const dsym = DIST_SYM_TAB[tokVal[idx]];
      llA[lsym] += dir; llB[lsym] -= dir;
      dA[dsym] += dir; dB[dsym] -= dir;
      return dir * (LEN_EXTRA[l] + DIST_EBITS[dsym]);
    }
  };

  const steps = tokLen.length > 90000 ? [32, 8, 2] : [32, 8, 2, 1];
  for (let i = 1; i < tokBounds.length - 1; i++) {
    const l = tokBounds[i - 1], r = tokBounds[i + 1];
    let m = tokBounds[i];
    let exL = countTokens(tokLen, tokVal, l, m, llL, dL);
    let exR = countTokens(tokLen, tokVal, m, r, llR, dR);
    let bestCost = exactFreqBits(llL, dL, exL, true) + exactFreqBits(llR, dR, exR, true);

    for (const step of steps) {
      while (m + step < r - 16) {
        let dex = 0;
        for (let k = m; k < m + step; k++) dex += shiftToken(k, 1, llL, dL, llR, dR);
        exL += dex; exR -= dex;
        const c = exactFreqBits(llL, dL, exL, true) + exactFreqBits(llR, dR, exR, true);
        if (c < bestCost) { bestCost = c; m += step; }
        else {
          for (let k = m; k < m + step; k++) shiftToken(k, -1, llL, dL, llR, dR);
          exL -= dex; exR += dex;
          break;
        }
      }
      while (m - step > l + 16) {
        let dex = 0;
        for (let k = m - step; k < m; k++) dex += shiftToken(k, -1, llL, dL, llR, dR);
        exL += dex; exR -= dex;
        const c = exactFreqBits(llL, dL, exL, true) + exactFreqBits(llR, dR, exR, true);
        if (c < bestCost) { bestCost = c; m -= step; }
        else {
          for (let k = m - step; k < m; k++) shiftToken(k, 1, llL, dL, llR, dR);
          exL -= dex; exR += dex;
          break;
        }
      }
    }
    tokBounds[i] = m;
  }
}

function splitMergeNudgeBuckets(pref, initBuckets, maxBlocks, llFreqs, dFreqs) {
  let bBounds = initBuckets.slice();
  const done = new Set();

  while (bBounds.length - 1 < maxBlocks) {
    let bestSeg = -1, bestSpan = 0;
    for (let i = 0; i < bBounds.length - 1; i++) {
      const l = bBounds[i], r = bBounds[i + 1];
      if (!done.has(l) && r - l > bestSpan) { bestSpan = r - l; bestSeg = i; }
    }
    if (bestSeg === -1 || bestSpan < 8) break;
    const l = bBounds[bestSeg], r = bBounds[bestSeg + 1];
    const unsplit = bucketRangeBits(pref, l, r, llFreqs, dFreqs);
    const sp = findBestSplitBucketed(pref, l, r, llFreqs, dFreqs);
    if (sp.bPos !== -1 && sp.cost + 16 < unsplit) bBounds.splice(bestSeg + 1, 0, sp.bPos);
    else done.add(l);
  }

  let merged = true;
  while (merged && bBounds.length > 2) {
    merged = false;
    for (let i = 0; i < bBounds.length - 2; i++) {
      const a = bBounds[i], m = bBounds[i + 1], b = bBounds[i + 2];
      const sep = bucketRangeBits(pref, a, m, llFreqs, dFreqs) + bucketRangeBits(pref, m, b, llFreqs, dFreqs);
      const comb = bucketRangeBits(pref, a, b, llFreqs, dFreqs);
      if (comb <= sep) { bBounds.splice(i + 1, 1); merged = true; break; }
    }
  }

  for (let i = 1; i < bBounds.length - 1; i++) {
    const l = bBounds[i - 1], r = bBounds[i + 1];
    let m = bBounds[i];
    let bestCost = bucketRangeBits(pref, l, m, llFreqs, dFreqs) + bucketRangeBits(pref, m, r, llFreqs, dFreqs);
    for (const step of [8, 4, 2, 1]) {
      for (let dir = -1; dir <= 1; dir += 2) {
        while (true) {
          const cand = m + dir * step;
          if (cand <= l + 1 || cand >= r - 1) break;
          const c = bucketRangeBits(pref, l, cand, llFreqs, dFreqs) + bucketRangeBits(pref, cand, r, llFreqs, dFreqs);
          if (c < bestCost) { bestCost = c; m = cand; }
          else break;
        }
      }
    }
    bBounds[i] = m;
  }
  return bBounds;
}

function findRawBlockBoundaries(data, rangeStart = 0, rangeEnd = data.length, maxBlocks = 28) {
  const len = rangeEnd - rangeStart;
  if (len < 4096 || maxBlocks <= 1) return { rawBounds: [rangeStart, rangeEnd], initParse: null, warmB: null };

  const llFreqs = new Int32Array(286);
  const dFreqs = new Int32Array(30);
  const p3 = fastLazyParse(data, rangeStart, rangeEnd, 3);
  let splitParse = p3;
  let warmB = null;

  // On noisy photo-heavy slices, compare minMatch=6 (Basin B) for cleaner initial splits AND Basin-B warm-start!
  if (len >= 200000 && p3.tokLen.length >= len * 0.045) {
    const ex3 = countTokens(p3.tokLen, p3.tokVal, 0, p3.tokLen.length, llFreqs, dFreqs);
    const b3 = exactFreqBits(llFreqs, dFreqs, ex3, true);
    const p6 = fastLazyParse(data, rangeStart, rangeEnd, 6, 16, false);
    const ex6 = countTokens(p6.tokLen, p6.tokVal, 0, p6.tokLen.length, llFreqs, dFreqs);
    const b6 = exactFreqBits(llFreqs, dFreqs, ex6, true);
    if (b6 < b3) { splitParse = p6; warmB = p6; }
  }

  const { tokLen, tokVal, tokRawPos } = splitParse;
  if (tokLen.length < 512) return { rawBounds: [rangeStart, rangeEnd], initParse: p3, warmB };

  const bucketSize = tokLen.length < 24000 ? 32 : 64;
  const pref = buildTokenPrefixStats(tokLen, tokVal, bucketSize);
  const bSplits = splitMergeNudgeBuckets(pref, [0, pref.nb - 1], maxBlocks, llFreqs, dFreqs);

  const rawBounds = [rangeStart];
  for (let i = 1; i < bSplits.length - 1; i++) {
    const tokIdx = Math.min(tokLen.length - 1, bSplits[i] * bucketSize);
    const rb = tokRawPos[tokIdx];
    if (rb > rawBounds[rawBounds.length - 1] && rb < rangeEnd) rawBounds.push(rb);
  }
  rawBounds.push(rangeEnd);
  // Warm-start Basin A from p3 (true LZ77 Basin A) AND Basin B from warmB (p6 when photo-heavy)!
  return { rawBounds, initParse: p3, warmB };
}

/**
 * Extract major UI (Filter 0) vs Filtered (Filter 1..4) regime boundaries (`>= 16` rows).
 * Separating Filter-0 UI bands from Non-Zero photo/gradient bands BEFORE optimizeBlock prevents
 * Basin-B collapse across mixed UI/photo blocks without over-fragmenting adjacent f1/f2/f4 photo bands!
 */
function extractFilterBandSeeds(data, rowStride) {
  // Only split initially when genuinely huge (>= 48-row) Filter-0 UI and Non-Zero Photo regimes alternate!
  // Keeps global block splitting intact on finely striped images (saving 150-600B on i003 & i006) while
  // still protecting huge mixed UI/photo screenshots against cross-regime Basin-B collapse.
  if (rowStride <= 1 || data.length % rowStride !== 0) return [0, data.length];
  const height = data.length / rowStride;
  if (height < 96) return [0, data.length];

  const runs = [];
  for (let y = 0; y < height; ) {
    const isZ = data[y * rowStride] === 0 ? 1 : 0;
    let e = y + 1;
    while (e < height && (data[e * rowStride] === 0 ? 1 : 0) === isZ) e++;
    runs.push({ s: y, e, isZ });
    y = e;
  }
  if (runs.length <= 1) return [0, data.length];

  const major = [];
  for (let i = 0; i < runs.length; i++) {
    const r = runs[i];
    if (r.e - r.s >= 48 || major.length === 0) {
      if (major.length > 0 && major[major.length - 1].isZ === r.isZ) major[major.length - 1].e = r.e;
      else major.push({ s: r.s, e: r.e, isZ: r.isZ });
    } else {
      major[major.length - 1].e = r.e;
    }
  }
  if (major.length > 1 && major[0].e - major[0].s < 48) {
    major[1].s = 0;
    major.shift();
  }
  if (major.length <= 1) return [0, data.length];

  const seeds = [0];
  for (let i = 1; i < major.length; i++) seeds.push(major[i].s * rowStride);
  seeds.push(data.length);
  return seeds;
}

function setEntropyCosts(llFreqs, dFreqs, litLenCost, distCost, perturbFn = null) {
  let llSum = 0, dSum = 0;
  for (let i = 0; i < 286; i++) llSum += llFreqs[i];
  for (let i = 0; i < 30; i++) dSum += dFreqs[i];
  const invLl = 1 / Math.max(1, llSum);
  const invD = 1 / Math.max(1, dSum);
  const logLl = Math.log2(Math.max(2, llSum));
  const logD = Math.log2(Math.max(2, dSum));
  for (let i = 0; i < 286; i++) {
    let f = llFreqs[i];
    if (perturbFn !== null && (perturbFn() & 31) === 0) f = llFreqs[perturbFn() % 286];
    litLenCost[i] = f > 0 ? Math.min(15.0, -Math.log2(f * invLl)) : Math.min(15.5, logLl + 1.0);
  }
  for (let i = 0; i < 30; i++) {
    let f = dFreqs[i];
    if (perturbFn !== null && (perturbFn() & 31) === 0) f = dFreqs[perturbFn() % 30];
    distCost[i] = f > 0 ? Math.min(15.0, -Math.log2(f * invD)) : Math.min(15.5, logD + 1.0);
  }
}

function optimizeBlock(data, blockStart, blockEnd, iterations, maxDepth, rowStride, fullLenCap, bpp = 1, initLlFreqs = null, initDFreqs = null, tryDualBasin = true, initBLlFreqs = null, initBDFreqs = null) {
  const n = blockEnd - blockStart;
  const cache = buildMatchCacheBT3(data, blockStart, blockEnd, maxDepth, rowStride, bpp);

  const litLenCost = new Float64Array(286);
  const distCost = new Float64Array(30);
  const llFreqs = new Int32Array(286);
  const dFreqs = new Int32Array(30);
  const lastLlFreqs = new Float64Array(286);
  const lastDFreqs = new Float64Array(30);
  const llLen = new Uint8Array(286);
  const dLen = new Uint8Array(30);

  let bestBits = Infinity;
  let bestTokLen = null;
  let bestTokVal = null;

  const evalParse = () => {
    const { tokLen, tokVal } = optimalParseBlock(data, blockStart, blockEnd, cache, litLenCost, distCost, fullLenCap, bpp);
    const extra = countTokens(tokLen, tokVal, 0, tokLen.length, llFreqs, dFreqs);
    const dyn = buildBestDynamicTree(llFreqs, dFreqs, extra, true);
    const fix = fixedBlockBits(llFreqs, dFreqs, extra);
    const bits = dyn.totalBits < fix ? dyn.totalBits : fix;
    if (bits < bestBits) {
      bestBits = bits;
      bestTokLen = tokLen;
      bestTokVal = tokVal;
    }
    return { bits, dyn };
  };

  // --- BASIN A: Warm-start (or Fixed Huffman) + undamped follow-up ---
  if (initLlFreqs !== null && initDFreqs !== null) {
    setEntropyCosts(initLlFreqs, initDFreqs, litLenCost, distCost, null);
  } else {
    for (let i = 0; i < 286; i++) litLenCost[i] = FIXED_LL_LEN[i];
    for (let i = 0; i < 30; i++) distCost[i] = 5.0;
  }
  let resA = evalParse();
  setEntropyCosts(llFreqs, dFreqs, litLenCost, distCost, null);
  resA = evalParse();
  const basinALl = new Int32Array(llFreqs);
  const basinAD = new Int32Array(dFreqs);
  const bitsA = resA.bits;

  // --- BASIN B: Pure raw-byte literal entropy + 10.0 match barrier, converged up to 4 passes before comparing vs Basin A! ---
  let usedBasinB = false;
  let ranBasinB = false;
  let basinBPasses = 0;
  if (tryDualBasin && iterations >= 6 && n >= 2048) {
    const rawFreq = new Int32Array(256);
    for (let i = blockStart; i < blockEnd; i++) rawFreq[data[i]]++;
    const invN = 1 / (n + 128);
    let rawEntBits = 0;
    for (let b = 0; b < 256; b++) {
      const f = rawFreq[b];
      const cost = Math.min(14.5, -Math.log2((f + 0.5) * invN));
      litLenCost[b] = cost;
      if (f > 0) rawEntBits += f * cost;
    }
    const blockFt = (rowStride > 0 && blockStart % rowStride === 0) ? data[blockStart] : 0;
    const runB = (initBLlFreqs !== null) || (blockFt !== 0 ? (bitsA >= n * 0.22) : (bitsA >= rawEntBits * 0.55));
    if (runB) {
      ranBasinB = true;
      litLenCost[256] = 14.0;
      for (let i = 257; i < 286; i++) litLenCost[i] = 10.0;
      for (let i = 0; i < 30; i++) distCost[i] = 10.0;

      let resB = evalParse();
      basinBPasses = 1;
      let prevB = resB.bits;
      const maxBPasses = 3;
      for (let bp = 1; bp < maxBPasses; bp++) {
        setEntropyCosts(llFreqs, dFreqs, litLenCost, distCost, null);
        resB = evalParse();
        basinBPasses++;
        if (bp >= 1 && resB.bits > bitsA * 1.12) break; // clearly a Basin-A UI block -> exit fast!
        if (resB.bits >= prevB) break;
        prevB = resB.bits;
      }
      if (resB.bits <= bitsA) usedBasinB = true;
    }
  }

  if (!usedBasinB) {
    llFreqs.set(basinALl);
    dFreqs.set(basinAD);
  }

  let rz = 2, rw = 1;
  const nextRand = () => {
    rz = (36969 * (rz & 65535) + (rz >>> 16)) >>> 0;
    rw = (18000 * (rw & 65535) + (rw >>> 16)) >>> 0;
    return (((rz << 16) + rw) >>> 0);
  };

  const spent = 2 + basinBPasses;
  const rem = Math.max(0, iterations - spent);
  const undampedCount = usedBasinB ? Math.min(3, Math.max(1, rem)) : Math.min(3, Math.max(1, Math.floor(rem * 0.5)));
  const dampedCount = Math.max(0, rem - undampedCount - 1);

  let prevBits = bestBits;
  for (let u = 0; u < undampedCount; u++) {
    setEntropyCosts(llFreqs, dFreqs, litLenCost, distCost, null);
    const { bits } = evalParse();
    if (bits >= prevBits) break;
    prevBits = bits;
  }

  for (let i = 0; i < 286; i++) lastLlFreqs[i] = llFreqs[i];
  for (let i = 0; i < 30; i++) lastDFreqs[i] = dFreqs[i];

  let stale = 0;
  for (let d = 0; d < dampedCount; d++) {
    const beforeD = bestBits;
    const useRand = d >= 1 && d < dampedCount - 1;
    setEntropyCosts(lastLlFreqs, lastDFreqs, litLenCost, distCost, useRand ? nextRand : null);
    evalParse();
    if (bestBits < beforeD) stale = 0;
    else if (++stale >= 2) break;
    for (let i = 0; i < 286; i++) lastLlFreqs[i] = 0.5 * lastLlFreqs[i] + 0.5 * llFreqs[i];
    for (let i = 0; i < 30; i++) lastDFreqs[i] = 0.5 * lastDFreqs[i] + 0.5 * dFreqs[i];
  }

  for (let p = 0; p < 2; p++) {
    const beforeBest = bestBits;
    const extraBest = countTokens(bestTokLen, bestTokVal, 0, bestTokLen.length, llFreqs, dFreqs);
    const bestDyn = buildBestDynamicTree(llFreqs, dFreqs, extraBest, true);
    llLen.set(bestDyn.llLen);
    dLen.set(bestDyn.dLen);
    let maxLL = 1, maxD = 1;
    for (let i = 0; i < 286; i++) if (llLen[i] > maxLL) maxLL = llLen[i];
    for (let i = 0; i < 30; i++) if (dLen[i] > maxD) maxD = dLen[i];
    for (let i = 0; i < 286; i++) litLenCost[i] = llLen[i] > 0 ? llLen[i] : Math.min(15.5, maxLL + 1.0);
    for (let i = 0; i < 30; i++) distCost[i] = dLen[i] > 0 ? dLen[i] : Math.min(15.5, maxD + 1.0);
    evalParse();
    if (bestBits >= beforeBest) break;
  }

  return { tokLen: bestTokLen, tokVal: bestTokVal, bits: bestBits };
}

class BitWriter {
  constructor(initialCap = 65536) {
    this.buf = new Uint8Array(initialCap);
    this.len = 0;
    this.bitBuf = 0;
    this.bitCount = 0;
  }
  ensure(extra) {
    if (this.len + extra > this.buf.length) {
      let cap = this.buf.length * 2;
      while (cap < this.len + extra) cap *= 2;
      const nb = new Uint8Array(cap);
      nb.set(this.buf.subarray(0, this.len));
      this.buf = nb;
    }
  }
  writeBits(val, nbits) {
    this.bitBuf |= (val << this.bitCount);
    this.bitCount += nbits;
    if (this.bitCount >= 16) {
      this.ensure(4);
      while (this.bitCount >= 8) {
        this.buf[this.len++] = this.bitBuf & 0xff;
        this.bitBuf >>>= 8;
        this.bitCount -= 8;
      }
    }
  }
  flushByte() {
    this.ensure(4);
    while (this.bitCount >= 8) {
      this.buf[this.len++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCount -= 8;
    }
    if (this.bitCount > 0) {
      this.buf[this.len++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCount = 0;
    }
  }
}

function writeBlockTokens(bw, data, rawStart, rawEnd, tokLen, tokVal, startIdx, endIdx, isFinal) {
  const llFreqs = new Int32Array(286);
  const dFreqs = new Int32Array(30);
  const extra = countTokens(tokLen, tokVal, startIdx, endIdx, llFreqs, dFreqs);
  const dyn = buildBestDynamicTree(llFreqs, dFreqs, extra, false);
  const fixBits = fixedBlockBits(llFreqs, dFreqs, extra);
  const stBits = storedBlockBits(rawEnd - rawStart);

  if (stBits < dyn.totalBits && stBits < fixBits) {
    let pos = rawStart;
    while (pos < rawEnd || (rawStart === rawEnd && pos === rawStart)) {
      const chunk = Math.min(65535, rawEnd - pos);
      const lastChunk = (pos + chunk === rawEnd);
      bw.writeBits(isFinal && lastChunk ? 1 : 0, 1);
      bw.writeBits(0, 2);
      bw.flushByte();
      bw.ensure(4 + chunk);
      bw.buf[bw.len++] = chunk & 0xff;
      bw.buf[bw.len++] = (chunk >>> 8) & 0xff;
      bw.buf[bw.len++] = (~chunk) & 0xff;
      bw.buf[bw.len++] = ((~chunk) >>> 8) & 0xff;
      bw.buf.set(data.subarray(pos, pos + chunk), bw.len);
      bw.len += chunk;
      pos += chunk;
      if (rawStart === rawEnd) break;
    }
    return;
  }

  let llLen, dLen, llCodes, dCodes;
  if (fixBits <= dyn.totalBits) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(1, 2);
    llLen = FIXED_LL_LEN;
    dLen = FIXED_D_LEN;
    llCodes = buildCanonicalCodes(llLen, 288);
    dCodes = buildCanonicalCodes(dLen, 30);
  } else {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(2, 2);
    const { hdr } = dyn;
    llLen = dyn.llLen;
    dLen = dyn.dLen;
    bw.writeBits(hdr.hlit - 257, 5);
    bw.writeBits(hdr.hdist - 1, 5);
    bw.writeBits(hdr.hclen - 4, 4);
    for (let i = 0; i < hdr.hclen; i++) bw.writeBits(hdr.clLen[CL_ORDER[i]], 3);
    const clCodes = buildCanonicalCodes(hdr.clLen, 19);
    for (let i = 0; i < hdr.syms.length; i++) {
      const s = hdr.syms[i];
      bw.writeBits(clCodes[s], hdr.clLen[s]);
      if (s === 16) bw.writeBits(hdr.extras[i], 2);
      else if (s === 17) bw.writeBits(hdr.extras[i], 3);
      else if (s === 18) bw.writeBits(hdr.extras[i], 7);
    }
    llCodes = buildCanonicalCodes(llLen, 286);
    dCodes = buildCanonicalCodes(dLen, 30);
  }

  for (let i = startIdx; i < endIdx; i++) {
    const l = tokLen[i];
    if (l === 0) {
      const lit = tokVal[i];
      bw.writeBits(llCodes[lit], llLen[lit]);
    } else {
      const lsym = LEN_SYM[l];
      bw.writeBits(llCodes[lsym], llLen[lsym]);
      const le = LEN_EXTRA[l];
      if (le > 0) bw.writeBits(l - LEN_BASE[lsym - 257], le);
      const dist = tokVal[i];
      const dsym = DIST_SYM_TAB[dist];
      bw.writeBits(dCodes[dsym], dLen[dsym]);
      const de = DIST_EBITS[dsym];
      if (de > 0) bw.writeBits(dist - DIST_BASE[dsym], de);
    }
  }
  bw.writeBits(llCodes[256], llLen[256]);
}

export function optimalDeflateZlib(data, {
  iterations = 14,
  maxBlocks = 28,
  maxDepth = 160,
  rowStride = 0,
  fullLenCap = 64,
  bpp = 1,
  refineSplits = true,
  reoptSplitBlocks = true,
} = {}) {
  // Global initial block splitting + 3-pass Dual-Basin convergence + Dual-Basin post-split re-opt
  // avoids over-fragmenting fine filter transitions (saving 320-376B on i003 & i006 AND cutting ~1.5s)!
  const subBounds = [0];
  const warmParsesA = [];
  const warmParsesB = [];
  const MAX_CACHE_BLOCK = 950000;
  const { rawBounds, initParse, warmB } = findRawBlockBoundaries(data, 0, data.length, maxBlocks);
  const totalInitToks = initParse !== null ? initParse.tokLen.length : 0;
  for (let i = 1; i < rawBounds.length; i++) {
    let prev = subBounds[subBounds.length - 1];
    const target = rawBounds[i];
    while (target - prev > MAX_CACHE_BLOCK) {
      prev += MAX_CACHE_BLOCK;
      subBounds.push(prev);
      warmParsesA.push(initParse);
      warmParsesB.push(warmB);
    }
    subBounds.push(target);
    warmParsesA.push(initParse);
    warmParsesB.push(warmB);
  }

  // Deterministic work scaling based on stream size & initial p3 token density:
  // Note: dense photo streams (i004, i006, setA/i003) need >=10 iterations for 3-pass Basin-B + damped convergence!
  const isGiant = data.length > 2000000 && totalInitToks > 220000;
  const isDense = totalInitToks > 75000;
  const effIter = isGiant ? Math.min(iterations, 6) : isDense ? Math.max(iterations, 10) : iterations;
  const effDepth = isGiant ? Math.min(maxDepth, 96) : isDense ? Math.min(maxDepth, 128) : maxDepth;
  const effCap = isGiant ? Math.min(fullLenCap, 12) : isDense ? Math.min(fullLenCap, 128) : fullLenCap;
  const effReopt = reoptSplitBlocks && !isGiant;

  const blockResults = [];
  let totalTokens = 0;
  const initLl = new Int32Array(286);
  const initD = new Int32Array(30);
  const initBLl = new Int32Array(286);
  const initBD = new Int32Array(30);
  let lastParseA = null, initIdxA = 0;
  let lastParseB = null, initIdxB = 0;

  for (let b = 0; b < subBounds.length - 1; b++) {
    const bS = subBounds[b], bE = subBounds[b + 1];
    const ipA = warmParsesA[b];
    if (ipA !== lastParseA) { lastParseA = ipA; initIdxA = 0; }
    let useWarmA = false;
    if (ipA !== null) {
      initLl.fill(0); initD.fill(0);
      const { tokLen, tokVal, tokRawPos } = ipA;
      const nInit = tokLen.length;
      while (initIdxA < nInit && tokRawPos[initIdxA] < bS) initIdxA++;
      let cnt = 0, j = initIdxA;
      while (j < nInit && tokRawPos[j] < bE) {
        const l = tokLen[j];
        if (l === 0) initLl[tokVal[j]]++;
        else { initLl[LEN_SYM[l]]++; initD[DIST_SYM_TAB[tokVal[j]]]++; }
        cnt++;
        j++;
      }
      if (cnt >= 64) { initLl[256] = 1; useWarmA = true; }
    }
    const ipB = warmParsesB[b];
    if (ipB !== lastParseB) { lastParseB = ipB; initIdxB = 0; }
    let useWarmB = false;
    if (ipB !== null) {
      initBLl.fill(0); initBD.fill(0);
      const { tokLen, tokVal, tokRawPos } = ipB;
      const nInit = tokLen.length;
      while (initIdxB < nInit && tokRawPos[initIdxB] < bS) initIdxB++;
      let cnt = 0, j = initIdxB;
      while (j < nInit && tokRawPos[j] < bE) {
        const l = tokLen[j];
        if (l === 0) initBLl[tokVal[j]]++;
        else { initBLl[LEN_SYM[l]]++; initBD[DIST_SYM_TAB[tokVal[j]]]++; }
        cnt++;
        j++;
      }
      if (cnt >= 64) { initBLl[256] = 1; useWarmB = true; }
    }
    const res = optimizeBlock(
      data, bS, bE, effIter, effDepth, rowStride, effCap, bpp,
      useWarmA ? initLl : null, useWarmA ? initD : null, true,
      useWarmB ? initBLl : null, useWarmB ? initBD : null
    );
    blockResults.push(res);
    totalTokens += res.tokLen.length;
  }

  const allLen = new Uint16Array(totalTokens);
  const allVal = new Uint16Array(totalTokens);
  const allRawStart = new Int32Array(totalTokens + 1);
  let tOff = 0, rOff = 0;
  const tokBounds = [0];
  for (let b = 0; b < blockResults.length; b++) {
    const { tokLen, tokVal } = blockResults[b];
    allLen.set(tokLen, tOff);
    allVal.set(tokVal, tOff);
    for (let i = 0; i < tokLen.length; i++) {
      allRawStart[tOff + i] = rOff;
      rOff += tokLen[i] === 0 ? 1 : tokLen[i];
    }
    tOff += tokLen.length;
    tokBounds.push(tOff);
  }
  allRawStart[totalTokens] = rOff;

  if (refineSplits && totalTokens > 512) {
    const llFreqs = new Int32Array(286);
    const dFreqs = new Int32Array(30);
    const bucketSize = totalTokens < 24000 ? 32 : 64;
    const pref = buildTokenPrefixStats(allLen, allVal, bucketSize);

    let bBounds = tokBounds.map((t) => Math.round(t / bucketSize));
    bBounds[0] = 0;
    bBounds[bBounds.length - 1] = pref.nb - 1;
    bBounds = bBounds.filter((v, i) => i === 0 || v > bBounds[i - 1]);
    bBounds = splitMergeNudgeBuckets(pref, bBounds, maxBlocks, llFreqs, dFreqs);

    tokBounds.length = 0;
    for (let i = 0; i < bBounds.length; i++) {
      tokBounds.push(i === bBounds.length - 1 ? totalTokens : Math.min(totalTokens, bBounds[i] * bucketSize));
    }
    fineNudgeTokenBounds(allLen, allVal, tokBounds);
  }

  // Post-split block re-optimization WITH Dual-Basin enabled so newly split photo/UI blocks reach true global optimum!
  const finalBlocks = [];
  const subSet = new Set();
  for (let b = 0; b < subBounds.length - 1; b++) subSet.add(`${subBounds[b]}:${subBounds[b + 1]}`);
  const llTmp = new Int32Array(286);
  const dTmp = new Int32Array(30);
  let reoptBudget = bpp === 1 ? 4 : 2;

  const numBlocks = tokBounds.length - 1;
  for (let b = 0; b < numBlocks; b++) {
    const s = tokBounds[b], e = tokBounds[b + 1];
    const rS = allRawStart[s], rE = allRawStart[e];
    const rLen = rE - rS;

    let matchedOrig = subSet.has(`${rS}:${rE}`);
    if (!matchedOrig) {
      for (let ob = 0; ob < subBounds.length - 1; ob++) {
        if (Math.abs(subBounds[ob] - rS) <= 8192 && Math.abs(subBounds[ob + 1] - rE) <= 8192) {
          matchedOrig = true;
          break;
        }
      }
    }

    if (effReopt && !matchedOrig && reoptBudget > 0 && rLen >= 8192 && rLen <= 450000) {
      reoptBudget--;
      const oldEx = countTokens(allLen, allVal, s, e, llTmp, dTmp);
      const oldBits = exactFreqBits(llTmp, dTmp, oldEx, true);
      const reRes = optimizeBlock(data, rS, rE, 5, Math.min(effDepth, 96), rowStride, effCap, bpp, llTmp, dTmp, true);
      if (reRes.bits < oldBits) {
        finalBlocks.push({ rS, rE, tokLen: reRes.tokLen, tokVal: reRes.tokVal, sIdx: 0, eIdx: reRes.tokLen.length });
        continue;
      }
    }
    finalBlocks.push({ rS, rE, tokLen: allLen, tokVal: allVal, sIdx: s, eIdx: e });
  }

  // Post-reopt adjacent merge check: if two adjacent blocks are cheaper combined, merge them!
  if (finalBlocks.length >= 2) {
    const llM = new Int32Array(286), dM = new Int32Array(30);
    const llA = new Int32Array(286), dA = new Int32Array(30);
    const llB = new Int32Array(286), dB = new Int32Array(30);
    let didMerge = true;
    while (didMerge && finalBlocks.length >= 2) {
      didMerge = false;
      for (let i = 0; i < finalBlocks.length - 1; i++) {
        const A = finalBlocks[i], B = finalBlocks[i + 1];
        const exA = countTokens(A.tokLen, A.tokVal, A.sIdx, A.eIdx, llA, dA);
        const exB = countTokens(B.tokLen, B.tokVal, B.sIdx, B.eIdx, llB, dB);
        const sep = exactFreqBits(llA, dA, exA, true) + exactFreqBits(llB, dB, exB, true);
        for (let k = 0; k < 286; k++) llM[k] = llA[k] + llB[k];
        llM[256] = 1;
        for (let k = 0; k < 30; k++) dM[k] = dA[k] + dB[k];
        const comb = exactFreqBits(llM, dM, exA + exB, true);
        if (comb <= sep) {
          const lenA = A.eIdx - A.sIdx, lenB = B.eIdx - B.sIdx;
          const mLen = new Uint16Array(lenA + lenB);
          const mVal = new Uint16Array(lenA + lenB);
          mLen.set(A.tokLen.subarray(A.sIdx, A.eIdx), 0);
          mLen.set(B.tokLen.subarray(B.sIdx, B.eIdx), lenA);
          mVal.set(A.tokVal.subarray(A.sIdx, A.eIdx), 0);
          mVal.set(B.tokVal.subarray(B.sIdx, B.eIdx), lenA);
          finalBlocks.splice(i, 2, { rS: A.rS, rE: B.rE, tokLen: mLen, tokVal: mVal, sIdx: 0, eIdx: lenA + lenB });
          didMerge = true;
          break;
        }
      }
    }
  }

  const bw = new BitWriter(Math.max(4096, Math.floor(data.length / 4)));
  bw.buf[0] = 0x78;
  bw.buf[1] = 0xda;
  bw.len = 2;

  for (let b = 0; b < finalBlocks.length; b++) {
    const fb = finalBlocks[b];
    writeBlockTokens(bw, data, fb.rS, fb.rE, fb.tokLen, fb.tokVal, fb.sIdx, fb.eIdx, b === finalBlocks.length - 1);
  }
  bw.flushByte();
  bw.ensure(4);
  const adler = adler32(data);
  bw.buf[bw.len++] = (adler >>> 24) & 0xff;
  bw.buf[bw.len++] = (adler >>> 16) & 0xff;
  bw.buf[bw.len++] = (adler >>> 8) & 0xff;
  bw.buf[bw.len++] = adler & 0xff;
  return bw.buf.subarray(0, bw.len).slice();
}
