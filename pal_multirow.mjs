/**
 * Multi-Scanline Palette Encoders for Flat Screenshots (ct=3, K <= 96) — v19:
 *  1. Adaptive Hub-Anchored Overlapped-DB4:
 *     - Exact TSP horizontal pair ordering within each background hub (minimizes Sub jump entropy)
 *     - General Automatic Periodic Text-Band Detector (non-multiple-of-4 line pitch P in 9..18,
 *       blank-gap phase locking -> 4+4+3 strips align every text line to phase 0!)
 *     - Clean-strip (0-3col) pair ranking + Unseen-Front compact baseSlot (shrinks f0 block HLIT)
 *     - Late pre1 pair-switching (color-invariant glyphs from pixel 0) + Pass-2 strip revert
 *  2. Exact Zero-Miss Active-Line-Aligned Eulerian Paired-H2 (Delta=+1)
 *  3. Overlapped Order-3 De Bruijn Triple Trail (Euler-H3, Delta=+1 on 2 follower rows)
 */
import { deflateSync } from 'node:zlib';
import { applyFilterSeq } from './filter.mjs';

// Optimal cyclic binary De Bruijn sequence B(2,4): [0,0,0,0,1,1,0,1,0,0,1,0,1,1,1,1]
const DB4_SEQ = [0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1];
const DB4_LUT = new Int32Array(16);
for (let i = 0; i < 16; i++) {
  let b = 0;
  for (let d = 0; d < 4; d++) b = (b << 1) | DB4_SEQ[(i + d) & 15];
  DB4_LUT[b] = i;
}

function buildDerivedForm(baseForm, seq, samples, tag) {
  const n = seq.length;
  const plte = new Uint8Array(n * 3);
  const srcPlte = baseForm.plte;
  for (let i = 0; i < n; i++) {
    const c = seq[i];
    plte[i * 3] = srcPlte[c * 3];
    plte[i * 3 + 1] = srcPlte[c * 3 + 1];
    plte[i * 3 + 2] = srcPlte[c * 3 + 2];
  }
  let trns = null;
  if (baseForm.trns !== null) {
    const srcTrns = baseForm.trns;
    let lastNon255 = -1;
    const full = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const c = seq[i];
      const a = c < srcTrns.length ? srcTrns[c] : 255;
      full[i] = a;
      if (a !== 255) lastNon255 = i;
    }
    if (lastNon255 >= 0) trns = full.subarray(0, lastNon255 + 1);
  }
  return { colourType: 3, bpp: 1, plte, trns, samples, tag };
}

function chunkOverhead(f) {
  return (f.plte === null ? 0 : 12 + f.plte.length) + (f.trns === null ? 0 : 12 + f.trns.length);
}

/**
 * General automatic periodic text-band detector:
 * Detects dominant non-multiple-of-4 vertical line pitch P in [9..18], contiguous periodic band [bandS..bandE],
 * and exact line-start phase phi via minimum 3-row blank-gap energy inside [bandS..bandE].
 */
function detectPeriodicBand(pix, W, H) {
  const rowTr = new Float64Array(H);
  let sum = 0;
  for (let y = 0; y < H; y++) {
    let tr = 0;
    const r = y * W;
    for (let x = 1; x < W; x++) if (pix[r + x] !== pix[r + x - 1]) tr++;
    rowTr[y] = tr;
    sum += tr;
  }
  const mean = sum / H;
  let v = 0;
  for (let y = 0; y < H; y++) {
    const d = rowTr[y] - mean;
    v += d * d;
  }
  if (v < 1e4) return null;

  let bestP = 0;
  let bestC = 0;
  for (let p = 9; p <= 18; p++) {
    if (p % 4 === 0) continue;
    let cov = 0;
    for (let y = 0; y + p < H; y++) cov += (rowTr[y] - mean) * (rowTr[y + p] - mean);
    const c = cov / v;
    if (c > bestC) { bestC = c; bestP = p; }
  }
  if (bestP === 0 || bestC < 0.30) return null;

  const win = bestP * 3;
  const localOk = new Uint8Array(H);
  for (let y = 0; y + win + bestP <= H; y += 4) {
    let m1 = 0, m2 = 0;
    for (let d = 0; d < win; d++) { m1 += rowTr[y + d]; m2 += rowTr[y + d + bestP]; }
    m1 /= win;
    m2 /= win;
    let num = 0, d1 = 0, d2 = 0;
    for (let d = 0; d < win; d++) {
      const a = rowTr[y + d] - m1;
      const b = rowTr[y + d + bestP] - m2;
      num += a * b;
      d1 += a * a;
      d2 += b * b;
    }
    if (d1 > 500 && d2 > 500 && num / Math.sqrt(d1 * d2) >= 0.45) {
      for (let d = 0; d < win + bestP; d++) localOk[y + d] = 1;
    }
  }

  let bestS = -1, bestE = -1;
  for (let y = 0; y < H; ) {
    if (!localOk[y]) { y++; continue; }
    let e = y + 1;
    while (e < H && localOk[e]) e++;
    if (e - y > bestE - bestS) { bestS = y; bestE = e; }
    y = e;
  }
  if (bestE - bestS < bestP * 4) return null;

  // Compute P-bucket average rowTr across [bestS..bestE] and locate minimum 3-row blank gap!
  const bucket = new Float64Array(bestP);
  const bCnt = new Int32Array(bestP);
  for (let y = bestS; y < bestE; y++) {
    const r = y % bestP;
    bucket[r] += rowTr[y];
    bCnt[r]++;
  }
  for (let r = 0; r < bestP; r++) if (bCnt[r] > 0) bucket[r] /= bCnt[r];

  let minGap = Infinity;
  let minGapStart = 0;
  for (let r = 0; r < bestP; r++) {
    const g = bucket[r] + bucket[(r + 1) % bestP] + bucket[(r + 2) % bestP];
    if (g < minGap) { minGap = g; minGapStart = r; }
  }
  const phi = (minGapStart + 3) % bestP;
  const makeLineStart = (ph) => {
    const ls = new Uint8Array(H);
    const first = bestS + ((ph - (bestS % bestP) + bestP) % bestP);
    for (let y = first; y < bestE; y += bestP) ls[y] = 1;
    return ls;
  };
  return {
    P: bestP,
    bandS: bestS,
    bandE: bestE,
    phi,
    lineStart: makeLineStart(phi),
    lineStartAlt: makeLineStart((phi - 1 + bestP) % bestP),
  };
}

/** Exact bandwidth-minimizing TSP pair ordering within a background hub (<= 8 pairs: exact DFS ~1ms; > 8: greedy). */
function orderHubPairsTSP(pix, W, H, bg, list) {
  if (list.length <= 2) return list.slice().sort((a, b) => b.w - a.w);
  const n = list.length;
  const fgMap = new Int8Array(256).fill(-1);
  for (let i = 0; i < n; i++) fgMap[list[i].fg] = i;
  const adj = Array.from({ length: n }, () => new Int32Array(n));
  for (let y = 0; y < H; y += 2) {
    let last = -1;
    const r = y * W;
    for (let x = 0; x < W; x++) {
      const c = pix[r + x];
      if (c === bg) continue;
      const fi = fgMap[c];
      if (fi >= 0) {
        if (last >= 0 && last !== fi) { adj[last][fi]++; adj[fi][last]++; }
        last = fi;
      } else {
        last = -1;
      }
    }
  }
  if (n <= 8) {
    const perm = Array.from({ length: n }, (_, i) => i);
    let best = perm.slice();
    let bestCost = Infinity;
    const dfs = (k, curCost) => {
      if (curCost >= bestCost) return;
      if (k === n) { bestCost = curCost; best = perm.slice(); return; }
      for (let i = k; i < n; i++) {
        const tmp = perm[k]; perm[k] = perm[i]; perm[i] = tmp;
        let add = 0;
        const pk = perm[k];
        for (let j = 0; j < k; j++) add += adj[perm[j]][pk] * (k - j);
        dfs(k + 1, curCost + add);
        perm[i] = perm[k]; perm[k] = tmp;
      }
    };
    dfs(0, 0);
    return best.map((i) => list[i]);
  }
  const sorted = list.slice().sort((a, b) => b.w - a.w);
  const used = new Uint8Array(n);
  const out = [sorted[0]];
  used[0] = 1;
  let cur = 0;
  for (let step = 1; step < n; step++) {
    let bj = -1, bw = -1;
    for (let j = 0; j < n; j++) {
      if (used[j]) continue;
      const sc = adj[cur][j] * 1000 + sorted[j].w;
      if (sc > bw) { bw = sc; bj = j; }
    }
    used[bj] = 1;
    out.push(sorted[bj]);
    cur = bj;
  }
  return out;
}

function buildDB4Config(pix, W, H, K, freq, rowSame, allPairs, solidCnt, M, hdrF, doPass2, opts = {}) {
  const N = W * H;
  const rowLen = W + 1;
  const pBand = opts.pBand || null;
  const lineStart = opts.lineStart || (pBand ? pBand.lineStart : null);
  const cleanOnly = opts.cleanOnly || false;
  const unseenFront = opts.unseenFront || false;

  const chosen = allPairs.slice(0, M);
  const hubs = new Map();
  for (let i = 0; i < chosen.length; i++) {
    const pr = chosen[i];
    if (!hubs.has(pr.bg)) hubs.set(pr.bg, []);
    hubs.get(pr.bg).push(pr);
  }
  const ordered = [];
  const sortedBgs = [...hubs.keys()].sort((a, b) => freq[b] - freq[a]);
  for (let bi = 0; bi < sortedBgs.length; bi++) {
    const bg = sortedBgs[bi];
    const tspList = orderHubPairsTSP(pix, W, H, bg, hubs.get(bg));
    for (let i = 0; i < tspList.length; i++) ordered.push(tspList[i]);
  }

  const inDB = new Uint8Array(K);
  for (let i = 0; i < ordered.length; i++) { inDB[ordered[i].bg] = 1; inDB[ordered[i].fg] = 1; }

  const seq = [];
  const pairBase = [];
  const activePairs = [];
  const inSeq = new Uint8Array(K);
  if (unseenFront) {
    for (let c = 0; c < K; c++) if (!inDB[c]) { seq.push(c); inSeq[c] = 1; }
  }
  let prevBg = -1;
  for (let i = 0; i < ordered.length; i++) {
    const pr = ordered[i];
    const needW = prevBg >= 0 && prevBg !== pr.bg ? 3 : 0;
    let unseen = 0;
    for (let c = 0; c < K; c++) if (!inSeq[c] && c !== pr.bg && c !== pr.fg) unseen++;
    if (seq.length + needW + 16 + 3 + unseen > 256) continue;
    if (needW) for (let w = 0; w < 3; w++) seq.push(prevBg);
    pairBase.push(seq.length);
    activePairs.push(pr);
    for (let j = 0; j < 16; j++) {
      const c = DB4_SEQ[j] ? pr.fg : pr.bg;
      seq.push(c);
      inSeq[c] = 1;
    }
    prevBg = pr.bg;
  }
  if (activePairs.length === 0) return null;
  for (let w = 0; w < 3; w++) seq.push(prevBg);

  const solidRun = new Int32Array(K).fill(-1);
  for (let p = 0; p < activePairs.length; p++) {
    if (solidRun[activePairs[p].bg] < 0) solidRun[activePairs[p].bg] = pairBase[p];
    if (solidRun[activePairs[p].fg] < 0) solidRun[activePairs[p].fg] = pairBase[p] + DB4_LUT[15];
  }

  const pairLut = new Int8Array(K * K).fill(-1);
  const bgToPairs = Array.from({ length: K }, () => []);
  for (let p = 0; p < activePairs.length; p++) {
    bgToPairs[activePairs[p].bg].push(p);
    pairLut[activePairs[p].bg * K + activePairs[p].fg] = p;
    pairLut[activePairs[p].fg * K + activePairs[p].bg] = p;
  }

  // Segment strips FIRST so extraSolid only allocates 4-runs for colors actually solid on chosen DB4 strips!
  const scanStripMeta = (y, sh) => {
    let activeCols = 0;
    let realMiss = 0;
    for (let x = 0; x < W; x++) {
      const c0 = pix[y * W + x];
      let c1 = -1;
      let ok2 = true;
      for (let d = 1; d < sh; d++) {
        const cd = pix[(y + d) * W + x];
        if (cd !== c0) {
          if (c1 < 0) c1 = cd;
          else if (cd !== c1) { ok2 = false; break; }
        }
      }
      if (!ok2) { realMiss++; continue; }
      if (c1 >= 0) {
        if (pairLut[c0 * K + c1] >= 0) activeCols++;
        else realMiss++;
      }
    }
    return { activeCols, realMiss };
  };

  const strips = [];
  let y = 0;
  const maxMiss = cleanOnly ? 0 : (pBand ? 1280 : 480);
  const minSh = pBand ? 3 : 4;
  while (y < H) {
    if (rowSame[y]) { strips.push({ y, sh: 1, kind: 'same' }); y++; continue; }
    let sh = Math.min(4, H - y);
    if (pBand !== null && y >= pBand.bandS && y < pBand.bandE) {
      for (let d = 1; d < sh; d++) if (lineStart[y + d]) { sh = d; break; }
    }
    if (sh >= minSh) {
      const st = scanStripMeta(y, sh);
      let diffR = 0;
      for (let d = 1; d < sh; d++) if (!rowSame[y + d]) diffR++;
      if (diffR >= 2 && st.activeCols >= 8 && st.realMiss <= maxMiss) {
        if (!pBand && st.realMiss >= 12 && y + sh + 1 <= H) {
          const st1 = scanStripMeta(y + 1, sh);
          if (st1.realMiss + 12 < st.realMiss && st1.activeCols >= 8) {
            strips.push({ y, sh: 1, kind: 'plain' });
            y++;
            continue;
          }
        }
        strips.push({ y, sh, kind: 'db', hdrF });
        y += sh;
        continue;
      }
    }
    strips.push({ y, sh: 1, kind: 'plain' });
    y++;
  }

  let dbCount = 0;
  const dbSolidUse = new Int32Array(K);
  for (let i = 0; i < strips.length; i++) {
    const s = strips[i];
    if (s.kind !== 'db') continue;
    dbCount++;
    for (let x = 0; x < W; x++) {
      const c0 = pix[s.y * W + x];
      let sol = true;
      for (let d = 1; d < s.sh; d++) if (pix[(s.y + d) * W + x] !== c0) { sol = false; break; }
      if (sol) dbSolidUse[c0]++;
    }
  }
  if (dbCount === 0) return null;

  const extraCand = [];
  for (let c = 0; c < K; c++) if (solidRun[c] < 0 && dbSolidUse[c] >= 120) extraCand.push(c);
  extraCand.sort((a, b) => dbSolidUse[b] - dbSolidUse[a]);
  let addedSolid = 0;
  for (let ei = 0; ei < extraCand.length && addedSolid < 6; ei++) {
    const c = extraCand[ei];
    let unseen = 0;
    for (let j = 0; j < K; j++) if (!inSeq[j] && j !== c) unseen++;
    if (seq.length + 4 + unseen > 256) break;
    solidRun[c] = seq.length;
    for (let d = 0; d < 4; d++) seq.push(c);
    inSeq[c] = 1;
    addedSolid++;
  }
  for (let c = 0; c < K; c++) {
    if (!inSeq[c]) {
      if (seq.length >= 256) return null;
      seq.push(c);
      inSeq[c] = 1;
    }
  }

  const baseSlot = new Int32Array(K).fill(-1);
  if (unseenFront) {
    for (let i = 0; i < seq.length; i++) if (baseSlot[seq[i]] < 0) baseSlot[seq[i]] = i;
  } else {
    for (let c = 0; c < K; c++) if (solidRun[c] >= 0) baseSlot[c] = solidRun[c];
    for (let i = 0; i < seq.length; i++) if (baseSlot[seq[i]] < 0) baseSlot[seq[i]] = i;
  }

  const colPair = new Int8Array(W);
  const colBits = new Int32Array(W);
  const colSolid = new Int16Array(W);
  const nextP = new Int8Array(W);
  const nextDist = new Int16Array(W);

  const encodeStrip = (y, sh) => {
    const out = new Uint8Array(sh * W);
    colPair.fill(-1);
    colBits.fill(0);
    colSolid.fill(-1);
    for (let x = 0; x < W; x++) {
      const c0 = pix[y * W + x];
      let c1 = -1;
      let ok2 = true;
      for (let d = 1; d < sh; d++) {
        const cd = pix[(y + d) * W + x];
        if (cd !== c0) {
          if (c1 < 0) c1 = cd;
          else if (cd !== c1) { ok2 = false; break; }
        }
      }
      if (!ok2) continue;
      if (c1 < 0) colSolid[x] = c0;
      else {
        const p = pairLut[c0 * K + c1];
        if (p >= 0) {
          colPair[x] = p;
          const fg = activePairs[p].fg;
          let b = 0;
          for (let d = 0; d < sh; d++) b = (b << 1) | (pix[(y + d) * W + x] === fg ? 1 : 0);
          colBits[x] = b << (4 - sh);
        }
      }
    }
    nextP.fill(-1);
    nextDist.fill(9999);
    let rp = -1;
    let rd = 9999;
    for (let x = W - 1; x >= 0; x--) {
      if (colPair[x] >= 0) { rp = colPair[x]; rd = 0; nextP[x] = rp; nextDist[x] = 0; }
      else if (colSolid[x] >= 0 && rp >= 0 && (colSolid[x] === activePairs[rp].bg || colSolid[x] === activePairs[rp].fg)) {
        rd++; nextP[x] = rp; nextDist[x] = rd;
      } else { rp = -1; rd = 9999; }
    }
    let curP = -1;
    const fgAll = ((1 << sh) - 1) << (4 - sh);
    for (let x = 0; x < W; x++) {
      if (colPair[x] >= 0) { curP = colPair[x]; continue; }
      const c0 = colSolid[x];
      if (c0 < 0) { curP = -1; continue; }
      let pick = -1;
      if (nextP[x] >= 0 && nextDist[x] === 1 && (c0 === activePairs[nextP[x]].bg || c0 === activePairs[nextP[x]].fg)) {
        pick = nextP[x];
      } else if (curP >= 0 && (c0 === activePairs[curP].bg || c0 === activePairs[curP].fg)) {
        pick = curP;
      } else if (nextP[x] >= 0 && (c0 === activePairs[nextP[x]].bg || c0 === activePairs[nextP[x]].fg)) {
        pick = nextP[x];
      } else if (bgToPairs[c0].length > 0) {
        pick = bgToPairs[c0][0];
      }
      if (pick >= 0) {
        curP = pick;
        colPair[x] = pick;
        colBits[x] = c0 === activePairs[pick].fg ? fgAll : 0;
      } else {
        curP = -1;
      }
    }
    for (let x = 0; x < W; x++) {
      if (colPair[x] >= 0) {
        const st = pairBase[colPair[x]] + DB4_LUT[colBits[x]];
        for (let d = 0; d < sh; d++) out[d * W + x] = st + d;
      } else if (colSolid[x] >= 0 && solidRun[colSolid[x]] >= 0) {
        const st = solidRun[colSolid[x]];
        for (let d = 0; d < sh; d++) out[d * W + x] = st + d;
      } else {
        for (let d = 0; d < sh; d++) out[d * W + x] = baseSlot[pix[(y + d) * W + x]];
      }
    }
    return out;
  };

  const samples = new Uint8Array(N);
  const fTypes = new Uint8Array(H);
  for (let i = 0; i < strips.length; i++) {
    const s = strips[i];
    if (s.kind === 'same') {
      fTypes[s.y] = 2;
      samples.set(samples.subarray((s.y - 1) * W, s.y * W), s.y * W);
    } else if (s.kind === 'plain') {
      fTypes[s.y] = 0;
      const off = s.y * W;
      for (let x = 0; x < W; x++) samples[off + x] = baseSlot[pix[off + x]];
    } else {
      fTypes[s.y] = s.hdrF;
      for (let d = 1; d < s.sh; d++) fTypes[s.y + d] = 2;
      samples.set(encodeStrip(s.y, s.sh), s.y * W);
    }
  }

  let raw = applyFilterSeq(samples, W, H, 1, fTypes);

  if (doPass2) {
    let reverted = 0;
    for (let i = 0; i < strips.length; i++) {
      const s = strips[i];
      if (s.kind !== 'db') continue;
      const w0 = Math.max(0, s.y - 12);
      const w1 = Math.min(H, s.y + s.sh + 12);
      const ws = w0 * rowLen;
      const we = w1 * rowLen;
      const dict = ws === 0 ? null : raw.subarray(Math.max(0, ws - 32768), ws);
      const zOpts = dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 };
      const curL = deflateSync(raw.subarray(ws, we), zOpts).length;
      const testBuf = raw.subarray(ws, we).slice();
      for (let d = 0; d < s.sh; d++) {
        const ry = s.y + d;
        const rel = (ry - w0) * rowLen;
        if (rowSame[ry]) {
          testBuf[rel] = 2;
          testBuf.fill(0, rel + 1, rel + rowLen);
        } else {
          testBuf[rel] = 0;
          const off = ry * W;
          for (let x = 0; x < W; x++) testBuf[rel + 1 + x] = baseSlot[pix[off + x]];
        }
      }
      if (deflateSync(testBuf, zOpts).length + 2 < curL) {
        s.kind = 'plain_block';
        raw.set(testBuf, ws);
        for (let d = 0; d < s.sh; d++) {
          const ry = s.y + d;
          fTypes[ry] = rowSame[ry] ? 2 : 0;
          if (rowSame[ry]) {
            samples.set(samples.subarray((ry - 1) * W, ry * W), ry * W);
          } else {
            const off = ry * W;
            for (let x = 0; x < W; x++) samples[off + x] = baseSlot[pix[off + x]];
          }
        }
        reverted++;
      }
    }
    if (reverted > 0) raw = applyFilterSeq(samples, W, H, 1, fTypes);
  }

  return { seq, samples, raw, fTypes, M, hdrF };
}

/** 100%-exact zero-miss directed edge sequence builder for Eulerian H=2 paired rows. */
function buildExactEdgeSeq(edges, K) {
  const adj = Array.from({ length: K }, () => []);
  const selfs = [];
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    if (e.a === e.b) selfs.push(e.a);
    else adj[e.a].push(e.b);
  }
  const used = adj.map((a) => new Uint8Array(a.length));
  const remOut = new Int32Array(K);
  const remIn = new Int32Array(K);
  for (let u = 0; u < K; u++) {
    remOut[u] = adj[u].length;
    for (let j = 0; j < adj[u].length; j++) remIn[adj[u][j]]++;
  }
  const walkFrom = (startU) => {
    const tr = [startU];
    let u = startU;
    while (true) {
      let pick = -1;
      for (let j = 0; j < adj[u].length; j++) {
        if (!used[u][j]) { used[u][j] = 1; pick = adj[u][j]; remOut[u]--; remIn[pick]--; break; }
      }
      if (pick < 0) break;
      tr.push(pick);
      u = pick;
    }
    return tr;
  };
  const trails = [];
  for (let pass = 0; pass < 2; pass++) {
    for (let u = 0; u < K; u++) {
      while (remOut[u] > 0 && (pass === 1 || remOut[u] > remIn[u])) trails.push(walkFrom(u));
    }
  }
  let merged = true;
  while (merged) {
    merged = false;
    for (let i = 0; i < trails.length; i++) {
      if (!trails[i]) continue;
      const last = trails[i][trails[i].length - 1];
      for (let j = 0; j < trails.length; j++) {
        if (i === j || !trails[j]) continue;
        if (trails[j][0] === last) {
          for (let k = 1; k < trails[j].length; k++) trails[i].push(trails[j][k]);
          trails[j] = null;
          merged = true;
          break;
        }
      }
    }
  }
  const live = trails.filter(Boolean);
  const seq = [];
  while (live.length > 0) {
    const tailC = seq.length > 0 ? seq[seq.length - 1] : -1;
    let pick = live.findIndex((t) => t[0] === tailC);
    if (pick < 0) pick = 0;
    const t = live.splice(pick, 1)[0];
    const off = seq.length > 0 && seq[seq.length - 1] === t[0] ? 1 : 0;
    for (let i = off; i < t.length; i++) seq.push(t[i]);
  }
  for (let si = 0; si < selfs.length; si++) {
    const u = selfs[si];
    let ok = false;
    for (let i = 0; i + 1 < seq.length; i++) if (seq[i] === u && seq[i + 1] === u) { ok = true; break; }
    if (!ok) {
      const idx = seq.indexOf(u);
      if (idx >= 0) seq.splice(idx, 0, u);
      else if (seq.length > 0 && seq[seq.length - 1] === u) seq.push(u);
      else seq.push(u, u);
    }
  }
  const hasEdge = new Uint8Array(K * K);
  for (let i = 0; i + 1 < seq.length; i++) hasEdge[seq[i] * K + seq[i + 1]] = 1;
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    if (!hasEdge[e.a * K + e.b]) {
      if (seq.length > 0 && seq[seq.length - 1] === e.a) seq.push(e.b);
      else seq.push(e.a, e.b);
      hasEdge[e.a * K + e.b] = 1;
    }
  }
  const inSeq = new Uint8Array(K);
  for (let i = 0; i < seq.length; i++) inSeq[seq[i]] = 1;
  for (let c = 0; c < K; c++) if (!inSeq[c]) seq.push(c);
  return seq;
}

function buildEulerH2(baseForm, pix, W, H, K, rowSame) {
  const N = W * H;
  const pairRows = [];
  let y = 0;
  while (y < H) {
    if (rowSame[y]) { y++; continue; }
    if (y + 1 < H && !rowSame[y + 1]) { pairRows.push(y); y += 2; continue; }
    y++;
  }
  if (pairRows.length < 10) return null;

  const edgeCnt = new Map();
  for (let pi = 0; pi < pairRows.length; pi++) {
    const py = pairRows[pi];
    const r0 = py * W;
    const r1 = r0 + W;
    for (let x = 0; x < W; x++) {
      const k = pix[r0 + x] * K + pix[r1 + x];
      edgeCnt.set(k, (edgeCnt.get(k) || 0) + 1);
    }
  }
  if (edgeCnt.size > 235) return null;

  const edges = [...edgeCnt.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, w]) => ({ a: (k / K) | 0, b: k % K, w }));

  const seq = buildExactEdgeSeq(edges, K);
  if (seq.length > 256) return null;

  const baseSlot = new Int32Array(K).fill(-1);
  for (let i = 0; i < seq.length; i++) if (baseSlot[seq[i]] < 0) baseSlot[seq[i]] = i;
  const pairSlot = new Int16Array(K * K).fill(-1);
  for (let i = 0; i + 1 < seq.length; i++) {
    const k = seq[i] * K + seq[i + 1];
    if (pairSlot[k] < 0) pairSlot[k] = i;
  }

  const isPaired = new Uint8Array(H);
  for (let i = 0; i < pairRows.length; i++) isPaired[pairRows[i]] = 1;
  const samples = new Uint8Array(N);
  const fTypes0 = new Uint8Array(H);
  for (let ry = 0; ry < H; ) {
    if (rowSame[ry]) {
      fTypes0[ry] = 2;
      samples.set(samples.subarray((ry - 1) * W, ry * W), ry * W);
      ry++;
      continue;
    }
    if (isPaired[ry]) {
      fTypes0[ry] = 0; fTypes0[ry + 1] = 2;
      const r0 = ry * W;
      const r1 = r0 + W;
      for (let x = 0; x < W; x++) {
        const a = pix[r0 + x];
        const b = pix[r1 + x];
        const s = pairSlot[a * K + b];
        if (s >= 0) { samples[r0 + x] = s; samples[r1 + x] = s + 1; }
        else { samples[r0 + x] = baseSlot[a]; samples[r1 + x] = baseSlot[b]; }
      }
      ry += 2;
      continue;
    }
    fTypes0[ry] = 0;
    const off = ry * W;
    for (let x = 0; x < W; x++) samples[off + x] = baseSlot[pix[off + x]];
    ry++;
  }

  const form = buildDerivedForm(baseForm, seq, samples, 'pal-euler2');
  const ov = chunkOverhead(form);
  const raw0 = applyFilterSeq(samples, W, H, 1, fTypes0);
  const z9 = deflateSync(raw0, { level: 9, memLevel: 8 });
  return { form, raw: raw0, zlib: z9, z9Total: z9.length + ov, label: 'pal-euler2:f0' };
}

/** Order-3 Overlapped De Bruijn Triple Trail (H=3, Delta=+1 on 2 follower rows — wins dense 3-row UI like setB/i005!). */
function buildEulerH3(baseForm, pix, W, H, K, rowSame) {
  const N = W * H;
  const strips = [];
  let y = 0;
  let h3Cnt = 0;
  while (y < H) {
    if (rowSame[y]) { strips.push({ y, sh: 1, kind: 'same' }); y++; continue; }
    if (y + 3 <= H && !rowSame[y + 1] && !rowSame[y + 2]) {
      strips.push({ y, sh: 3, kind: 'h3' }); h3Cnt++; y += 3; continue;
    }
    if (y + 2 <= H && !rowSame[y + 1]) {
      strips.push({ y, sh: 2, kind: 'h2' }); y += 2; continue;
    }
    strips.push({ y, sh: 1, kind: 'plain' }); y++;
  }
  if (h3Cnt < 12) return null;

  const tCnt = new Map();
  for (let si = 0; si < strips.length; si++) {
    const s = strips[si];
    if (s.kind !== 'h3') continue;
    const r0 = s.y * W, r1 = r0 + W, r2 = r1 + W;
    for (let x = 0; x < W; x++) {
      const k = (pix[r0 + x] * K + pix[r1 + x]) * K + pix[r2 + x];
      tCnt.set(k, (tCnt.get(k) || 0) + 1);
    }
  }
  if (tCnt.size > 240) return null;

  const chosen = [...tCnt.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 210)
    .map(([k, w]) => {
      const c = k % K, ab = (k / K) | 0, b = ab % K, a = (ab / K) | 0;
      return { a, b, c, w, u: a * K + b, v: b * K + c };
    });

  const adj = new Map();
  const inDeg = new Map();
  const outDeg = new Map();
  const selfs = [];
  for (let i = 0; i < chosen.length; i++) {
    const e = chosen[i];
    if (e.u === e.v) { selfs.push(e.a); continue; }
    if (!adj.has(e.u)) adj.set(e.u, []);
    adj.get(e.u).push({ v: e.v, c: e.c, used: false });
    outDeg.set(e.u, (outDeg.get(e.u) || 0) + 1);
    inDeg.set(e.v, (inDeg.get(e.v) || 0) + 1);
  }
  const walkFrom = (u0) => {
    const tr = [(u0 / K) | 0, u0 % K];
    let u = u0;
    while (true) {
      const list = adj.get(u);
      let next = null;
      if (list) for (let j = 0; j < list.length; j++) if (!list[j].used) { list[j].used = true; next = list[j]; break; }
      if (next === null) break;
      outDeg.set(u, outDeg.get(u) - 1);
      inDeg.set(next.v, inDeg.get(next.v) - 1);
      tr.push(next.c);
      u = next.v;
    }
    return tr;
  };
  const trails = [];
  for (let pass = 0; pass < 2; pass++) {
    for (const [u] of adj) {
      while ((outDeg.get(u) || 0) > 0 && (pass === 1 || (outDeg.get(u) || 0) > (inDeg.get(u) || 0))) {
        trails.push(walkFrom(u));
      }
    }
  }
  let merged = true;
  while (merged) {
    merged = false;
    for (let i = 0; i < trails.length; i++) {
      if (!trails[i]) continue;
      const ti = trails[i], l1 = ti[ti.length - 2], l2 = ti[ti.length - 1];
      for (let j = 0; j < trails.length; j++) {
        if (i === j || !trails[j]) continue;
        if (trails[j][0] === l1 && trails[j][1] === l2) {
          for (let k = 2; k < trails[j].length; k++) ti.push(trails[j][k]);
          trails[j] = null; merged = true; break;
        }
      }
    }
  }
  const live = trails.filter(Boolean);
  const seq = [];
  while (live.length > 0) {
    let pick = 0, bestOv = 0;
    if (seq.length >= 2) {
      const s1 = seq[seq.length - 2], s2 = seq[seq.length - 1];
      bestOv = -1;
      for (let i = 0; i < live.length; i++) {
        const ov = (live[i][0] === s1 && live[i][1] === s2) ? 2 : (live[i][0] === s2 ? 1 : 0);
        if (ov > bestOv) { bestOv = ov; pick = i; }
      }
    }
    const t = live.splice(pick, 1)[0];
    if (seq.length + t.length - bestOv > 256 - K) continue;
    for (let i = bestOv; i < t.length; i++) seq.push(t[i]);
  }
  for (let si = 0; si < selfs.length; si++) {
    const a = selfs[si];
    let ok = false;
    for (let i = 0; i + 2 < seq.length; i++) if (seq[i] === a && seq[i + 1] === a && seq[i + 2] === a) { ok = true; break; }
    if (!ok) {
      let idx2 = -1, idx1 = -1;
      for (let i = 0; i + 1 < seq.length; i++) if (seq[i] === a && seq[i + 1] === a) { idx2 = i; break; }
      for (let i = 0; i < seq.length; i++) if (seq[i] === a) { idx1 = i; break; }
      if (idx2 >= 0 && seq.length + 1 <= 256) seq.splice(idx2, 0, a);
      else if (idx1 >= 0 && seq.length + 2 <= 256) seq.splice(idx1, 0, a, a);
      else if (seq.length + 3 <= 256) seq.push(a, a, a);
    }
  }
  const inSeq = new Uint8Array(K);
  for (let i = 0; i < seq.length; i++) inSeq[seq[i]] = 1;
  for (let c = 0; c < K; c++) if (!inSeq[c]) { if (seq.length >= 256) return null; seq.push(c); }
  if (seq.length > 256) return null;

  const baseSlot = new Int32Array(K).fill(-1);
  for (let i = 0; i < seq.length; i++) if (baseSlot[seq[i]] < 0) baseSlot[seq[i]] = i;
  const lut3 = new Map();
  for (let i = 0; i + 2 < seq.length; i++) {
    const k = (seq[i] * K + seq[i + 1]) * K + seq[i + 2];
    if (!lut3.has(k)) lut3.set(k, i);
  }
  const lut2 = new Int16Array(K * K).fill(-1);
  for (let i = 0; i + 1 < seq.length; i++) if (lut2[seq[i] * K + seq[i + 1]] < 0) lut2[seq[i] * K + seq[i + 1]] = i;

  const samples = new Uint8Array(N);
  const fTypes = new Uint8Array(H);
  for (let si = 0; si < strips.length; si++) {
    const s = strips[si];
    if (s.kind === 'same') {
      fTypes[s.y] = 2;
      samples.set(samples.subarray((s.y - 1) * W, s.y * W), s.y * W);
    } else if (s.kind === 'plain') {
      fTypes[s.y] = 0;
      const off = s.y * W;
      for (let x = 0; x < W; x++) samples[off + x] = baseSlot[pix[off + x]];
    } else if (s.kind === 'h2') {
      fTypes[s.y] = 0; fTypes[s.y + 1] = 2;
      const r0 = s.y * W, r1 = r0 + W;
      for (let x = 0; x < W; x++) {
        const a = pix[r0 + x], b = pix[r1 + x], sl = lut2[a * K + b];
        if (sl >= 0) { samples[r0 + x] = sl; samples[r1 + x] = sl + 1; }
        else { samples[r0 + x] = baseSlot[a]; samples[r1 + x] = baseSlot[b]; }
      }
    } else {
      fTypes[s.y] = 0; fTypes[s.y + 1] = 2; fTypes[s.y + 2] = 2;
      const r0 = s.y * W, r1 = r0 + W, r2 = r1 + W;
      for (let x = 0; x < W; x++) {
        const a = pix[r0 + x], b = pix[r1 + x], c = pix[r2 + x];
        const sl = lut3.get((a * K + b) * K + c);
        if (sl !== undefined) { samples[r0 + x] = sl; samples[r1 + x] = sl + 1; samples[r2 + x] = sl + 2; }
        else { samples[r0 + x] = baseSlot[a]; samples[r1 + x] = baseSlot[b]; samples[r2 + x] = baseSlot[c]; }
      }
    }
  }
  const form = buildDerivedForm(baseForm, seq, samples, 'pal-euler3');
  const ov = chunkOverhead(form);
  const raw = applyFilterSeq(samples, W, H, 1, fTypes);
  const z9 = deflateSync(raw, { level: 9, memLevel: 8 });
  return { form, raw, zlib: z9, z9Total: z9.length + ov, label: 'pal-euler3:f0' };
}

/**
 * Search multi-scanline palette encodings (Adaptive Hub-Anchored Overlapped-DB4 with
 * Periodic Text-Band Alignment + Clean-0 Ranking + TSP Hub Ordering, plus Exact Euler-H2 & Euler-H3)
 * for flat palette forms (ct=3, K <= 96).
 */
export function findBestMultiRowPalette(baseForm, W, H) {
  if (baseForm.colourType !== 3 || baseForm.plte === null) return null;
  const K = (baseForm.plte.length / 3) | 0;
  if (K < 2 || K > 96) return null;

  const pix = baseForm.samples;
  const N = W * H;
  const freq = new Int32Array(K);
  for (let i = 0; i < N; i++) freq[pix[i]]++;

  const rowSame = new Uint8Array(H);
  for (let y = 1; y < H; y++) {
    const r = y * W;
    const pr = r - W;
    let same = true;
    for (let x = 0; x < W; x++) if (pix[r + x] !== pix[pr + x]) { same = false; break; }
    if (same) rowSame[y] = 1;
  }

  // Count pairs in BOTH global strips (step 2) AND strictly clean dense strips (0 3-color cols, >=12 active 2-color cols)!
  const pCntGlob = new Map(), solidGlob = new Int32Array(K);
  const pCntClean = new Map(), solidClean = new Int32Array(K);
  for (let y = 0; y + 4 <= H; y++) {
    const doGlob = (y & 1) === 0;
    let c3 = 0;
    let act2 = 0;
    for (let x = 0; x < W; x++) {
      const c0 = pix[y * W + x];
      let c1 = -1;
      for (let d = 1; d < 4; d++) {
        const cd = pix[(y + d) * W + x];
        if (cd !== c0) { if (c1 < 0) c1 = cd; else if (cd !== c1) { c3++; break; } }
      }
      if (c3 > 0 && !doGlob) break;
      if (c1 >= 0 && c3 === 0) act2++;
    }
    const isClean = c3 === 0 && !rowSame[y] && act2 >= 12;
    if (!doGlob && !isClean) continue;
    for (let x = 0; x < W; x++) {
      const c0 = pix[y * W + x];
      let c1 = -1, ok2 = true;
      for (let d = 1; d < 4; d++) {
        const cd = pix[(y + d) * W + x];
        if (cd !== c0) { if (c1 < 0) c1 = cd; else if (cd !== c1) { ok2 = false; break; } }
      }
      if (!ok2) continue;
      if (c1 < 0) {
        if (doGlob) solidGlob[c0]++;
        if (isClean) solidClean[c0]++;
      } else {
        const bg = freq[c0] >= freq[c1] ? c0 : c1;
        const fg = bg === c0 ? c1 : c0;
        const k = bg * K + fg;
        if (doGlob) pCntGlob.set(k, (pCntGlob.get(k) || 0) + 1);
        if (isClean) pCntClean.set(k, (pCntClean.get(k) || 0) + 1);
      }
    }
  }
  const allPairsGlob = [...pCntGlob.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, w]) => ({ bg: (k / K) | 0, fg: k % K, w }));
  const allPairsClean = [...pCntClean.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, w]) => ({ bg: (k / K) | 0, fg: k % K, w }));

  const pBand = detectPeriodicBand(pix, W, H);
  let bestCand = null;

  // 1. Adaptive Hub-Anchored Overlapped-DB4: fast Stage-1 z6 screen -> Stage-2 Pass2 on top 2!
  const stage1 = [];
  const tryStage1 = (tag, pairs, solids, MList, opts) => {
    if (pairs.length === 0) return;
    const seenM = new Set();
    for (let mi = 0; mi < MList.length; mi++) {
      const effM = Math.min(MList[mi], pairs.length);
      if (seenM.has(effM)) continue;
      seenM.add(effM);
      for (const hdrF of [0, 1]) {
        const r = buildDB4Config(pix, W, H, K, freq, rowSame, pairs, solids, effM, hdrF, false, opts);
        if (r === null) continue;
        const ov = 12 + r.seq.length * 3 + (baseForm.trns ? 12 + r.seq.length : 0);
        const z6 = deflateSync(r.raw, { level: 6, memLevel: 8 }).length + ov;
        stage1.push({ tag, pairs, solids, effM, hdrF, opts, z6 });
      }
    }
  };

  tryStage1('glob', allPairsGlob, solidGlob, [5, 8, 12], { unseenFront: false });
  if (allPairsClean.length >= 4) {
    tryStage1('clean0', allPairsClean, solidClean, [8, 10], { cleanOnly: true, unseenFront: false });
  }
  if (pBand !== null) {
    tryStage1('pBand', allPairsGlob, solidGlob, [4, 5, 7], { pBand, lineStart: pBand.lineStart, unseenFront: true });
    tryStage1('pBandAlt', allPairsGlob, solidGlob, [5], { pBand, lineStart: pBand.lineStartAlt, unseenFront: true });
  }

  stage1.sort((a, b) => a.z6 - b.z6);
  if (stage1.length > 0) {
    const cfg = stage1[0];
    const r = buildDB4Config(pix, W, H, K, freq, rowSame, cfg.pairs, cfg.solids, cfg.effM, cfg.hdrF, true, cfg.opts);
    if (r !== null) {
      const form = buildDerivedForm(baseForm, r.seq, r.samples, 'pal-db4');
      const z9 = deflateSync(r.raw, { level: 9, memLevel: 8 });
      const z9Total = z9.length + chunkOverhead(form);
      if (bestCand === null || z9Total < bestCand.z9Total) {
        bestCand = { form, raw: r.raw, zlib: z9, z9Total, label: `pal-db4:${cfg.tag}-M${cfg.effM}f${cfg.hdrF}` };
      }
    }
  }

  // 2. Exact Zero-Miss Active-Line-Aligned Eulerian Paired-H2 (Delta=+1)
  const eul2 = buildEulerH2(baseForm, pix, W, H, K, rowSame);
  if (eul2 !== null && (bestCand === null || eul2.z9Total < bestCand.z9Total)) {
    bestCand = eul2;
  }

  // 3. Overlapped Order-3 De Bruijn Triple Trail (Euler-H3 — skip when DB4/H2 already ultra-compact < 14KB!)
  if (bestCand === null || bestCand.z9Total >= 14000) {
    const eul3 = buildEulerH3(baseForm, pix, W, H, K, rowSame);
    if (eul3 !== null && (bestCand === null || eul3.z9Total < bestCand.z9Total)) {
      bestCand = eul3;
    }
  }

  return bestCand;
}
