/**
 * Multi-Scanline Palette Encoders for Flat Screenshots (ct=3, K <= 96):
 *  1. Adaptive Hub-Anchored Overlapped-DB4 (Color-Invariant B(2,4) Vertical 4-Row Strips)
 *  2. Active-Line-Aligned Eulerian Paired-Scanline Palette (H=2, Delta=+1)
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
  return {
    colourType: 3,
    bpp: 1,
    plte,
    trns,
    samples,
    tag,
  };
}

function chunkOverhead(f) {
  return (f.plte === null ? 0 : 12 + f.plte.length) + (f.trns === null ? 0 : 12 + f.trns.length);
}

function buildDB4Config(pix, W, H, K, freq, rowSame, allPairs, solidCnt, M, hdrF, doPass2) {
  const N = W * H;
  const rowLen = W + 1;
  const chosen = allPairs.slice(0, M);
  chosen.sort((a, b) => (a.bg !== b.bg ? freq[b.bg] - freq[a.bg] : b.w - a.w));

  const seq = [];
  const pairBase = [];
  const activePairs = [];
  const inSeq = new Uint8Array(K);
  let prevBg = -1;
  for (let i = 0; i < chosen.length; i++) {
    const pr = chosen[i];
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
  const extraCand = [];
  for (let c = 0; c < K; c++) if (solidRun[c] < 0 && solidCnt[c] >= 400) extraCand.push(c);
  extraCand.sort((a, b) => solidCnt[b] - solidCnt[a]);
  let addedSolid = 0;
  for (let ei = 0; ei < extraCand.length && addedSolid < 5; ei++) {
    const c = extraCand[ei];
    let unseen = 0;
    for (let j = 0; j < K; j++) if (!inSeq[j] && j !== c) unseen++;
    if (seq.length + 4 + unseen > 256) break;
    solidRun[c] = seq.length;
    for (let d = 0; d < 4; d++) seq.push(c);
    inSeq[c] = 1;
    addedSolid++;
  }

  const baseSlot = new Int32Array(K).fill(-1);
  for (let c = 0; c < K; c++) if (solidRun[c] >= 0) baseSlot[c] = solidRun[c];
  for (let i = 0; i < seq.length; i++) if (baseSlot[seq[i]] < 0) baseSlot[seq[i]] = i;
  for (let c = 0; c < K; c++) {
    if (baseSlot[c] < 0) {
      if (seq.length >= 256) return null;
      baseSlot[c] = seq.length;
      seq.push(c);
    }
  }

  const pairLut = new Int8Array(K * K).fill(-1);
  const bgToPairs = Array.from({ length: K }, () => []);
  for (let p = 0; p < activePairs.length; p++) {
    bgToPairs[activePairs[p].bg].push(p);
    pairLut[activePairs[p].bg * K + activePairs[p].fg] = p;
    pairLut[activePairs[p].fg * K + activePairs[p].bg] = p;
  }

  const colPair = new Int8Array(W);
  const colBits = new Int32Array(W);
  const colSolid = new Int16Array(W);
  const nextP = new Int8Array(W);
  const nextDist = new Int16Array(W);

  const encodeStrip = (y) => {
    const out = new Uint8Array(4 * W);
    colPair.fill(-1);
    colBits.fill(0);
    colSolid.fill(-1);
    let activeCols = 0;
    let realMiss = 0;
    for (let x = 0; x < W; x++) {
      const c0 = pix[y * W + x];
      let c1 = -1;
      let ok2 = true;
      for (let d = 1; d < 4; d++) {
        const cd = pix[(y + d) * W + x];
        if (cd !== c0) {
          if (c1 < 0) c1 = cd;
          else if (cd !== c1) { ok2 = false; break; }
        }
      }
      if (!ok2) { realMiss++; continue; }
      if (c1 < 0) colSolid[x] = c0;
      else {
        const p = pairLut[c0 * K + c1];
        if (p >= 0) {
          colPair[x] = p;
          const fg = activePairs[p].fg;
          const b =
            ((pix[y * W + x] === fg ? 8 : 0) |
              (pix[(y + 1) * W + x] === fg ? 4 : 0) |
              (pix[(y + 2) * W + x] === fg ? 2 : 0) |
              (pix[(y + 3) * W + x] === fg ? 1 : 0));
          colBits[x] = b;
          activeCols++;
        } else {
          realMiss++;
        }
      }
    }
    // pre1 pair-switching: switch 1px before next word so pixel 0 of every glyph is 100% color-invariant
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
        colBits[x] = c0 === activePairs[pick].fg ? 15 : 0;
      } else {
        curP = -1;
      }
    }
    for (let x = 0; x < W; x++) {
      if (colPair[x] >= 0) {
        const st = pairBase[colPair[x]] + DB4_LUT[colBits[x]];
        out[x] = st;
        out[W + x] = st + 1;
        out[2 * W + x] = st + 2;
        out[3 * W + x] = st + 3;
      } else if (colSolid[x] >= 0 && solidRun[colSolid[x]] >= 0) {
        const st = solidRun[colSolid[x]];
        out[x] = st;
        out[W + x] = st + 1;
        out[2 * W + x] = st + 2;
        out[3 * W + x] = st + 3;
      } else {
        out[x] = baseSlot[pix[y * W + x]];
        out[W + x] = baseSlot[pix[(y + 1) * W + x]];
        out[2 * W + x] = baseSlot[pix[(y + 2) * W + x]];
        out[3 * W + x] = baseSlot[pix[(y + 3) * W + x]];
      }
    }
    return { out, activeCols, realMiss };
  };

  const strips = [];
  let y = 0;
  while (y < H) {
    if (rowSame[y]) { strips.push({ y, sh: 1, kind: 'same' }); y++; continue; }
    if (y + 4 <= H) {
      const st = encodeStrip(y);
      let diffR = 0;
      for (let d = 1; d < 4; d++) if (!rowSame[y + d]) diffR++;
      if (diffR >= 2 && st.activeCols >= 8 && st.realMiss <= 480) {
        if (st.realMiss >= 12 && y + 5 <= H) {
          const st1 = encodeStrip(y + 1);
          if (st1.realMiss + 12 < st.realMiss && st1.activeCols >= 8) {
            strips.push({ y, sh: 1, kind: 'plain' });
            y++;
            continue;
          }
        }
        strips.push({ y, sh: 4, kind: 'db', hdrF, out: st.out });
        y += 4;
        continue;
      }
    }
    strips.push({ y, sh: 1, kind: 'plain' });
    y++;
  }

  let dbCount = 0;
  for (let i = 0; i < strips.length; i++) if (strips[i].kind === 'db') dbCount++;
  if (dbCount === 0) return null;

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
      fTypes[s.y + 1] = 2;
      fTypes[s.y + 2] = 2;
      fTypes[s.y + 3] = 2;
      samples.set(s.out, s.y * W);
    }
  }

  let raw = applyFilterSeq(samples, W, H, 1, fTypes);

  if (doPass2) {
    let reverted = 0;
    for (let i = 0; i < strips.length; i++) {
      const s = strips[i];
      if (s.kind !== 'db') continue;
      const w0 = Math.max(0, s.y - 12);
      const w1 = Math.min(H, s.y + 4 + 12);
      const ws = w0 * rowLen;
      const we = w1 * rowLen;
      const dict = ws === 0 ? null : raw.subarray(Math.max(0, ws - 32768), ws);
      const zOpts = dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 };
      const curL = deflateSync(raw.subarray(ws, we), zOpts).length;
      const testBuf = raw.subarray(ws, we).slice();
      for (let d = 0; d < 4; d++) {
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
        for (let d = 0; d < 4; d++) {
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
  if (edgeCnt.size > 240) return null;

  const edges = [...edgeCnt.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, w]) => ({ a: (k / K) | 0, b: k % K, w }));

  const adj = Array.from({ length: K }, () => []);
  const inDeg = new Int32Array(K);
  const outDeg = new Int32Array(K);
  const hasSelf = new Uint8Array(K);
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    if (e.a === e.b) { hasSelf[e.a] = 1; continue; }
    adj[e.a].push(e.b);
    outDeg[e.a]++;
    inDeg[e.b]++;
  }

  const ptr = new Int32Array(K);
  const extractTrail = (start) => {
    const st = [start];
    const res = [];
    while (st.length > 0) {
      const u = st[st.length - 1];
      if (ptr[u] < adj[u].length) st.push(adj[u][ptr[u]++]);
      else res.push(st.pop());
    }
    res.reverse();
    return res;
  };

  const seq = [];
  for (let u = 0; u < K; u++) {
    while (outDeg[u] > inDeg[u] && ptr[u] < adj[u].length) {
      const t = extractTrail(u);
      for (let i = 0; i < t.length; i++) seq.push(t[i]);
      outDeg[u]--;
    }
  }
  for (let u = 0; u < K; u++) {
    while (ptr[u] < adj[u].length) {
      const t = extractTrail(u);
      for (let i = 0; i < t.length; i++) seq.push(t[i]);
    }
  }
  for (let u = 0; u < K; u++) {
    if (!hasSelf[u]) continue;
    let found = false;
    for (let i = 0; i + 1 < seq.length; i++) {
      if (seq[i] === u && seq[i + 1] === u) { found = true; break; }
    }
    if (!found) {
      const idx = seq.indexOf(u);
      if (idx >= 0) seq.splice(idx, 0, u);
      else seq.push(u, u);
    }
  }

  const baseSlot = new Int32Array(K).fill(-1);
  for (let i = 0; i < seq.length; i++) if (baseSlot[seq[i]] < 0) baseSlot[seq[i]] = i;
  for (let c = 0; c < K; c++) if (baseSlot[c] < 0) { baseSlot[c] = seq.length; seq.push(c); }
  if (seq.length > 256) return null;

  const pairSlot = new Int16Array(K * K).fill(-1);
  for (let i = 0; i + 1 < seq.length; i++) {
    const k = seq[i] * K + seq[i + 1];
    if (pairSlot[k] < 0) pairSlot[k] = i;
  }

  const isPaired = new Uint8Array(H);
  for (let i = 0; i < pairRows.length; i++) isPaired[pairRows[i]] = 1;
  const samples = new Uint8Array(N);
  const fTypes0 = new Uint8Array(H);
  const fTypes1 = new Uint8Array(H);
  for (let ry = 0; ry < H; ) {
    if (rowSame[ry]) {
      fTypes0[ry] = 2;
      fTypes1[ry] = 2;
      samples.set(samples.subarray((ry - 1) * W, ry * W), ry * W);
      ry++;
      continue;
    }
    if (isPaired[ry]) {
      fTypes0[ry] = 0; fTypes0[ry + 1] = 2;
      fTypes1[ry] = 1; fTypes1[ry + 1] = 2;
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
    fTypes1[ry] = 0;
    const off = ry * W;
    for (let x = 0; x < W; x++) samples[off + x] = baseSlot[pix[off + x]];
    ry++;
  }

  const form = buildDerivedForm(baseForm, seq, samples, 'pal-euler2');
  const ov = chunkOverhead(form);
  const raw0 = applyFilterSeq(samples, W, H, 1, fTypes0);
  const z9_0 = deflateSync(raw0, { level: 9, memLevel: 8 });
  let bestRaw = raw0;
  let bestZ9 = z9_0;
  let bestLabel = 'pal-euler2:f0';

  const raw1 = applyFilterSeq(samples, W, H, 1, fTypes1);
  const z9_1 = deflateSync(raw1, { level: 9, memLevel: 8 });
  if (z9_1.length < z9_0.length) {
    bestRaw = raw1;
    bestZ9 = z9_1;
    bestLabel = 'pal-euler2:f1';
  }
  return { form, raw: bestRaw, zlib: bestZ9, z9Total: bestZ9.length + ov, label: bestLabel };
}

/**
 * Search multi-scanline palette encodings (Overlapped-DB4 + Eulerian Paired-H2)
 * for flat palette forms (ct=3, K <= 96). Returns the lowest-z9 candidate or null.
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

  // Count non-solid 2-color vertical 4-row pairs once
  const pCnt = new Map();
  const solidCnt = new Int32Array(K);
  for (let y = 0; y + 4 <= H; y += 2) {
    for (let x = 0; x < W; x++) {
      const c0 = pix[y * W + x];
      let c1 = -1;
      let ok2 = true;
      for (let d = 1; d < 4; d++) {
        const cd = pix[(y + d) * W + x];
        if (cd !== c0) {
          if (c1 < 0) c1 = cd;
          else if (cd !== c1) { ok2 = false; break; }
        }
      }
      if (!ok2) continue;
      if (c1 < 0) solidCnt[c0]++;
      else {
        const bg = freq[c0] >= freq[c1] ? c0 : c1;
        const fg = bg === c0 ? c1 : c0;
        const k = bg * K + fg;
        pCnt.set(k, (pCnt.get(k) || 0) + 1);
      }
    }
  }
  const allPairs = [...pCnt.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, w]) => ({ bg: (k / K) | 0, fg: k % K, w }));

  let bestCand = null;

  // 1. Adaptive Hub-Anchored Overlapped-DB4: fast Stage-1 z6 screen -> Stage-2 Pass2 on top 1!
  if (allPairs.length > 0) {
    const stage1 = [];
    const seenM = new Set();
    for (const M of [4, 8, 10, 12]) {
      const effM = Math.min(M, allPairs.length);
      if (seenM.has(effM)) continue;
      seenM.add(effM);
      for (const hdrF of [0, 1]) {
        const r = buildDB4Config(pix, W, H, K, freq, rowSame, allPairs, solidCnt, effM, hdrF, false);
        if (r === null) continue;
        const ov = 12 + r.seq.length * 3 + (baseForm.trns ? 12 + r.seq.length : 0);
        const z6 = deflateSync(r.raw, { level: 6, memLevel: 8 }).length + ov;
        stage1.push({ effM, hdrF, z6 });
      }
    }
    stage1.sort((a, b) => a.z6 - b.z6);
    if (stage1.length > 0) {
      const cfg = stage1[0];
      const r = buildDB4Config(pix, W, H, K, freq, rowSame, allPairs, solidCnt, cfg.effM, cfg.hdrF, true);
      if (r !== null) {
        const form = buildDerivedForm(baseForm, r.seq, r.samples, 'pal-db4');
        const z9 = deflateSync(r.raw, { level: 9, memLevel: 8 });
        const z9Total = z9.length + chunkOverhead(form);
        if (bestCand === null || z9Total < bestCand.z9Total) {
          bestCand = { form, raw: r.raw, zlib: z9, z9Total, label: `pal-db4:M${cfg.effM}f${cfg.hdrF}` };
        }
      }
    }
  }

  // 2. Active-Line-Aligned Eulerian Paired-Scanline Palette (H=2, Delta=+1)
  const eul = buildEulerH2(baseForm, pix, W, H, K, rowSame);
  if (eul !== null && (bestCand === null || eul.z9Total < bestCand.z9Total)) {
    bestCand = eul;
  }

  return bestCand;
}
