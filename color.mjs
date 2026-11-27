/** Colour analysis, lossless colour-type reduction, and palette index ordering optimization. */

function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

export function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else {
        counts.set(c, k + 1);
      }
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
  });
  return { opaque, grey, colours, u32 };
}

export function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

export function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  if (ct === 0) {
    for (let i = 0, d = 0; i < n; i++, d += 4) out[i] = rgba[d];
  } else if (ct === 4) {
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 2) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    }
  } else {
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 3) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function buildPaletteForm(u32, entries, tag) {
  const index = new Map();
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  for (let i = 0; i < entries.length; i++) {
    const c = entries[i];
    index.set(c.word, i);
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  }
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = u32.length;
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { colourType: 3, bpp: 1, samples: indices, plte, trns, tag };
}

/**
 * Compute an adjacency-optimized palette ordering (Zeng's greedy chain + delta-entropy local search)
 * so that horizontal/vertical transitions map to small, consistent byte differences under PNG filters.
 */
function optimizePaletteOrder(u32, width, height, colours) {
  const K = colours.length;
  // Separate non-opaque (must come first for short tRNS) and opaque
  const nonOpaque = [];
  const opaque = [];
  for (const c of colours) {
    if (c.rgba[3] !== 255) nonOpaque.push(c);
    else opaque.push(c);
  }
  nonOpaque.sort((a, b) => a.rgba[3] - b.rgba[3] || b.count - a.count || a.word - b.word);
  const base = nonOpaque.concat(opaque);
  const wordToId = new Map();
  for (let i = 0; i < K; i++) wordToId.set(base[i].word, i);

  // Build initial indices and symmetric transition weights W[u * K + v]
  const n = u32.length;
  const pix = new Uint8Array(n);
  for (let i = 0; i < n; i++) pix[i] = wordToId.get(u32[i]);

  const W = new Float64Array(K * K);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 1; x < width; x++) {
      const a = pix[row + x - 1];
      const b = pix[row + x];
      if (a !== b) {
        W[a * K + b] += 1;
        W[b * K + a] += 1;
      }
    }
    if (y > 0) {
      const prow = row - width;
      for (let x = 0; x < width; x++) {
        const a = pix[prow + x];
        const b = pix[row + x];
        if (a !== b) {
          W[a * K + b] += 1;
          W[b * K + a] += 1;
        }
      }
    }
  }

  // Only reorder opaque slice [start .. K-1] to preserve minimal tRNS length.
  // When fully opaque (start === 0), pin the dominant background color (highest count) at index 0
  // so Filter-0 rows merge their 0x00 filter byte into background runs while keeping Filter-1..4 adjacency!
  const start = nonOpaque.length;
  const m = K - start;
  if (m <= 2) return base;

  const pinBg0 = start === 0;
  let order;
  const used = new Uint8Array(K);

  if (pinBg0) {
    let bg = 0;
    for (let u = 1; u < K; u++) if (base[u].count > base[bg].count) bg = u;
    order = [bg];
    used[bg] = 1;
    for (let step = 1; step < K; step++) {
      const len = order.length;
      let pick = -1, pickScore = -1;
      for (let u = 0; u < K; u++) {
        if (used[u]) continue;
        let s = 0;
        for (let j = 0; j < len; j++) {
          const w = W[u * K + order[j]];
          if (w > 0) s += w * (j + 1);
        }
        if (s > pickScore) { pickScore = s; pick = u; }
      }
      if (pick === -1) {
        for (let u = 0; u < K; u++) if (!used[u]) { pick = u; break; }
      }
      used[pick] = 1;
      order.push(pick);
    }
  } else {
    // Zeng's greedy algorithm for non-opaque images
    let bestU = start, bestV = start + 1, bestW = -1;
    for (let u = start; u < K; u++) {
      for (let v = u + 1; v < K; v++) {
        const w = W[u * K + v];
        if (w > bestW) { bestW = w; bestU = u; bestV = v; }
      }
    }
    order = [bestU, bestV];
    used[bestU] = 1;
    used[bestV] = 1;

    for (let step = 2; step < m; step++) {
      const len = order.length;
      let pick = -1, pickSide = 0, pickScore = -1;
      for (let u = start; u < K; u++) {
        if (used[u]) continue;
        let sL = 0, sR = 0;
        for (let j = 0; j < len; j++) {
          const w = W[u * K + order[j]];
          if (w > 0) {
            sL += w * (len - j);
            sR += w * (j + 1);
          }
        }
        if (sL > pickScore) { pickScore = sL; pick = u; pickSide = 0; }
        if (sR > pickScore) { pickScore = sR; pick = u; pickSide = 1; }
      }
      if (pick === -1) {
        for (let u = start; u < K; u++) if (!used[u]) { pick = u; break; }
      }
      used[pick] = 1;
      if (pickSide === 0) order.unshift(pick);
      else order.push(pick);
    }
  }

  // Local search: swap search minimizing log-weighted L1 adjacency distance
  const pos = new Int32Array(K);
  for (let i = 0; i < start; i++) pos[i] = i;
  for (let i = 0; i < m; i++) pos[order[i]] = start + i;

  const adjIdx = Array.from({ length: K }, () => []);
  const adjW = Array.from({ length: K }, () => []);
  for (let u = 0; u < K; u++) {
    for (let v = 0; v < K; v++) {
      if (u !== v && W[u * K + v] > 0) {
        adjIdx[u].push(v);
        adjW[u].push(W[u * K + v]);
      }
    }
  }

  const distCost = (d) => Math.log2(d + 1);
  const evalNode = (u, p) => {
    const nb = adjIdx[u];
    const nw = adjW[u];
    let s = 0;
    for (let i = 0; i < nb.length; i++) {
      const d = Math.abs(p - pos[nb[i]]);
      s += nw[i] * distCost(d);
    }
    return s;
  };

  if (m <= 160) {
    const swapStart = pinBg0 ? 1 : 0;
    for (let pass = 0; pass < 6; pass++) {
      let improved = false;
      for (let i = swapStart; i < m; i++) {
        for (let j = i + 1; j < m; j++) {
          const u = order[i], v = order[j];
          const pi = pos[u], pj = pos[v];
          const before = evalNode(u, pi) + evalNode(v, pj);
          pos[u] = pj;
          pos[v] = pi;
          const after = evalNode(u, pj) + evalNode(v, pi);
          if (after + 1e-6 < before) {
            order[i] = v;
            order[j] = u;
            improved = true;
          } else {
            pos[u] = pi;
            pos[v] = pj;
          }
        }
      }
      if (!improved) break;
    }
  }

  if (!pinBg0) {
    let wFront = 0, wBack = 0;
    for (let i = 0; i < m; i++) {
      wFront += base[order[i]].count * (m - i);
      wBack += base[order[i]].count * (i + 1);
    }
    if (wBack > wFront) order.reverse();
  }

  const out = nonOpaque.slice();
  for (let i = 0; i < m; i++) out.push(base[order[i]]);
  return out;
}

/** Generate all lossless candidate colour forms for the image. */
export function formsOf(rgba, width, height) {
  const { opaque, grey, colours, u32 } = analyse(rgba);
  const forms = [];
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];

  if (colours !== null) {
    // 1. Count-sorted (transparent first by alpha, opaque by count desc -> optimal Huffman header + filter 0 merge!)
    const byCount = [...colours].sort((x, y) => {
      const ta = x.rgba[3] === 255 ? 1 : 0;
      const tb = y.rgba[3] === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
      return y.count - x.count || x.word - y.word;
    });
    forms.push(buildPaletteForm(u32, byCount, 'pal-count'));

    // Also try border-0 variant if the most frequent left/right edge pixel differs from byCount[0] and image is opaque
    if (opaque && colours.length > 1) {
      const edgeCounts = new Map();
      for (let y = 0; y < height; y++) {
        const cL = u32[y * width];
        const cR = u32[y * width + width - 1];
        edgeCounts.set(cL, (edgeCounts.get(cL) || 0) + 1);
        edgeCounts.set(cR, (edgeCounts.get(cR) || 0) + 1);
      }
      let bestEdgeWord = byCount[0].word, bestEdgeN = -1;
      for (const [w, cnt] of edgeCounts) {
        if (cnt > bestEdgeN) { bestEdgeN = cnt; bestEdgeWord = w; }
      }
      if (bestEdgeWord !== byCount[0].word) {
        const byEdge = [byCount.find((c) => c.word === bestEdgeWord), ...byCount.filter((c) => c.word !== bestEdgeWord)];
        forms.push(buildPaletteForm(u32, byEdge, 'pal-edge0'));
      }
    }

    // 2. Luminance-sorted (great for smooth gradients / greyscale)
    const byLum = [...colours].sort((x, y) => {
      const ta = x.rgba[3] === 255 ? 1 : 0;
      const tb = y.rgba[3] === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
      return lum(x) - lum(y) || x.word - y.word;
    });
    forms.push(buildPaletteForm(u32, byLum, 'pal-lum'));

    // 3. Adjacency-optimized (Zeng + swap local search) — only worthwhile if not pure grey (lum IS optimal for grey) or <= 96 colors
    if (!grey && colours.length > 2) {
      const byAdj = optimizePaletteOrder(u32, width, height, colours);
      forms.push(buildPaletteForm(u32, byAdj, 'pal-adj'));
    }

    if (!grey) return forms;
  }

  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = ct === 0 ? 1 : ct === 4 ? 2 : ct === 2 ? 3 : 4;
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, tag: `ct${ct}` });
  return forms;
}
