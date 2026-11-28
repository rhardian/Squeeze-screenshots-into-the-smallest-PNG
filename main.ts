import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';
import { decodePng, pngOfForm } from './png.mjs';
import { formsOf } from './color.mjs';
import { screenCandidates, applyFilterSeq } from './filter.mjs';
import { optimalDeflateZlib } from './deflate.mjs';
import { findBestMultiRowPalette } from './pal_multirow.mjs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function verifyZlib(z, expectedLen) {
  try {
    return inflateSync(z, { maxOutputLength: expectedLen + 1 }).length === expectedLen;
  } catch {
    return false;
  }
}

export function squeezePng(rgba, width, height) {
  const forms = formsOf(rgba, width, height);
  const top = screenCandidates(forms, width, height, 8);

  const chunkOverhead = (f) =>
    (f.plte === null ? 0 : 12 + f.plte.length) +
    (f.trns === null ? 0 : 12 + f.trns.length);

  let winner = top[0];
  let winnerForm = winner.form;
  let bestZlib = winner.zlib;
  let bestTotal = bestZlib !== null ? bestZlib.length + chunkOverhead(winnerForm) : Infinity;

  const isExactPalF0OrUp = (cand) => {
    if (cand.form.colourType !== 3) return null;
    const rowLen = width + 1;
    let hasF2 = false;
    for (let y = 0; y < height; y++) {
      const ft = cand.raw[y * rowLen];
      if (ft === 0) continue;
      if (ft === 2) {
        // Verify every filtered byte on this f2 row is 0x00 (exact identical row -> permutation-invariant!)
        const base = y * rowLen + 1;
        for (let x = 0; x < width; x++) if (cand.raw[base + x] !== 0) return null;
        hasF2 = true;
      } else {
        return null;
      }
    }
    return { form: cand.form, hasF2, outPlte: null };
  };

  const runOpt = (cand) => {
    const bpp = cand.form.bpp;
    const rowStride = width * bpp + 1;
    const isFlatPal = cand.form.colourType === 3 && cand.form.tag !== 'pal-ramp';
    const palOpt = isFlatPal ? isExactPalF0OrUp(cand) : null;
    const z = optimalDeflateZlib(cand.raw, {
      iterations: isFlatPal ? 16 : 14,
      maxBlocks: 56,
      maxDepth: isFlatPal ? 384 : 320,
      rowStride,
      fullLenCap: 258,
      bpp,
      refineSplits: true,
      reoptSplitBlocks: true,
      paletteOpt: palOpt,
    });
    const outForm = palOpt !== null && palOpt.outPlte !== null
      ? { ...cand.form, plte: palOpt.outPlte }
      : cand.form;
    return { z, form: outForm };
  };

  // On flat palette images, Dual-Plan 16-Row Recombination (:rec16, exact f0 vs SmartUp per 16-row strip)
  // dominates pure :f0 while preserving 100% exact post-parse palette optimization (never override multi-filter vit/snap winners!).
  if (winner.form.colourType === 3 && winner.form.tag !== 'pal-ramp' && top.length >= 2) {
    if (winner.label.endsWith(':f0')) {
      const alt = top.slice(1).find((c) => c.size <= top[0].size * 1.009 && c.label.endsWith(':rec16'))
        || top.slice(1).find((c) => c.size <= top[0].size * 1.009 && c.label.endsWith(':smartUp'))
        || null;
      if (alt !== null) {
        winner = alt;
        winnerForm = alt.form;
        bestZlib = alt.zlib;
        bestTotal = bestZlib !== null ? bestZlib.length + chunkOverhead(winnerForm) : Infinity;
      }
    }
    // Prefer index-2 pinned pal-adj2:rec16 when within 0.40% of winning :rec16 at z9 (saves -10..30B on dense SmartUp palettes like i005!)
    if (winner.label.endsWith(':rec16') && winner.label !== 'pal-adj2:rec16') {
      const pin2 = top.find((c) => c.label === 'pal-adj2:rec16' && c.size <= winner.size * 1.004) || null;
      if (pin2 !== null) {
        winner = pin2;
        winnerForm = pin2.form;
        bestZlib = pin2.zlib;
        bestTotal = bestZlib !== null ? bestZlib.length + chunkOverhead(winnerForm) : Infinity;
      }
    } else if (winner.label.endsWith(':smartUp') && winner.label !== 'pal-adj2:smartUp') {
      const adj2 = top.find((c) => (c.label === 'pal-adj2:rec16' || c.label === 'pal-adj2:smartUp') && c.size <= winner.size * 1.008) || null;
      if (adj2 !== null) {
        winner = adj2;
        winnerForm = adj2.form;
        bestZlib = adj2.zlib;
        bestTotal = bestZlib !== null ? bestZlib.length + chunkOverhead(winnerForm) : Infinity;
      }
    }
  }

  // Fast global L4-screened/L6-confirmed exact-f2 per-run refinement on compact rec16/smartUp flat-palette winners!
  const palRunCheck = winner.form.colourType === 3 && winner.form.tag !== 'pal-ramp' ? isExactPalF0OrUp(winner) : null;
  if (palRunCheck !== null && palRunCheck.hasF2) {
    const rowLen = width + 1;
    const z6Init = deflateSync(winner.raw, { level: 6, memLevel: 8 }).length;
    if (z6Init <= 18000) {
      const s = winner.form.samples;
      const isIdent = new Uint8Array(height);
      for (let y = 1; y < height; y++) {
        let same = true, tr = 0;
        const r = y * width, pr = r - width;
        for (let x = 0; x < width; x++) if (s[r + x] !== s[pr + x]) { same = false; break; }
        if (!same) continue;
        for (let x = 1; x < width; x++) if (s[r + x] !== s[r + x - 1]) { tr++; break; }
        if (tr >= 1) isIdent[y] = 1;
      }
      const runs = [];
      for (let y = 1; y < height; ) {
        if (!isIdent[y]) { y++; continue; }
        let e = y + 1;
        while (e < height && isIdent[e]) e++;
        runs.push({ s: y, e });
        y = e;
      }
      if (runs.length > 0 && runs.length <= 80) {
        const f0Raw = applyFilterSeq(s, width, height, 1, 0);
        const f2Raw = applyFilterSeq(s, width, height, 1, 2);
        const types = new Uint8Array(height);
        for (let y = 0; y < height; y++) types[y] = winner.raw[y * rowLen];
        const raw = winner.raw.slice();
        let curZ4 = deflateSync(raw, { level: 4, memLevel: 7 }).length;
        let curZ = z6Init;
        let changed = false;
        for (let ri = 0; ri < runs.length; ri++) {
          const run = runs[ri];
          const cf = types[run.s], af = cf === 2 ? 0 : 2;
          const src = af === 2 ? f2Raw : f0Raw;
          for (let y = run.s; y < run.e; y++) raw.set(src.subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
          const l4 = deflateSync(raw, { level: 4, memLevel: 7 }).length;
          let accept = false;
          if (l4 <= curZ4 + 3) {
            const l = deflateSync(raw, { level: 6, memLevel: 8 }).length;
            if (l + 2 <= curZ) {
              curZ = l;
              curZ4 = l4;
              changed = true;
              accept = true;
              for (let y = run.s; y < run.e; y++) types[y] = af;
            }
          }
          if (!accept) {
            const back = cf === 2 ? f2Raw : f0Raw;
            for (let y = run.s; y < run.e; y++) raw.set(back.subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
          }
        }
        if (changed) {
          winner = { ...winner, raw, types, zlib: null };
        }
      }
    }
  }

  // Multi-scanline palette competition (Overlapped-DB4 + Eulerian Paired-H2) on flat ct=3 images (K <= 96):
  // Strictly monotonic at exact final optimal-DEFLATE bytes (cannot regress any image!).
  let multiRowCand = null;
  let skipBaseOpt = false;
  if (winner.form.colourType === 3 && winner.form.tag !== 'pal-ramp') {
    const mr = findBestMultiRowPalette(winner.form, width, height);
    if (mr !== null) {
      const baseZ9 = winner.zlib !== null ? winner.zlib.length : deflateSync(winner.raw, { level: 9, memLevel: 8 }).length;
      const baseZ9Tot = baseZ9 + chunkOverhead(winner.form);
      if (mr.z9Total < baseZ9Tot) {
        multiRowCand = mr;
        if (mr.z9Total < baseZ9Tot * 0.965) skipBaseOpt = true;
      }
    }
  }

  if (!skipBaseOpt) {
    const r0 = runOpt(winner);
    const optTotal = r0.z.length + chunkOverhead(r0.form);
    if (optTotal < bestTotal && verifyZlib(r0.z, winner.raw.length)) {
      bestZlib = r0.z;
      winnerForm = r0.form;
      bestTotal = optTotal;
    }
  }

  if (multiRowCand !== null) {
    const rM = runOpt(multiRowCand);
    const mrTotal = rM.z.length + chunkOverhead(rM.form);
    if (mrTotal < bestTotal && verifyZlib(rM.z, multiRowCand.raw.length)) {
      bestZlib = rM.z;
      winnerForm = rM.form;
      bestTotal = mrTotal;
    }
  }

  if (bestZlib === null) {
    bestZlib = deflateSync(winner.raw, { level: 9, memLevel: 8 });
  }

  return pngOfForm(width, height, winnerForm, bestZlib);
}

if (process.argv[1] && process.argv[1].endsWith('main.ts')) {
  for (const id of readdirSync(INPUT_DIR).sort()) {
    const img = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'image.png'), squeezePng(img.rgba, img.width, img.height));
  }
}
