import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';
import { decodePng, pngOfForm } from './png.mjs';
import { formsOf } from './color.mjs';
import { screenCandidates } from './filter.mjs';
import { optimalDeflateZlib } from './deflate.mjs';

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

  const r0 = runOpt(winner);
  const optTotal = r0.z.length + chunkOverhead(r0.form);
  if (optTotal < bestTotal && verifyZlib(r0.z, winner.raw.length)) {
    bestZlib = r0.z;
    winnerForm = r0.form;
    bestTotal = optTotal;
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
