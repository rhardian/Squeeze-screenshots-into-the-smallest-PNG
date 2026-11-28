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
    const isFlatPal = cand.form.colourType === 3;
    const palOpt = isExactPalF0OrUp(cand);
    const z = optimalDeflateZlib(cand.raw, {
      iterations: isFlatPal ? 16 : 14,
      maxBlocks: 40,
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

  const r0 = runOpt(winner);
  const optTotal = r0.z.length + chunkOverhead(r0.form);
  if (optTotal < bestTotal && verifyZlib(r0.z, winner.raw.length)) {
    bestZlib = r0.z;
    winnerForm = r0.form;
    bestTotal = optTotal;
  }

  // On flat palette images where SmartUp didn't already win zlib-9, verify SmartUp within 1.2% under optimal DEFLATE!
  if (winner.form.colourType === 3 && top.length >= 2 && !winner.label.endsWith(':smartUp')) {
    const alt = top.slice(1).find((c) => c.size <= top[0].size * 1.012 && c.label.endsWith(':smartUp')) || null;
    if (alt !== null) {
      const r2 = runOpt(alt);
      const tot2 = r2.z.length + chunkOverhead(r2.form);
      if (tot2 < bestTotal && verifyZlib(r2.z, alt.raw.length)) {
        winner = alt;
        winnerForm = r2.form;
        bestZlib = r2.z;
        bestTotal = tot2;
      }
    }
  }

  if (bestZlib === null) {
    bestZlib = deflateSync(winner.raw, { level: 9, memLevel: 9 });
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
