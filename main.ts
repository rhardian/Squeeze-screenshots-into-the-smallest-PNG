import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync } from 'node:zlib';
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
  const top = screenCandidates(forms, width, height, 2);

  const chunkOverhead = (f) =>
    (f.plte === null ? 0 : 12 + f.plte.length) +
    (f.trns === null ? 0 : 12 + f.trns.length);

  let winner = top[0];
  let bestZlib = winner.zlib;
  let bestTotal = winner.size;

  const rawLen = winner.raw.length;
  const bpp = winner.form.bpp;
  const rowStride = width * bpp + 1;

  // Deterministic work budget tuned for ~19-23s local (~29-35s on 1-CPU 60s server container!)
  // Flat palette images (colourType === 3) are tiny (~1.5s) with 5-10x higher points-per-byte leverage!
  const isFlatPal = winner.form.colourType === 3;
  const iterations = isFlatPal ? 17 : rawLen <= 1000000 ? 12 : rawLen <= 2800000 ? 9 : 8;
  const maxDepth = isFlatPal ? 256 : rawLen <= 1000000 ? 192 : 144;
  const fullLenCap = isFlatPal ? 258 : bpp === 1 ? 48 : 14;
  const maxBlocks = isFlatPal ? 36 : 32;

  const optZlib = optimalDeflateZlib(winner.raw, {
    iterations,
    maxBlocks,
    maxDepth,
    rowStride,
    fullLenCap,
    bpp,
    refineSplits: true,
    reoptSplitBlocks: true,
  });
  const optTotal = optZlib.length + chunkOverhead(winner.form);
  if (optTotal < bestTotal && verifyZlib(optZlib, rawLen)) {
    bestZlib = optZlib;
    bestTotal = optTotal;
  }

  // On flat palette images, if 2nd distinct candidate is within 0.6% under zlib-9, verify under optimal DEFLATE
  if (isFlatPal && top.length >= 2 && top[1].size <= top[0].size * 1.006) {
    const c2 = top[1];
    const z2 = optimalDeflateZlib(c2.raw, {
      iterations: 9,
      maxBlocks: 28,
      maxDepth: 160,
      rowStride: width * c2.form.bpp + 1,
      fullLenCap: 64,
      bpp: c2.form.bpp,
      refineSplits: true,
      reoptSplitBlocks: false,
    });
    const tot2 = z2.length + chunkOverhead(c2.form);
    if (tot2 < bestTotal && verifyZlib(z2, c2.raw.length)) {
      winner = c2;
      bestZlib = z2;
      bestTotal = tot2;
    }
  }

  return pngOfForm(width, height, winner.form, bestZlib);
}

if (process.argv[1] && process.argv[1].endsWith('main.ts')) {
  for (const id of readdirSync(INPUT_DIR).sort()) {
    const img = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'image.png'), squeezePng(img.rgba, img.width, img.height));
  }
}
