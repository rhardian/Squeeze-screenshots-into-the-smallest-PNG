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
  let bestZlib = winner.zlib;
  let bestTotal = bestZlib !== null ? bestZlib.length + chunkOverhead(winner.form) : Infinity;

  const rawLen = winner.raw.length;
  const bpp = winner.form.bpp;
  const rowStride = width * bpp + 1;

  // Deterministic work budget powered by 64K Run-Bucket BT3 (~26-28s local -> ~39-42s on 60s 1-CPU server!)
  const isFlatPal = winner.form.colourType === 3;
  const iterations = isFlatPal ? 12 : 9;
  const maxDepth = isFlatPal ? 192 : 128;
  const fullLenCap = 258;
  const maxBlocks = 40;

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

  // On flat palette images where SmartUp didn't already win zlib-9, verify SmartUp within 1.2% under optimal DEFLATE!
  if (isFlatPal && top.length >= 2 && !winner.label.endsWith(':smartUp')) {
    const alt = top.slice(1).find((c) => c.size <= top[0].size * 1.012 && c.label.endsWith(':smartUp')) || null;
    if (alt !== null) {
      const z2 = optimalDeflateZlib(alt.raw, {
        iterations: 12,
        maxBlocks: 40,
        maxDepth: 192,
        rowStride: width * alt.form.bpp + 1,
        fullLenCap: 258,
        bpp: alt.form.bpp,
        refineSplits: true,
        reoptSplitBlocks: true,
      });
      const tot2 = z2.length + chunkOverhead(alt.form);
      if (tot2 < bestTotal && verifyZlib(z2, alt.raw.length)) {
        winner = alt;
        bestZlib = z2;
        bestTotal = tot2;
      }
    }
  }

  if (bestZlib === null) {
    bestZlib = deflateSync(winner.raw, { level: 9, memLevel: 9 });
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
