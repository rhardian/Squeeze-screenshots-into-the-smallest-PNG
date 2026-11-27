import { inflateSync } from 'node:zlib';

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TABLE = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[n] = c;
}

export function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

export function adler32(bytes) {
  let a = 1;
  let b = 0;
  const n = bytes.length;
  for (let i = 0; i < n; ) {
    const end = i + 5552 < n ? i + 5552 : n;
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

export function pngOf(chunks) {
  let size = 8;
  for (let k = 0; k < chunks.length; k++) size += 12 + chunks[k][1].length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = 8;
  for (let k = 0; k < chunks.length; k++) {
    const type = chunks[k][0];
    const data = chunks[k][1];
    const len = data.length;
    view.setUint32(at, len);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + len, crc32(out, at + 4, at + 8 + len));
    at += 12 + len;
  }
  return out;
}

export function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

export function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/** Fast specialized row filter into out[outOff .. outOff + stride). */
export function filterRowFast(type, samples, curOff, prevOff, stride, bpp, out, outOff) {
  if (type === 0) {
    out.set(samples.subarray(curOff, curOff + stride), outOff);
    return;
  }
  if (type === 1) {
    for (let i = 0; i < bpp; i++) out[outOff + i] = samples[curOff + i];
    for (let i = bpp; i < stride; i++) out[outOff + i] = (samples[curOff + i] - samples[curOff + i - bpp]) & 0xff;
    return;
  }
  if (type === 2) {
    if (prevOff < 0) {
      out.set(samples.subarray(curOff, curOff + stride), outOff);
    } else {
      for (let i = 0; i < stride; i++) out[outOff + i] = (samples[curOff + i] - samples[prevOff + i]) & 0xff;
    }
    return;
  }
  if (type === 3) {
    if (prevOff < 0) {
      for (let i = 0; i < bpp; i++) out[outOff + i] = samples[curOff + i];
      for (let i = bpp; i < stride; i++) out[outOff + i] = (samples[curOff + i] - (samples[curOff + i - bpp] >>> 1)) & 0xff;
    } else {
      for (let i = 0; i < bpp; i++) out[outOff + i] = (samples[curOff + i] - (samples[prevOff + i] >>> 1)) & 0xff;
      for (let i = bpp; i < stride; i++) {
        out[outOff + i] = (samples[curOff + i] - ((samples[curOff + i - bpp] + samples[prevOff + i]) >>> 1)) & 0xff;
      }
    }
    return;
  }
  // type === 4 (Paeth)
  if (prevOff < 0) {
    for (let i = 0; i < bpp; i++) out[outOff + i] = samples[curOff + i];
    for (let i = bpp; i < stride; i++) out[outOff + i] = (samples[curOff + i] - samples[curOff + i - bpp]) & 0xff;
  } else {
    for (let i = 0; i < bpp; i++) out[outOff + i] = (samples[curOff + i] - samples[prevOff + i]) & 0xff;
    for (let i = bpp; i < stride; i++) {
      const a = samples[curOff + i - bpp];
      const b = samples[prevOff + i];
      const c = samples[prevOff + i - bpp];
      const p = a + b - c;
      let pa = p - a; if (pa < 0) pa = -pa;
      let pb = p - b; if (pb < 0) pb = -pb;
      let pc = p - c; if (pc < 0) pc = -pc;
      const pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
      out[outOff + i] = (samples[curOff + i] - pred) & 0xff;
    }
  }
}

export function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0, height = 0, colourType = 6;
  let palette = null, trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const t0 = bytes[at + 4], t1 = bytes[at + 5], t2 = bytes[at + 6], t3 = bytes[at + 7];
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (t0 === 73 && t1 === 72 && t2 === 68 && t3 === 82) { // IHDR
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
    } else if (t0 === 80 && t1 === 76 && t2 === 84 && t3 === 69) { // PLTE
      palette = data;
    } else if (t0 === 116 && t1 === 82 && t2 === 78 && t3 === 83) { // tRNS
      trns = data;
    } else if (t0 === 73 && t1 === 68 && t2 === 65 && t3 === 84) { // IDAT
      idat.push(data);
    } else if (t0 === 73 && t1 === 69 && t2 === 78 && t3 === 68) { // IEND
      break;
    }
  }
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const src = y * (stride + 1) + 1;
    const ft = raw[src - 1];
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        const pr = a + b - c;
        const pa = pr > a ? pr - a : a - pr;
        const pb = pr > b ? pr - b : b - pr;
        const pc = pr > c ? pr - c : c - pr;
        samples[o + i] = raw[src + i] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
      }
    }
  }
  if (colourType === 6) return { width, height, rgba: samples };
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = palette[e * 3];
      rgba[d + 1] = palette[e * 3 + 1];
      rgba[d + 2] = palette[e * 3 + 2];
      rgba[d + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
  }
  return { width, height, rgba };
}
