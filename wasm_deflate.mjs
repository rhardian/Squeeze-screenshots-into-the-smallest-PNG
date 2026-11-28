/**
 * Pure-JS Programmatic WebAssembly + SIMD128 Engine for Optimal DEFLATE:
 *  1. `matchLenSimd`: 16-byte SIMD128 (`v128.load` + `i8x16.eq` + `i8x16.bitmask` + `i32.ctz`) match extension.
 *  2. `buildCacheWasm`: Hybrid 64K Run-Bucket BT3 + Short-Distance HC3 + Multi-Stride (`d=1,2,bpp,2*bpp`,
 *     `k*rowStride (k=1..6)`, `rowStride ± bpp`) **30-Bucket Distance-Aware Match Finder** sorted descending by
 *     `maxL` per position for exact O(maxL_0) Bucket-Match DP relaxation!
 *  3. `parseDpWasm`: Fixed-point `i32` (scale 256 -> 1/256-bit precision, 100% deterministic!) Shortest-Path DP
 *     over ALL 30 distance buckets at FULL lengths `3..258` with in-WASM backtracking + frequency counting!
 *
 * Zero external dependencies, zero precompiled binaries — 100% transparent readable JS bytecode builder.
 */

// --- Minimal clean WebAssembly + SIMD128 bytecode builder ---
const T_I32 = 0x7f;
const T_V128 = 0x7b;
const T_VOID = 0x40;

const OP = {
  block: 0x02, loop: 0x03, if: 0x04, else: 0x05, end: 0x0b,
  br: 0x0c, br_if: 0x0d, return: 0x0f, call: 0x10, drop: 0x1a,
  local_get: 0x20, local_set: 0x21, local_tee: 0x22,
  i32_load: 0x28, i32_load8_u: 0x2d, i32_load16_u: 0x2f,
  i32_store: 0x36, i32_store8: 0x3a, i32_store16: 0x3b,
  i32_const: 0x41,
  i32_eqz: 0x45, i32_eq: 0x46, i32_ne: 0x47,
  i32_lt_s: 0x48, i32_lt_u: 0x49, i32_gt_s: 0x4a, i32_gt_u: 0x4b,
  i32_le_s: 0x4c, i32_le_u: 0x4d, i32_ge_s: 0x4e, i32_ge_u: 0x4f,
  i32_ctz: 0x68, i32_add: 0x6a, i32_sub: 0x6b, i32_mul: 0x6c,
  i32_and: 0x71, i32_or: 0x72, i32_xor: 0x73,
  i32_shl: 0x74, i32_shr_s: 0x75, i32_shr_u: 0x76,
};

function uleb(v) {
  const out = [];
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb(v) {
  const out = [];
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}

function strBytes(s) {
  const out = [s.length];
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
  return out;
}

function section(id, body) {
  return [id, ...uleb(body.length), ...body];
}

class FuncBuilder {
  constructor(paramNames) {
    this.locals = new Map();
    this.nextLocal = 0;
    for (const p of paramNames) this.locals.set(p, this.nextLocal++);
    this.paramCount = this.nextLocal;
    this.i32Locals = 0;
    this.v128Locals = 0;
    this.code = [];
  }
  def(...names) {
    if (this.v128Locals > 0) throw new Error('def i32 after defV128');
    for (const n of names) {
      if (this.locals.has(n)) throw new Error(`dup local ${n}`);
      this.locals.set(n, this.nextLocal++);
      this.i32Locals++;
    }
    return this;
  }
  defV128(...names) {
    for (const n of names) {
      if (this.locals.has(n)) throw new Error(`dup local ${n}`);
      this.locals.set(n, this.nextLocal++);
      this.v128Locals++;
    }
    return this;
  }
  idx(n) {
    const i = this.locals.get(n);
    if (i === undefined) throw new Error(`unknown local ${n}`);
    return i;
  }
  emit(...bytes) { for (let i = 0; i < bytes.length; i++) this.code.push(bytes[i]); return this; }
  c(v) { this.code.push(OP.i32_const, ...sleb(v | 0)); return this; }
  get(n) { this.code.push(OP.local_get, ...uleb(this.idx(n))); return this; }
  set(n) { this.code.push(OP.local_set, ...uleb(this.idx(n))); return this; }
  tee(n) { this.code.push(OP.local_tee, ...uleb(this.idx(n))); return this; }
  load32(off = 0) { this.code.push(OP.i32_load, 2, ...uleb(off)); return this; }
  load16u(off = 0) { this.code.push(OP.i32_load16_u, 1, ...uleb(off)); return this; }
  load8u(off = 0) { this.code.push(OP.i32_load8_u, 0, ...uleb(off)); return this; }
  store32(off = 0) { this.code.push(OP.i32_store, 2, ...uleb(off)); return this; }
  store16(off = 0) { this.code.push(OP.i32_store16, 1, ...uleb(off)); return this; }
  v128Load(off = 0) { this.code.push(0xfd, 0x00, 0, ...uleb(off)); return this; }
  v128Store(off = 0) { this.code.push(0xfd, 0x0b, 0, ...uleb(off)); return this; }
  v128Const(bytes16) { this.code.push(0xfd, 0x0c, ...bytes16); return this; }
  i32x4Splat() { this.code.push(0xfd, 0x11); return this; }
  i8x16Eq() { this.code.push(0xfd, 0x23); return this; }
  i32x4LtS() { this.code.push(0xfd, 0x39); return this; }
  v128Or() { this.code.push(0xfd, 0x50); return this; }
  v128Bitselect() { this.code.push(0xfd, 0x52); return this; }
  v128AnyTrue() { this.code.push(0xfd, 0x53); return this; }
  i8x16Bitmask() { this.code.push(0xfd, 0x64); return this; }
  i32x4Add() { this.code.push(0xfd, 0xae, 0x01); return this; }
  i32x4MaxS() { this.code.push(0xfd, 0xb8, 0x01); return this; }
  i32x4ExtractLane(lane) { this.code.push(0xfd, 0x1b, lane); return this; }
  block(t = T_VOID) { this.code.push(OP.block, t); return this; }
  loop(t = T_VOID) { this.code.push(OP.loop, t); return this; }
  if_(t = T_VOID) { this.code.push(OP.if, t); return this; }
  else_() { this.code.push(OP.else); return this; }
  end() { this.code.push(OP.end); return this; }
  br(d) { this.code.push(OP.br, ...uleb(d)); return this; }
  brIf(d) { this.code.push(OP.br_if, ...uleb(d)); return this; }
  call(fnIdx) { this.code.push(OP.call, ...uleb(fnIdx)); return this; }
  add() { this.code.push(OP.i32_add); return this; }
  sub() { this.code.push(OP.i32_sub); return this; }
  mul() { this.code.push(OP.i32_mul); return this; }
  and() { this.code.push(OP.i32_and); return this; }
  or() { this.code.push(OP.i32_or); return this; }
  xor() { this.code.push(OP.i32_xor); return this; }
  shl() { this.code.push(OP.i32_shl); return this; }
  shrU() { this.code.push(OP.i32_shr_u); return this; }
  shrS() { this.code.push(OP.i32_shr_s); return this; }
  ctz() { this.code.push(OP.i32_ctz); return this; }
  eqz() { this.code.push(OP.i32_eqz); return this; }
  eq() { this.code.push(OP.i32_eq); return this; }
  ne() { this.code.push(OP.i32_ne); return this; }
  ltS() { this.code.push(OP.i32_lt_s); return this; }
  ltU() { this.code.push(OP.i32_lt_u); return this; }
  gtS() { this.code.push(OP.i32_gt_s); return this; }
  leS() { this.code.push(OP.i32_le_s); return this; }
  geS() { this.code.push(OP.i32_ge_s); return this; }
  ret() { this.code.push(OP.return); return this; }

  // Helper: i32 array read/write at byte base + index*4
  arr32Get(base, idxFn) { this.c(base); idxFn(); this.c(2).shl().add().load32(); return this; }
  arr32Set(base, idxFn, valFn) { this.c(base); idxFn(); this.c(2).shl().add(); valFn(); this.store32(); return this; }

  finish() {
    const groups = [];
    if (this.i32Locals > 0) groups.push([...uleb(this.i32Locals), T_I32]);
    if (this.v128Locals > 0) groups.push([...uleb(this.v128Locals), T_V128]);
    const localDecl = [groups.length, ...groups.flat()];
    const body = [...localDecl, ...this.code, OP.end];
    return [...uleb(body.length), ...body];
  }
}

// --- Fixed WASM memory offsets (all 4-byte aligned, static tables < 1.8 MB) ---
export const OFF_DIST_SYM = 0;         // u8[32769]
export const OFF_LEN_SYM = 36864;      // u16[259]
export const OFF_LEN_EXTRA = 37888;    // u8[259]
export const OFF_DIST_EBITS = 38400;   // u8[30]
export const OFF_LL_COST = 38912;      // i32[286] (scale 256)
export const OFF_D_COST = 40448;       // i32[30]  (scale 256)
export const OFF_LEN_TC = 40960;       // i32[259] (scale 256)
export const OFF_DIST_TC = 42496;      // i32[30]  (scale 256)
export const OFF_LL_FREQ = 43008;      // i32[286]
export const OFF_D_FREQ = 44544;       // i32[30]
export const OFF_BEST_L = 45056;       // i32[32]
export const OFF_BEST_D = 45312;       // i32[32] (ends 45440)
export const OFF_EB_MAXL = 45440;      // i32[16] (45440..45504 < OFF_TMP_PK=45568)
export const OFF_TMP_PK = 45568;       // i32[32]
export const OFF_LAST_R258 = 46080;    // i32[256]
export const OFF_LAST_R3 = 47104;      // i32[256]
export const OFF_BT_HEAD = 49152;      // i32[196608] (64K hash + 64K RUN4 + 64K RUN3 = 786,432B)
export const OFF_BT_SON = 835584;      // i32[131072] (65536*2*4 = 524,288B)
export const OFF_HC_HEAD = 1359872;    // i32[65536]  (262,144B) — 3-byte HC3
export const OFF_HC_PREV = 1622016;    // i32[32768]  (131,072B) — 3-byte HC3 prev
export const OFF_HC4_HEAD = 1753088;   // i32[65536]  (262,144B) — 4-byte HC4 (shoots past 3B collisions!)
export const OFF_HC4_PREV = 2015232;   // i32[32768]  (131,072B) — 4-byte HC4 prev
export const OFF_LAST_BPP258 = 2146304;// i32[65536]  (262,144B) — O(1) most recent sb>=258 pos per 4B hash!
export const OFF_DYN_BASE = 2408448;   // dynamic workspace starts here (~2.30 MiB)

const WIN_SIZE = 32768;
const WIN_MASK = 32767;
const SON_MASK = 65535;
const HASH_MASK = 65535;
const RUN4_OFFSET = 65536;
const RUN3_OFFSET = 131072;
const BT_HEAD_COUNT = 196608;
const UNIFORM_SKIP_FLAG = 1 << 29;
export const COST_SCALE = 256;
const INF_COST = 0x60000000;

/**
 * Function 0: matchLenSimd(pA, pB, startL, maxL) -> l
 * Compares bytes at linear memory addresses `pA + l` and `pB + l` for `l in [startL .. maxL)`
 * using 16-byte SIMD128 `v128.load` + `i8x16.eq` + `i8x16.bitmask` + `i32.ctz`!
 * Caller ensures at least 16 zero-padded guard bytes after `dataEnd`.
 */
function buildMatchLenSimd() {
  const f = new FuncBuilder(['pA', 'pB', 'l', 'maxL']);
  f.def('mask', 'lim16');
  // lim16 = maxL - 16
  f.get('maxL').c(16).sub().set('lim16');
  // Fast 16-byte SIMD loop while l <= lim16
  f.block().loop();
  f.get('l').get('lim16').gtS().brIf(1);
  f.get('pA').get('l').add().v128Load(0);
  f.get('pB').get('l').add().v128Load(0);
  f.i8x16Eq().i8x16Bitmask().tee('mask');
  f.c(0xffff).ne().if_();
  // Found mismatch inside this 16-byte lane: return l + ctz((~mask) & 0xffff)
  f.get('l').get('mask').c(0xffff).xor().ctz().add().ret();
  f.end();
  f.get('l').c(16).add().set('l');
  f.br(0);
  f.end().end();

  // Final SIMD chunk when l < maxL (safe thanks to >=16 guard bytes past dataEnd!)
  f.get('l').get('maxL').ltS().if_();
  f.get('pA').get('l').add().v128Load(0);
  f.get('pB').get('l').add().v128Load(0);
  f.i8x16Eq().i8x16Bitmask().c(0xffff).xor().ctz();
  f.get('l').add().tee('l');
  f.get('maxL').gtS().if_();
  f.get('maxL').set('l');
  f.end();
  f.end();

  f.get('l');
  return f.finish();
}

/**
 * Function 1: buildCacheWasm(dataOff, totalLen, histLen, maxDepth, hcSteps, rowStride, bpp,
 *                            sameOff, sameBppOff, matchStartOff, matchesOff, matchesCap) -> mLen (or -1 if overflow)
 *
 * Hybrid 64K Run-Bucket BT3 + Short-Distance HC3 + Multi-Stride 30-Bucket Match Finder!
 * At every position in [histLen .. totalLen):
 *  - Emits exact UNIFORM_SKIP_FLAG on interior >=264 d=1 / d=bpp runs (proven 0.0B loss, massive speedup!).
 *  - Walks 64K Run-Bucket BT3 (depth=maxDepth) recording best match per dsym (0..29)!
 *  - Walks short 64K HC3 (steps=hcSteps) to catch any diverged short-distance bucket matches!
 *  - Probes k*rowStride (k=1..6) and rowStride±bpp!
 *  - Sorts the <=30 bucket matches DESCENDING by maxL for O(maxL_0) exact Bucket-Match DP!
 */
function buildCacheWasmFunc(fnMatchLen) {
  const f = new FuncBuilder([
    'dataOff', 'totalLen', 'histLen', 'maxDepth', 'hcSteps', 'hc4Steps', 'rowStride', 'bpp',
    'sameOff', 'sameBppOff', 'matchStartOff', 'matchesOff', 'matchesCap',
  ]);
  f.def(
    'i', 'pos', 'rel', 'blockLen', 'mLen', 'maxA', 'b0', 'b1', 'b2', 'b3', 'sRaw', 'curSame', 'minPos',
    'sbRaw', 'sb', 'pDist', 'canSkip', 'h', 'baseSkip', 'cur', 'ptr0', 'ptr1', 'len0', 'len1',
    'depth', 'l', 'cSlot', 'dist', 'ds', 'curB', 'prev258', 'prevR3', 'h3', 'h4', 'steps', 'p',
    'k', 'd', 'cnt', 'a', 'b', 'v', 'vl', 'pk', 'isRun', 'isRun3', 'maxBestL', 'tmp', 'w4', 'w3', 'bMask'
  );
  f.defV128('vNeg1', 'vZero');

  // blockLen = totalLen - histLen
  f.get('totalLen').get('histLen').sub().set('blockLen');

  // 1. Compute sameArr[0..totalLen-1] (u16 at sameOff)
  f.get('totalLen').c(0).gtS().if_();
  // sameArr[totalLen - 1] = 1
  f.get('sameOff').get('totalLen').c(1).sub().c(1).shl().add().c(1).store16();
  f.get('totalLen').c(2).sub().set('i');
  f.block().loop();
  f.get('i').c(0).ltS().brIf(1);
  f.get('dataOff').get('i').add().load8u();
  f.get('dataOff').get('i').add().load8u(1);
  f.eq().if_();
  f.get('sameOff').get('i').c(1).add().c(1).shl().add().load16u().c(1).add().tee('sRaw');
  f.c(520).gtS().if_().c(520).set('sRaw').end();
  f.get('sameOff').get('i').c(1).shl().add().get('sRaw').store16();
  f.else_();
  f.get('sameOff').get('i').c(1).shl().add().c(1).store16();
  f.end();
  f.get('i').c(1).sub().set('i');
  f.br(0);
  f.end().end();
  f.end();

  // 2. Compute sameBpp[0..totalLen-1] when bpp > 1
  f.get('bpp').c(1).gtS().if_();
  // zero 0..bpp-1
  f.c(0).set('i');
  f.block().loop();
  f.get('i').get('bpp').geS().brIf(1);
  f.get('sameBppOff').get('i').c(1).shl().add().c(0).store16();
  f.get('i').c(1).add().set('i');
  f.br(0);
  f.end().end();
  // backward pass totalLen-1 .. bpp
  f.get('totalLen').c(1).sub().set('i');
  f.block().loop();
  f.get('i').get('bpp').ltS().brIf(1);
  f.get('dataOff').get('i').add().load8u();
  f.get('dataOff').get('i').add().get('bpp').sub().load8u();
  f.eq().if_();
  f.get('i').c(1).add().get('totalLen').ltS().if_();
  f.get('sameBppOff').get('i').c(1).add().c(1).shl().add().load16u().c(1).add().tee('sRaw');
  f.c(520).gtS().if_().c(520).set('sRaw').end();
  f.else_().c(1).set('sRaw').end();
  f.get('sameBppOff').get('i').c(1).shl().add().get('sRaw').store16();
  f.else_();
  f.get('sameBppOff').get('i').c(1).shl().add().c(0).store16();
  f.end();
  f.get('i').c(1).sub().set('i');
  f.br(0);
  f.end().end();
  f.end();

  // 3. SIMD128 4-wide fill static hash/BST/HC/lastRun arrays with -1 (all counts are multiples of 4)
  f.c(-1).i32x4Splat().set('vNeg1');
  f.c(0).i32x4Splat().set('vZero');
  const fillNeg1 = (base, count) => {
    f.c(base).set('i');
    f.block().loop();
    f.get('i').c(base + count * 4).geS().brIf(1);
    f.get('i').get('vNeg1').v128Store(0);
    f.get('i').c(16).add().set('i');
    f.br(0);
    f.end().end();
  };
  fillNeg1(OFF_BT_HEAD, BT_HEAD_COUNT);
  fillNeg1(OFF_BT_SON, 131072);
  fillNeg1(OFF_HC_HEAD, 65536);
  fillNeg1(OFF_HC_PREV, 32768);
  fillNeg1(OFF_HC4_HEAD, 65536);
  fillNeg1(OFF_HC4_PREV, 32768);
  fillNeg1(OFF_LAST_BPP258, 65536);
  fillNeg1(OFF_LAST_R258, 256);
  fillNeg1(OFF_LAST_R3, 256);

  // Helper to update bestL[ds]/bestD[ds] given dist and l
  const updateBucket = () => {
    f.c(OFF_DIST_SYM).get('dist').add().load8u().set('ds');
    f.c(OFF_BEST_L).get('ds').c(2).shl().add().load32().set('curB');
    f.get('l').get('curB').gtS().if_();
    f.c(OFF_BEST_L).get('ds').c(2).shl().add().get('l').store32();
    f.c(OFF_BEST_D).get('ds').c(2).shl().add().get('dist').store32();
    f.get('bMask').c(1).get('ds').shl().or().set('bMask');
    f.get('l').get('maxBestL').gtS().if_().get('l').set('maxBestL').end();
    f.end();
  };

  // Helper to compute 3-byte multiplicative hash h3 from b0, b1, b2
  const calcH3 = () => {
    f.get('b0').c(16).shl().get('b1').c(8).shl().or().get('b2').or();
    f.c(2654435761 | 0).mul().c(16).shrU().c(HASH_MASK).and();
    return f;
  };

  // Helper to compute 4-byte unaligned u32 word w4 & multiplicative hash h4
  const calcH4 = () => {
    f.get('dataOff').get('pos').add().load32(0).tee('w4');
    f.c(2654435761 | 0).mul().c(16).shrU().c(HASH_MASK).and().set('h4');
  };

  // Helper to insert pos into HC3 (only if hcSteps > 0)
  const insertHC3 = () => {
    f.get('hcSteps').c(0).gtS().if_();
    f.c(OFF_HC_PREV).get('pos').c(WIN_MASK).and().c(2).shl().add();
    f.c(OFF_HC_HEAD).get('h3').c(2).shl().add().load32();
    f.store32();
    f.c(OFF_HC_HEAD).get('h3').c(2).shl().add().get('pos').store32();
    f.end();
  };

  // Helper to insert pos into HC4 (only if hc4Steps > 0 && maxA >= 4)
  const insertHC4 = () => {
    f.get('hc4Steps').c(0).gtS().get('maxA').c(4).geS().and().if_();
    f.c(OFF_HC4_PREV).get('pos').c(WIN_MASK).and().c(2).shl().add();
    f.c(OFF_HC4_HEAD).get('h4').c(2).shl().add().load32();
    f.store32();
    f.c(OFF_HC4_HEAD).get('h4').c(2).shl().add().get('pos').store32();
    f.end();
  };

  // 4. History warmup loop: pos = 0 .. histLen - 1
  f.c(0).set('pos');
  f.block().loop();
  f.get('pos').get('histLen').geS().brIf(1);
  f.get('totalLen').get('pos').sub().tee('maxA');
  f.c(258).gtS().if_().c(258).set('maxA').end();
  f.get('maxA').c(3).geS().if_();
  f.get('dataOff').get('pos').add().load8u().set('b0');
  f.get('dataOff').get('pos').add().load8u(1).set('b1');
  f.get('dataOff').get('pos').add().load8u(2).set('b2');
  calcH3().set('h3');
  f.get('sameOff').get('pos').c(1).shl().add().load16u().set('sRaw');
  f.get('sRaw').c(258).gtS().if_().c(258).set('curSame').else_().get('sRaw').set('curSame').end();
  f.get('curSame').c(3).geS().if_();
  f.c(OFF_LAST_R3).get('b0').c(2).shl().add().get('pos').store32();
  f.end();

  // Check if skip (curSame === 258 or sameBpp >= 258)
  f.c(0).set('canSkip');
  f.get('curSame').c(258).eq().if_();
  f.c(OFF_LAST_R258).get('b0').c(2).shl().add().get('pos').store32();
  f.c(1).set('canSkip');
  f.else_();
  f.get('bpp').c(1).gtS().if_();
  f.get('sameBppOff').get('pos').c(1).shl().add().load16u().c(258).geS().if_();
  f.get('maxA').c(4).geS().if_();
  calcH4();
  f.c(OFF_LAST_BPP258).get('h4').c(2).shl().add().get('pos').store32();
  f.end();
  f.c(1).set('canSkip');
  f.end();
  f.end();
  f.end();

  f.get('canSkip').eqz().if_();
  // Insert into HC3 & HC4
  insertHC3();
  f.get('hc4Steps').c(0).gtS().get('maxA').c(4).geS().and().if_();
  calcH4();
  insertHC4();
  f.end();
  // Select BT3 bucket
  f.get('curSame').c(4).geS().if_();
  f.c(RUN4_OFFSET).get('b0').c(8).shl().add().get('curSame').c(4).sub().add().set('h');
  f.get('curSame').get('maxA').ltS().if_().get('curSame').set('baseSkip').else_().get('maxA').set('baseSkip').end();
  f.else_();
  f.get('curSame').c(3).eq().get('maxA').c(4).geS().and().if_();
  f.c(RUN3_OFFSET).get('b0').c(8).shl().add().get('dataOff').get('pos').add().load8u(3).add().set('h');
  f.c(4).set('baseSkip');
  f.else_();
  f.get('h3').set('h');
  f.c(0).set('baseSkip');
  f.end();
  f.end();

  // BT3 insert (warmup, no match emission)
  f.c(OFF_BT_HEAD).get('h').c(2).shl().add().load32().set('cur');
  f.c(OFF_BT_HEAD).get('h').c(2).shl().add().get('pos').store32();
  f.get('pos').c(SON_MASK).and().c(3).shl().set('ptr0'); // byte offset into BT_SON: (pos&SON_MASK)*8
  f.get('ptr0').c(4).add().set('ptr1');
  f.get('baseSkip').set('len0');
  f.get('baseSkip').set('len1');
  f.get('pos').c(WIN_SIZE).sub().tee('minPos');
  f.c(0).ltS().if_().c(0).set('minPos').end();
  f.get('maxDepth').c(2).shrU().set('depth');

  f.block().loop();
  f.get('cur').get('minPos').ltS().get('depth').c(0).leS().or().brIf(1);
  f.get('depth').c(1).sub().set('depth');
  f.get('len0').get('len1').ltS().if_().get('len0').set('l').else_().get('len1').set('l').end();
  f.get('dataOff').get('cur').add().get('dataOff').get('pos').add().get('l').get('maxA').call(fnMatchLen).set('l');
  f.get('l').get('maxA').eq().if_();
  f.get('cur').c(SON_MASK).and().c(3).shl().set('cSlot');
  f.c(OFF_BT_SON).get('ptr0').add().c(OFF_BT_SON).get('cSlot').add().load32().store32();
  f.c(OFF_BT_SON).get('ptr1').add().c(OFF_BT_SON).get('cSlot').add().load32(4).store32();
  f.c(-1).set('ptr0');
  f.br(2);
  f.end();
  f.get('dataOff').get('cur').add().get('l').add().load8u();
  f.get('dataOff').get('pos').add().get('l').add().load8u();
  f.ltU().if_();
  f.c(OFF_BT_SON).get('ptr0').add().get('cur').store32();
  f.get('cur').c(SON_MASK).and().c(3).shl().c(4).add().set('ptr0');
  f.c(OFF_BT_SON).get('ptr0').add().load32().set('cur');
  f.get('l').set('len0');
  f.else_();
  f.c(OFF_BT_SON).get('ptr1').add().get('cur').store32();
  f.get('cur').c(SON_MASK).and().c(3).shl().set('ptr1');
  f.c(OFF_BT_SON).get('ptr1').add().load32().set('cur');
  f.get('l').set('len1');
  f.end();
  f.br(0);
  f.end().end();

  f.get('ptr0').c(-1).ne().if_();
  f.c(OFF_BT_SON).get('ptr0').add().c(-1).store32();
  f.c(OFF_BT_SON).get('ptr1').add().c(-1).store32();
  f.end();
  f.end(); // !canSkip
  f.end(); // maxA >= 3
  f.get('pos').c(1).add().set('pos');
  f.br(0);
  f.end().end();

  // 5. Main block loop: pos = histLen .. totalLen - 1
  f.c(0).set('mLen');
  f.get('histLen').set('pos');
  f.block().loop();
  f.get('pos').get('totalLen').geS().brIf(1);
  f.get('pos').get('histLen').sub().set('rel');
  // matchStart[rel] = mLen
  f.get('matchStartOff').get('rel').c(2).shl().add().get('mLen').store32();

  // Wrap per-position body in a block so `br 0` acts like `continue`!
  f.block();
  f.get('totalLen').get('pos').sub().tee('maxA');
  f.c(258).gtS().if_().c(258).set('maxA').end();
  f.get('maxA').c(3).ltS().brIf(0);

  f.get('dataOff').get('pos').add().load8u().set('b0');
  f.get('sameOff').get('pos').c(1).shl().add().load16u().set('sRaw');
  f.get('sRaw').c(258).gtS().if_().c(258).set('curSame').else_().get('sRaw').set('curSame').end();
  f.get('pos').c(WIN_SIZE).sub().tee('minPos');
  f.c(0).ltS().if_().c(0).set('minPos').end();

  // Check overflow margin (32 slots)
  f.get('mLen').c(32).add().get('matchesCap').gtS().if_();
  f.c(-1).ret();
  f.end();

  // --- Fast path 1: curSame === 258 (uniform single-byte run -> Dual-Stride 258-Streak: emit BOTH d=1 AND d=bpp!) ---
  f.get('curSame').c(258).eq().if_();
  f.get('pos').c(0).gtS().if_();
  f.get('dataOff').get('pos').add().c(1).sub().load8u().get('b0').eq().if_();
  // Asymmetric 258-Tail (272 = 258 + 14B tail alignment margin): lets DP align end of uniform run into any trailing match!
  f.c(0).set('canSkip');
  f.get('sRaw').c(272).geS().get('rel').c(2).geS().and().if_();
  f.get('dataOff').get('pos').add().c(2).sub().load8u().get('b0').eq().if_();
  f.get('bpp').c(1).eq().if_();
  f.c(UNIFORM_SKIP_FLAG).set('canSkip');
  f.else_();
  f.get('rel').get('bpp').c(2).add().geS().if_();
  f.get('sameBppOff').get('pos').c(1).shl().add().load16u().c(272).geS().if_();
  f.c(UNIFORM_SKIP_FLAG).set('canSkip');
  f.end();
  f.end();
  f.end();
  f.end();
  f.end();
  // packMatch(1, 258, canSkip): dsym=0, dist-1=0, len=258 -> canSkip | 258
  f.get('matchesOff').get('mLen').c(2).shl().add().get('canSkip').c(258).or().store32();
  f.get('mLen').c(1).add().set('mLen');
  // Dual-Stride 258-Streak: when bpp > 1 and sameBpp[pos] >= 258, ALSO emit d = bpp (lets DP collapse ds=0 into ds=bpp-1!)
  f.get('bpp').c(1).gtS().get('pos').get('bpp').geS().and().if_();
  f.get('sameBppOff').get('pos').c(1).shl().add().load16u().c(258).geS().if_();
  // Also require canSkip safe for bpp stride (if canSkip set, check rel >= bpp+2 & sameBpp[pos-2]>=266, else emit flags=0? Wait: UNIFORM_SKIP only jumps +258 which is valid as long as sameBpp[pos]>=258!)
  f.c(OFF_DIST_SYM).get('bpp').add().load8u().c(24).shl();
  f.get('bpp').c(1).sub().c(9).shl().or().c(258).or().get('canSkip').or().set('pk');
  f.get('matchesOff').get('mLen').c(2).shl().add().get('pk').store32();
  f.get('mLen').c(1).add().set('mLen');
  f.end();
  f.end();
  f.c(OFF_LAST_R258).get('b0').c(2).shl().add().get('pos').store32();
  f.c(OFF_LAST_R3).get('b0').c(2).shl().add().get('pos').store32();
  f.br(3); // continue to next pos!
  f.end();
  f.end();
  // Run start of >=258 uniform run: fall through to full 30-bucket search so it gets prev258, prevR3, HC3, k*rowStride!
  f.end();

  // --- Fast path 2: Period-bpp >= 258 solid RGB/RGBA run ---
  f.c(0).set('sbRaw');
  f.c(0).set('sb');
  f.get('bpp').c(1).gtS().if_();
  f.get('sameBppOff').get('pos').c(1).shl().add().load16u().tee('sbRaw');
  f.get('maxA').ltS().if_().get('sbRaw').set('sb').else_().get('maxA').set('sb').end();
  f.get('sb').c(258).eq().get('pos').get('bpp').geS().and().if_();
  // Record O(1) OFF_LAST_BPP258[h4] so starts of future solid RGBA/RGB bars get instant 258B match!
  calcH4();
  f.c(OFF_LAST_BPP258).get('h4').c(2).shl().add().get('pos').store32();
  f.get('bpp').set('pDist');
  f.get('bpp').c(4).eq().if_();
  f.get('dataOff').get('pos').add().load8u().get('dataOff').get('pos').add().c(2).sub().load8u().eq();
  f.get('dataOff').get('pos').add().load8u(1).get('dataOff').get('pos').add().c(1).sub().load8u().eq().and();
  f.get('dataOff').get('pos').add().load8u(2).get('b0').eq().and();
  f.get('dataOff').get('pos').add().load8u(3).get('dataOff').get('pos').add().load8u(1).eq().and().if_();
  f.c(2).set('pDist');
  f.end();
  f.end();
  f.c(0).set('canSkip');
  f.get('sbRaw').c(272).geS().get('rel').get('bpp').c(2).add().geS().and().if_();
  f.get('sameBppOff').get('pos').c(1).sub().c(1).shl().add().load16u().c(273).geS();
  f.get('sameBppOff').get('pos').c(2).sub().c(1).shl().add().load16u().c(274).geS().and().if_();
  f.c(UNIFORM_SKIP_FLAG).set('canSkip');
  f.end();
  f.end();
  // Always emit d = bpp (ds = bpp - 1), and if pDist === 2 ALSO emit d = 2 (Dual-Stride!)
  f.c(OFF_DIST_SYM).get('bpp').add().load8u().c(24).shl();
  f.get('bpp').c(1).sub().c(9).shl().or().c(258).or().get('canSkip').or().set('pk');
  f.get('matchesOff').get('mLen').c(2).shl().add().get('pk').store32();
  f.get('mLen').c(1).add().set('mLen');
  f.get('pDist').get('bpp').ne().if_();
  f.c(OFF_DIST_SYM).get('pDist').add().load8u().c(24).shl();
  f.get('pDist').c(1).sub().c(9).shl().or().c(258).or().get('canSkip').or().set('pk');
  f.get('matchesOff').get('mLen').c(2).shl().add().get('pk').store32();
  f.get('mLen').c(1).add().set('mLen');
  f.end();
  f.get('curSame').c(3).geS().if_();
  f.c(OFF_LAST_R3).get('b0').c(2).shl().add().get('pos').store32();
  f.end();
  f.br(2); // continue!
  f.end();
  f.end();

  // --- Full 30-Bucket Match Search ---
  // Zero bestL[0..31] in 8 unrolled v128 stores (zero branches!) + reset bMask + load w3 once!
  for (let zOff = 0; zOff < 128; zOff += 16) f.c(OFF_BEST_L + zOff).get('vZero').v128Store(0);
  f.c(0).set('bMask');
  f.c(2).set('maxBestL');

  f.get('dataOff').get('pos').add().load32(0).c(0xffffff).and().tee('w3');
  f.c(8).shrU().c(0xff).and().set('b1');
  f.get('w3').c(16).shrU().set('b2');
  calcH3().set('h3');

  f.get('curSame').c(4).geS().set('isRun');
  f.get('curSame').c(3).eq().get('maxA').c(4).geS().and().set('isRun3');

  // Direct dist=1 run check
  f.get('pos').c(0).gtS().get('curSame').c(3).geS().and().if_();
  f.get('dataOff').get('pos').add().c(1).sub().load8u().get('b0').eq().if_();
  f.get('curSame').get('maxA').ltS().if_().get('curSame').set('l').else_().get('maxA').set('l').end();
  f.c(1).set('dist');
  updateBucket();
  f.else_();
  f.get('isRun').get('isRun3').or().if_();
  f.c(OFF_LAST_R3).get('b0').c(2).shl().add().load32().set('prevR3');
  f.get('prevR3').get('minPos').geS().if_();
  f.get('sameOff').get('prevR3').c(1).shl().add().load16u().set('sRaw');
  f.get('curSame').get('sRaw').ltS().if_().get('curSame').set('l').else_().get('sRaw').set('l').end();
  f.get('l').get('maxA').gtS().if_().get('maxA').set('l').end();
  f.get('dataOff').get('prevR3').add().get('dataOff').get('pos').add().get('l').get('maxA').call(fnMatchLen).set('l');
  f.get('l').c(3).geS().if_();
  f.get('pos').get('prevR3').sub().set('dist');
  updateBucket();
  f.end();
  f.end();
  f.end();
  f.end();
  f.end();
  f.get('curSame').c(3).geS().if_();
  f.c(OFF_LAST_R3).get('b0').c(2).shl().add().get('pos').store32();
  f.end();

  // Direct dist=2 (when bpp===4) and dist=bpp check
  f.get('sb').c(3).geS().get('pos').get('bpp').geS().and().if_();
  f.get('bpp').c(4).eq().if_();
  f.get('dataOff').get('pos').add().c(2).sub().load8u().get('b0').eq();
  f.get('dataOff').get('pos').add().c(1).sub().load8u().get('b1').eq().and();
  f.get('b2').get('b0').eq().and().if_();
  f.get('dataOff').get('pos').add().c(2).sub().get('dataOff').get('pos').add().c(3).get('maxA').call(fnMatchLen).set('l');
  f.c(2).set('dist');
  updateBucket();
  f.end();
  f.end();
  f.get('sb').set('l');
  f.get('bpp').set('dist');
  updateBucket();
  f.end();

  // Direct 2*bpp check (great for alternating UI / 2-pixel patterns!)
  f.get('bpp').c(1).gtS().if_();
  f.get('bpp').c(1).shl().set('d');
  f.get('pos').get('d').geS().if_();
  f.get('dataOff').get('pos').add().get('d').sub().set('p');
  f.get('p').load8u().get('b0').eq().get('p').load8u(1).get('b1').eq().and().get('p').load8u(2).get('b2').eq().and().if_();
  f.get('p').get('dataOff').get('pos').add().c(3).get('maxA').call(fnMatchLen).set('l');
  f.get('d').set('dist');
  updateBucket();
  f.end();
  f.end();
  f.end();

  // --- BT3 Walk (updates ALL 30 distance buckets along the BST path!) ---
  f.get('isRun').if_();
  f.c(RUN4_OFFSET).get('b0').c(8).shl().add().get('curSame').c(4).sub().add().set('h');
  f.get('curSame').get('maxA').ltS().if_().get('curSame').set('baseSkip').else_().get('maxA').set('baseSkip').end();
  f.else_();
  f.get('isRun3').if_();
  f.c(RUN3_OFFSET).get('b0').c(8).shl().add().get('dataOff').get('pos').add().load8u(3).add().set('h');
  f.c(4).set('baseSkip');
  f.else_();
  f.get('h3').set('h');
  f.c(0).set('baseSkip');
  f.end();
  f.end();

  f.c(OFF_BT_HEAD).get('h').c(2).shl().add().load32().set('cur');
  f.c(OFF_BT_HEAD).get('h').c(2).shl().add().get('pos').store32();
  f.get('pos').c(SON_MASK).and().c(3).shl().set('ptr0');
  f.get('ptr0').c(4).add().set('ptr1');
  f.get('baseSkip').set('len0');
  f.get('baseSkip').set('len1');
  f.get('maxDepth').set('depth');

  f.block().loop();
  f.get('cur').get('minPos').ltS().get('depth').c(0).leS().or().brIf(1);
  f.get('depth').c(1).sub().set('depth');
  f.get('len0').get('len1').ltS().if_().get('len0').set('l').else_().get('len1').set('l').end();
  f.get('dataOff').get('cur').add().get('dataOff').get('pos').add().get('l').get('maxA').call(fnMatchLen).set('l');
  f.get('l').c(3).geS().if_();
  f.get('pos').get('cur').sub().set('dist');
  updateBucket();
  f.end();
  f.get('l').get('maxA').eq().if_();
  f.get('cur').c(SON_MASK).and().c(3).shl().set('cSlot');
  f.c(OFF_BT_SON).get('ptr0').add().c(OFF_BT_SON).get('cSlot').add().load32().store32();
  f.c(OFF_BT_SON).get('ptr1').add().c(OFF_BT_SON).get('cSlot').add().load32(4).store32();
  f.c(-1).set('ptr0');
  f.br(2);
  f.end();
  f.get('dataOff').get('cur').add().get('l').add().load8u();
  f.get('dataOff').get('pos').add().get('l').add().load8u();
  f.ltU().if_();
  f.c(OFF_BT_SON).get('ptr0').add().get('cur').store32();
  f.get('cur').c(SON_MASK).and().c(3).shl().c(4).add().set('ptr0');
  f.c(OFF_BT_SON).get('ptr0').add().load32().set('cur');
  f.get('l').set('len0');
  f.else_();
  f.c(OFF_BT_SON).get('ptr1').add().get('cur').store32();
  f.get('cur').c(SON_MASK).and().c(3).shl().set('ptr1');
  f.c(OFF_BT_SON).get('ptr1').add().load32().set('cur');
  f.get('l').set('len1');
  f.end();
  f.br(0);
  f.end().end();

  f.get('ptr0').c(-1).ne().if_();
  f.c(OFF_BT_SON).get('ptr0').add().c(-1).store32();
  f.c(OFF_BT_SON).get('ptr1').add().c(-1).store32();
  f.end();

  // --- Short-Distance HC3 Bucket Supplement (catches close/cheap dsym matches that diverged in BST!) ---
  f.get('hcSteps').c(0).gtS().if_();
  f.c(OFF_HC_HEAD).get('h3').c(2).shl().add().load32().set('cur');
  f.get('hcSteps').set('steps');
  f.block().loop();
  f.get('cur').get('minPos').ltS().get('steps').c(0).leS().or().brIf(1);
  f.get('steps').c(1).sub().set('steps');
  f.get('dataOff').get('cur').add().tee('p').load32(0).c(0xffffff).and().get('w3').eq().if_();
  f.get('pos').get('cur').sub().set('dist');
  f.c(OFF_DIST_SYM).get('dist').add().load8u().set('ds');
  f.c(OFF_BEST_L).get('ds').c(2).shl().add().load32().set('curB');
  f.get('curB').get('maxA').ltS().if_();
  f.get('curB').c(3).ltS().if_();
  f.c(1).set('tmp');
  f.else_();
  f.get('p').get('curB').add().load8u().get('dataOff').get('pos').add().get('curB').add().load8u().eq().set('tmp');
  f.end();
  f.get('tmp').if_();
  f.get('p').get('dataOff').get('pos').add().c(3).get('maxA').call(fnMatchLen).set('l');
  f.get('l').get('curB').gtS().if_();
  f.c(OFF_BEST_L).get('ds').c(2).shl().add().get('l').store32();
  f.c(OFF_BEST_D).get('ds').c(2).shl().add().get('dist').store32();
  f.get('bMask').c(1).get('ds').shl().or().set('bMask');
  f.get('l').get('maxBestL').gtS().if_().get('l').set('maxBestL').end();
  f.end();
  f.end();
  f.end();
  f.end();
  // Advance HC3 prev
  f.c(OFF_HC_PREV).get('cur').c(WIN_MASK).and().c(2).shl().add().load32().set('tmp');
  f.get('tmp').get('cur').geS().brIf(1);
  f.get('tmp').set('cur');
  f.br(0);
  f.end().end();
  insertHC3();
  f.end();

  // --- 4-Byte HC4 Bucket Supplement (skip when isRun: curSame>=4 is already covered by collision-free RUN4 BST & d=1!) ---
  f.get('hc4Steps').c(0).gtS().get('maxA').c(4).geS().and().get('isRun').eqz().and().if_();
  calcH4();
  f.c(OFF_HC4_HEAD).get('h4').c(2).shl().add().load32().set('cur');
  f.get('hc4Steps').set('steps');
  f.block().loop();
  f.get('cur').get('minPos').ltS().get('steps').c(0).leS().or().brIf(1);
  f.get('steps').c(1).sub().set('steps');
  f.get('dataOff').get('cur').add().tee('p').load32(0).get('w4').eq().if_();
  f.get('pos').get('cur').sub().set('dist');
  f.c(OFF_DIST_SYM).get('dist').add().load8u().set('ds');
  f.c(OFF_BEST_L).get('ds').c(2).shl().add().load32().set('curB');
  f.get('curB').get('maxA').ltS().if_();
  f.get('curB').c(4).ltS().if_();
  f.c(1).set('tmp');
  f.else_();
  f.get('p').get('curB').add().load8u().get('dataOff').get('pos').add().get('curB').add().load8u().eq().set('tmp');
  f.end();
  f.get('tmp').if_();
  f.get('p').get('dataOff').get('pos').add().c(4).get('maxA').call(fnMatchLen).set('l');
  f.get('l').get('curB').gtS().if_();
  f.c(OFF_BEST_L).get('ds').c(2).shl().add().get('l').store32();
  f.c(OFF_BEST_D).get('ds').c(2).shl().add().get('dist').store32();
  f.get('bMask').c(1).get('ds').shl().or().set('bMask');
  f.get('l').get('maxBestL').gtS().if_().get('l').set('maxBestL').end();
  f.end();
  f.end();
  f.end();
  f.end();
  f.c(OFF_HC4_PREV).get('cur').c(WIN_MASK).and().c(2).shl().add().load32().set('tmp');
  f.get('tmp').get('cur').geS().brIf(1);
  f.get('tmp').set('cur');
  f.br(0);
  f.end().end();
  insertHC4();
  f.end();

  // O(1) fallback AFTER BST to most recent >=258 run of b0 (and update OFF_LAST_R258 if curSame===258 run start!)
  f.get('isRun').if_();
  f.c(OFF_LAST_R258).get('b0').c(2).shl().add().load32().set('prev258');
  f.get('prev258').get('minPos').geS().if_();
  f.get('curSame').get('maxA').ltS().if_().get('curSame').set('l').else_().get('maxA').set('l').end();
  f.get('pos').get('prev258').sub().set('dist');
  updateBucket();
  f.end();
  f.get('curSame').c(258).eq().if_();
  f.c(OFF_LAST_R258).get('b0').c(2).shl().add().get('pos').store32();
  f.end();
  f.end();

  // O(1) fallback to most recent >=258 solid RGBA/RGB bar of same 4-byte pixel word!
  f.get('bpp').c(1).gtS().get('maxA').c(4).geS().and().if_();
  calcH4();
  f.c(OFF_LAST_BPP258).get('h4').c(2).shl().add().load32().set('prev258');
  f.get('prev258').get('minPos').geS().if_();
  f.get('dataOff').get('prev258').add().set('p');
  f.get('p').load32(0).get('w4').eq().if_();
  f.get('p').get('dataOff').get('pos').add().c(4).get('maxA').call(fnMatchLen).set('l');
  f.get('pos').get('prev258').sub().set('dist');
  updateBucket();
  f.end();
  f.end();
  f.end();

  // --- Multi-Stride 2D Scanline Probes: full-window k*rowStride <= 32768 on 1-bpp (k=1..25!), k=1..5 on bpp>1 + rowStride±bpp ---
  // Guard every probe with `curB < maxA && (curB < 3 || endByte === data[pos+curB])` -> 100% bit-exact, 3x fewer matchLenSimd calls!
  const emitStrideProbe = () => {
    f.get('dataOff').get('pos').add().get('d').sub().tee('p').load32(0).c(0xffffff).and().get('w3').eq().if_();
    f.c(OFF_DIST_SYM).get('d').add().load8u().set('ds');
    f.c(OFF_BEST_L).get('ds').c(2).shl().add().load32().set('curB');
    f.get('curB').get('maxA').ltS().if_();
    f.get('curB').c(3).ltS().if_();
    f.c(1).set('tmp');
    f.else_();
    f.get('p').get('curB').add().load8u().get('dataOff').get('pos').add().get('curB').add().load8u().eq().set('tmp');
    f.end();
    f.get('tmp').if_();
    f.get('p').get('dataOff').get('pos').add().c(3).get('maxA').call(fnMatchLen).set('l');
    f.get('l').get('curB').gtS().if_();
    f.c(OFF_BEST_L).get('ds').c(2).shl().add().get('l').store32();
    f.c(OFF_BEST_D).get('ds').c(2).shl().add().get('d').store32();
    f.get('bMask').c(1).get('ds').shl().or().set('bMask');
    f.get('l').get('maxBestL').gtS().if_().get('l').set('maxBestL').end();
    f.end();
    f.end();
    f.end();
    f.end();
  };

  f.get('rowStride').c(0).gtS().if_();
  f.c(1).set('k');
  f.get('rowStride').set('d');
  f.block().loop();
  f.get('bpp').c(1).gtS().get('k').c(5).gtS().and();
  f.get('d').c(WIN_SIZE).gtS().or().get('pos').get('d').ltS().or().brIf(1);
  emitStrideProbe();
  f.get('k').c(1).add().set('k');
  f.get('d').get('rowStride').add().set('d');
  f.br(0);
  f.end().end();

  // rowStride - bpp and rowStride + bpp (diagonal / italic / shifted UI alignment!)
  f.get('rowStride').get('bpp').sub().set('d');
  f.get('d').c(0).gtS().get('d').c(WIN_SIZE).leS().and().get('pos').get('d').geS().and().if_();
  emitStrideProbe();
  f.end();

  f.get('rowStride').get('bpp').add().set('d');
  f.get('d').c(WIN_SIZE).leS().get('pos').get('d').geS().and().if_();
  emitStrideProbe();
  f.end();
  f.end(); // rowStride > 0

  // --- Collect all non-empty distance buckets into OFF_TMP_PK & insertion-sort DESCENDING by maxL ---
  // Lazy Span-Flush in parseDpWasm skips dominated buckets in 4 cycles with 100% exactness (zero loss!).
  f.get('bMask').if_();
  f.c(0).set('cnt');
  f.block().loop();
  f.get('bMask').eqz().brIf(1);
  f.get('bMask').ctz().set('ds');
  f.get('bMask').get('bMask').c(1).sub().and().set('bMask');
  f.c(OFF_BEST_L).get('ds').c(2).shl().add().load32().set('l');
  f.c(OFF_BEST_D).get('ds').c(2).shl().add().load32().set('dist');
  f.get('ds').c(24).shl().get('dist').c(1).sub().c(9).shl().or().get('l').or().set('pk');
  f.c(OFF_TMP_PK).get('cnt').c(2).shl().add().get('pk').store32();
  f.get('cnt').c(1).add().set('cnt');
  f.br(0);
  f.end().end();

  // Fast 1-bucket emit bypass (no sort loop!)
  f.get('cnt').c(1).eq().if_();
  f.get('matchesOff').get('mLen').c(2).shl().add();
  f.c(OFF_TMP_PK).load32();
  f.store32();
  f.get('mLen').c(1).add().set('mLen');
  f.else_();
  // Insertion sort OFF_TMP_PK[0..cnt-1] descending by (pk & 511)
  f.c(1).set('a');
  f.block().loop();
  f.get('a').get('cnt').geS().brIf(1);
  f.c(OFF_TMP_PK).get('a').c(2).shl().add().load32().tee('v');
  f.c(511).and().set('vl');
  f.get('a').c(1).sub().set('b');
  f.block().loop();
  f.get('b').c(0).ltS().brIf(1);
  f.c(OFF_TMP_PK).get('b').c(2).shl().add().load32().tee('tmp');
  f.c(511).and().get('vl').geS().brIf(1);
  f.c(OFF_TMP_PK).get('b').c(1).add().c(2).shl().add().get('tmp').store32();
  f.get('b').c(1).sub().set('b');
  f.br(0);
  f.end().end();
  f.c(OFF_TMP_PK).get('b').c(1).add().c(2).shl().add().get('v').store32();
  f.get('a').c(1).add().set('a');
  f.br(0);
  f.end().end();

  // Emit sorted matches to matchesOff[mLen..]
  f.c(0).set('a');
  f.block().loop();
  f.get('a').get('cnt').geS().brIf(1);
  f.get('matchesOff').get('mLen').c(2).shl().add();
  f.c(OFF_TMP_PK).get('a').c(2).shl().add().load32();
  f.store32();
  f.get('mLen').c(1).add().set('mLen');
  f.get('a').c(1).add().set('a');
  f.br(0);
  f.end().end();
  f.end();
  f.end();

  f.end(); // end per-pos continue block
  f.get('pos').c(1).add().set('pos');
  f.br(0);
  f.end().end();

  // matchStart[blockLen] = mLen
  f.get('matchStartOff').get('blockLen').c(2).shl().add().get('mLen').store32();
  f.get('mLen');
  return f.finish();
}

/**
 * Function 2: parseDpWasm(dataOff, histLen, sliceStart, n, capLen, bpp,
 *                         matchStartOff, matchesOff, dpCostOff, dpPathOff) -> extraBits
 * Supports Single-Cache slicing `[sliceStart .. sliceStart + n)` with exact end-of-slice length clamping!
 * Uses exact O(maxL_0) Lazy Span-Flush SIMD128 30-Bucket Shortest-Path DP (fixed-point i32 scale 256),
 * zero capLen branch overhead, plus in-WASM backtracking & frequency counting!
 */
function buildParseDpWasm() {
  const f = new FuncBuilder([
    'dataOff', 'histLen', 'sliceStart', 'n', 'capLen', 'bpp',
    'matchStartOff', 'matchesOff', 'dpCostOff', 'dpPathOff',
  ]);
  f.def(
    'i', 'bc', 'lc', 'm0', 'm1', 'm', 'pk', 'hiL', 'loL', 'l', 'dc', 'c',
    'curBestDC', 'curBestDist', 'nextPos', 'dist', 'ds', 'lit', 'p', 'ls', 'extra', 'dataBlockOff',
    'costPtr', 'pathDelta', 'lenPtr', 'lenLim', 'lenLim8', 'lenLim4', 'pathVal', 'msSliceOff', 'rem', 'nextL', 'pPtr', 'fillEnd',
    'spanHi', 'minDistTC', 'iCostPtr', 'iMsPtr', 'iDataPtr', 'mPtr', 'mEndPtr', 'distShift'
  );
  f.defV128('vInf', 'vStep', 'vBestDC', 'vC', 'vOld', 'vMask', 'vC2', 'vOld2', 'vMask2');

  f.get('dataOff').get('histLen').add().get('sliceStart').add().set('dataBlockOff');
  f.get('matchStartOff').get('sliceStart').c(2).shl().add().set('msSliceOff');
  f.get('dpPathOff').get('dpCostOff').sub().set('pathDelta');
  f.v128Const([0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]).set('vStep');

  // 1. Precompute lenTotalCost[3..258] and distTotalCost[0..29] + track exact minDistTC!
  f.c(3).set('l');
  f.block().loop();
  f.get('l').c(258).gtS().brIf(1);
  f.c(OFF_LEN_SYM).get('l').c(1).shl().add().load16u().set('ls');
  f.c(OFF_LEN_TC).get('l').c(2).shl().add();
  f.c(OFF_LL_COST).get('ls').c(2).shl().add().load32();
  f.c(OFF_LEN_EXTRA).get('l').add().load8u().c(8).shl().add();
  f.store32();
  f.get('l').c(1).add().set('l');
  f.br(0);
  f.end().end();

  f.c(0x7fffffff).set('minDistTC');
  f.c(0).set('ds');
  f.block().loop();
  f.get('ds').c(30).geS().brIf(1);
  f.c(OFF_D_COST).get('ds').c(2).shl().add().load32();
  f.c(OFF_DIST_EBITS).get('ds').add().load8u().c(8).shl().add().tee('dc');
  f.get('minDistTC').ltS().if_().get('dc').set('minDistTC').end();
  f.c(OFF_DIST_TC).get('ds').c(2).shl().add().get('dc').store32();
  f.get('ds').c(1).add().set('ds');
  f.br(0);
  f.end().end();

  // 2. SIMD128 4-wide fill dpCost[0..n] = INF_COST, then dpCost[0] = 0
  f.c(INF_COST).i32x4Splat().set('vInf');
  f.get('dpCostOff').set('costPtr');
  f.get('dpCostOff').get('n').c(1).add().c(2).shl().add().set('fillEnd');
  f.block().loop();
  f.get('costPtr').c(16).add().get('fillEnd').gtS().brIf(1);
  f.get('costPtr').get('vInf').v128Store(0);
  f.get('costPtr').c(16).add().set('costPtr');
  f.br(0);
  f.end().end();
  f.block().loop();
  f.get('costPtr').get('fillEnd').geS().brIf(1);
  f.get('costPtr').c(INF_COST).store32();
  f.get('costPtr').c(4).add().set('costPtr');
  f.br(0);
  f.end().end();
  f.get('dpCostOff').c(0).store32();

  // 3. Forward Shortest-Path DP loop with running pointers + exact 8-lane SIMD + minDistTC early-break!
  f.c(0).set('i');
  f.get('dpCostOff').set('iCostPtr');
  f.get('msSliceOff').set('iMsPtr');
  f.get('dataBlockOff').set('iDataPtr');
  f.get('iMsPtr').load32().set('m1');
  f.block().loop();
  f.get('i').get('n').geS().brIf(1);

  f.get('m1').set('m0');
  f.get('iMsPtr').load32(4).set('m1');

  f.block(); // continue block
  f.get('iCostPtr').load32().tee('bc');
  f.c(INF_COST - 1).gtS().brIf(0);

  f.get('n').get('i').sub().set('rem');

  // Fast path: Dual-Stride UNIFORM_SKIP_FLAG (picks cheaper of d=1 vs d=bpp in O(1) when rem >= 258!)
  f.get('m0').get('m1').ltS().get('rem').c(258).geS().and().if_();
  f.get('matchesOff').get('m0').c(2).shl().add().load32().tee('pk');
  f.c(UNIFORM_SKIP_FLAG).and().if_();
  f.get('pk').c(24).shrU().c(31).and().set('ds');
  f.get('pk').c(9).shrU().c(0x7fff).and().c(1).add().set('curBestDist');
  f.get('bc').c(OFF_DIST_TC).get('ds').c(2).shl().add().load32().add().set('curBestDC');
  f.get('m0').c(1).add().get('m1').ltS().if_();
  f.get('matchesOff').get('m0').c(1).add().c(2).shl().add().load32().tee('pk');
  f.c(24).shrU().c(31).and().set('ds');
  f.get('bc').c(OFF_DIST_TC).get('ds').c(2).shl().add().load32().add().set('dc');
  f.get('dc').get('curBestDC').ltS().if_();
  f.get('dc').set('curBestDC');
  f.get('pk').c(9).shrU().c(0x7fff).and().c(1).add().set('curBestDist');
  f.end();
  f.end();
  f.get('curBestDC').c(OFF_LEN_TC + 258 * 4).load32().add().set('c');
  f.get('iCostPtr').c(258 * 4).add().set('costPtr');
  f.get('c').get('costPtr').load32().ltS().if_();
  f.get('costPtr').get('c').store32();
  f.get('costPtr').get('pathDelta').add().get('curBestDist').c(9).shl().c(258).or().store32();
  f.end();
  f.br(2);
  f.end();
  f.end();

  // Literal transition i -> i + 1
  f.get('iDataPtr').load8u().set('lit');
  f.get('bc').c(OFF_LL_COST).get('lit').c(2).shl().add().load32().add().set('lc');
  f.get('lc').get('iCostPtr').load32(4).ltS().if_();
  f.get('iCostPtr').get('lc').store32(4);
  f.get('iCostPtr').get('pathDelta').add().get('lit').c(9).shl().store32(4);
  f.end();

  f.get('m0').get('m1').eq().get('rem').c(3).ltS().or().brIf(0);

  // Exact O(maxL_0) Lazy Span-Flush 8-Lane Unrolled SIMD128 Relaxation (100% bit-exact, zero pathVal overhead on skip!)
  const emitFlushSpan = (loName, hiName) => {
    f.get(hiName).get(loName).eq().if_();
    f.get('curBestDC').c(OFF_LEN_TC).get(loName).c(2).shl().add().load32().add().set('c');
    f.get('iCostPtr').get(loName).c(2).shl().add().set('costPtr');
    f.get('c').get('costPtr').load32().ltS().if_();
    f.get('costPtr').get('c').store32();
    f.get('costPtr').get('pathDelta').add().get('curBestDist').c(9).shl().get(loName).or().store32();
    f.end();
    f.else_();

    f.get('iCostPtr').get(loName).c(2).shl().add().set('costPtr');
    f.c(OFF_LEN_TC).get(loName).c(2).shl().add().set('lenPtr');
    f.c(OFF_LEN_TC).get(hiName).c(2).shl().add().set('lenLim');
    f.get('lenLim').c(28).sub().set('lenLim8');
    f.get('lenLim').c(12).sub().set('lenLim4');
    f.get('curBestDist').c(9).shl().set('distShift');

    // 8-lane SIMD128 unrolled fast path (half the branches + 2x load parallelism, zero pathVal math on non-update!)
    f.get('lenPtr').get('lenLim8').leS().if_();
    f.get('curBestDC').i32x4Splat().set('vBestDC');
    f.block().loop();
    f.get('vBestDC').get('lenPtr').v128Load(0).i32x4Add().tee('vC');
    f.get('costPtr').v128Load(0).tee('vOld');
    f.i32x4LtS().tee('vMask');
    f.get('vBestDC').get('lenPtr').v128Load(16).i32x4Add().tee('vC2');
    f.get('costPtr').v128Load(16).tee('vOld2');
    f.i32x4LtS().tee('vMask2');
    f.v128Or().v128AnyTrue().if_();
    // Lane group 0 (0..3)
    f.get('vMask').v128AnyTrue().if_();
    f.get('costPtr').get('vC').get('vOld').get('vMask').v128Bitselect().v128Store(0);
    f.get('costPtr').get('pathDelta').add().tee('pPtr');
    f.get('distShift').get('lenPtr').c(OFF_LEN_TC).sub().c(2).shrU().or().i32x4Splat().get('vStep').i32x4Add();
    f.get('pPtr').v128Load(0);
    f.get('vMask').v128Bitselect().v128Store(0);
    f.end();
    // Lane group 1 (4..7)
    f.get('vMask2').v128AnyTrue().if_();
    f.get('costPtr').get('vC2').get('vOld2').get('vMask2').v128Bitselect().v128Store(16);
    f.get('costPtr').get('pathDelta').add().tee('pPtr');
    f.get('distShift').get('lenPtr').c(OFF_LEN_TC - 16).sub().c(2).shrU().or().i32x4Splat().get('vStep').i32x4Add();
    f.get('pPtr').v128Load(16);
    f.get('vMask2').v128Bitselect().v128Store(16);
    f.end();
    f.end();
    f.get('lenPtr').c(32).add().tee('lenPtr');
    f.get('costPtr').c(32).add().set('costPtr');
    f.get('lenLim8').leS().brIf(0);
    f.end().end();
    f.end();

    // 4-lane SIMD128 tail (0 or 1 iteration)
    f.get('lenPtr').get('lenLim4').leS().if_();
    f.get('curBestDC').i32x4Splat().set('vBestDC');
    f.get('vBestDC').get('lenPtr').v128Load(0).i32x4Add().tee('vC');
    f.get('costPtr').v128Load(0).tee('vOld');
    f.i32x4LtS().tee('vMask').v128AnyTrue().if_();
    f.get('costPtr').get('vC').get('vOld').get('vMask').v128Bitselect().v128Store(0);
    f.get('costPtr').get('pathDelta').add().tee('pPtr');
    f.get('distShift').get('lenPtr').c(OFF_LEN_TC).sub().c(2).shrU().or().i32x4Splat().get('vStep').i32x4Add();
    f.get('pPtr').v128Load(0);
    f.get('vMask').v128Bitselect().v128Store(0);
    f.end();
    f.get('lenPtr').c(16).add().set('lenPtr');
    f.get('costPtr').c(16).add().set('costPtr');
    f.end();

    // Scalar tail (0..3 iterations)
    f.get('lenPtr').get('lenLim').leS().if_();
    f.get('distShift').get('lenPtr').c(OFF_LEN_TC).sub().c(2).shrU().or().set('pathVal');
    f.block().loop();
    f.get('curBestDC').get('lenPtr').load32().add().set('c');
    f.get('c').get('costPtr').load32().ltS().if_();
    f.get('costPtr').get('c').store32();
    f.get('costPtr').get('pathDelta').add().get('pathVal').store32();
    f.end();
    f.get('lenPtr').c(4).add().tee('lenPtr');
    f.get('costPtr').c(4).add().set('costPtr');
    f.get('pathVal').c(1).add().set('pathVal');
    f.get('lenLim').leS().brIf(0);
    f.end().end();
    f.end();
    f.end();
  };

  // Initialize from first (longest) match m = m0
  f.get('matchesOff').get('m0').c(2).shl().add().tee('mPtr').load32().tee('pk');
  f.c(511).and().tee('spanHi');
  f.get('rem').gtS().if_().get('rem').set('spanHi').end();
  f.c(OFF_DIST_TC).get('pk').c(22).shrU().c(124).and().add().load32().tee('hiL');
  f.get('bc').add().set('curBestDC');
  f.get('pk').c(9).shrU().c(0x7fff).and().c(1).add().set('curBestDist');

  // Scan remaining buckets ONLY if hiL > minDistTC (100% bit-exact early break!)
  f.get('hiL').get('minDistTC').gtS().if_();
  f.get('mPtr').c(4).add().set('mPtr');
  f.get('matchesOff').get('m1').c(2).shl().add().set('mEndPtr');
  f.block().loop();
  f.get('mPtr').get('mEndPtr').geS().brIf(1);
  f.get('mPtr').load32().tee('pk');
  f.c(22).shrU().c(124).and().c(OFF_DIST_TC).add().load32().tee('dc');
  f.get('hiL').ltS().if_();
  f.get('pk').c(511).and().tee('nextL');
  f.get('rem').gtS().if_().get('rem').set('nextL').end();
  f.get('nextL').c(1).add().tee('loL');
  f.get('spanHi').leS().if_();
  emitFlushSpan('loL', 'spanHi');
  f.get('nextL').set('spanHi');
  f.end();
  f.get('dc').tee('hiL').get('bc').add().set('curBestDC');
  f.get('pk').c(9).shrU().c(0x7fff).and().c(1).add().set('curBestDist');
  f.get('hiL').get('minDistTC').leS().brIf(2);
  f.end();
  f.get('mPtr').c(4).add().set('mPtr');
  f.br(0);
  f.end().end();
  f.end();

  // Final flush for remaining [3 .. spanHi]
  f.get('spanHi').c(3).geS().if_();
  f.c(3).set('loL');
  emitFlushSpan('loL', 'spanHi');
  f.end();

  f.end(); // continue block
  f.get('i').c(1).add().set('i');
  f.get('iCostPtr').c(4).add().set('iCostPtr');
  f.get('iMsPtr').c(4).add().set('iMsPtr');
  f.get('iDataPtr').c(1).add().set('iDataPtr');
  f.br(0);
  f.end().end();

  // 4. Zero OFF_LL_FREQ[286] & OFF_D_FREQ[30], backtrack dpPath to count frequencies & extraBits!
  f.c(0).set('i');
  f.block().loop();
  f.get('i').c(286).geS().brIf(1);
  f.c(OFF_LL_FREQ).get('i').c(2).shl().add().c(0).store32();
  f.get('i').c(1).add().set('i');
  f.br(0);
  f.end().end();

  f.c(0).set('i');
  f.block().loop();
  f.get('i').c(30).geS().brIf(1);
  f.c(OFF_D_FREQ).get('i').c(2).shl().add().c(0).store32();
  f.get('i').c(1).add().set('i');
  f.br(0);
  f.end().end();

  f.c(0).set('extra');
  f.get('n').set('p');
  f.block().loop();
  f.get('p').c(0).leS().brIf(1);
  f.get('dpPathOff').get('p').c(2).shl().add().load32().tee('pk');
  f.c(511).and().set('l');
  f.get('pk').c(9).shrU().set('dist');
  f.get('l').eqz().if_();
  f.c(OFF_LL_FREQ).get('dist').c(2).shl().add();
  f.c(OFF_LL_FREQ).get('dist').c(2).shl().add().load32().c(1).add().store32();
  f.get('p').c(1).sub().set('p');
  f.else_();
  f.c(OFF_LEN_SYM).get('l').c(1).shl().add().load16u().set('ls');
  f.c(OFF_DIST_SYM).get('dist').add().load8u().set('ds');
  f.c(OFF_LL_FREQ).get('ls').c(2).shl().add();
  f.c(OFF_LL_FREQ).get('ls').c(2).shl().add().load32().c(1).add().store32();
  f.c(OFF_D_FREQ).get('ds').c(2).shl().add();
  f.c(OFF_D_FREQ).get('ds').c(2).shl().add().load32().c(1).add().store32();
  f.get('extra').c(OFF_LEN_EXTRA).get('l').add().load8u().add();
  f.c(OFF_DIST_EBITS).get('ds').add().load8u().add().set('extra');
  f.get('p').get('l').sub().set('p');
  f.end();
  f.br(0);
  f.end().end();

  // EOB symbol 256 freq = 1
  f.c(OFF_LL_FREQ + 256 * 4).c(1).store32();
  f.get('extra');
  return f.finish();
}

/**
 * Function 3: extractTokensWasm(n, dpPathOff, tokLenOff, tokValOff) -> tokCount
 * Extracts (tokLen[u16], tokVal[u16]) forward-order token stream ONLY when an iteration achieves a new best!
 */
function buildExtractTokensWasm() {
  const f = new FuncBuilder(['n', 'dpPathOff', 'tokLenOff', 'tokValOff']);
  f.def('p', 'cnt', 'idx', 'pk', 'l', 'v');

  f.c(0).set('cnt');
  f.get('n').set('p');
  f.block().loop();
  f.get('p').c(0).leS().brIf(1);
  f.get('dpPathOff').get('p').c(2).shl().add().load32().c(511).and().set('l');
  f.get('l').eqz().if_().get('p').c(1).sub().set('p').else_().get('p').get('l').sub().set('p').end();
  f.get('cnt').c(1).add().set('cnt');
  f.br(0);
  f.end().end();

  f.get('cnt').c(1).sub().set('idx');
  f.get('n').set('p');
  f.block().loop();
  f.get('p').c(0).leS().brIf(1);
  f.get('dpPathOff').get('p').c(2).shl().add().load32().tee('pk');
  f.c(511).and().set('l');
  f.get('pk').c(9).shrU().set('v');
  f.get('tokLenOff').get('idx').c(1).shl().add().get('l').store16();
  f.get('tokValOff').get('idx').c(1).shl().add().get('v').store16();
  f.get('idx').c(1).sub().set('idx');
  f.get('l').eqz().if_().get('p').c(1).sub().set('p').else_().get('p').get('l').sub().set('p').end();
  f.br(0);
  f.end().end();

  f.get('cnt');
  return f.finish();
}

function buildWasmBinary() {
  const fnType = (nParams, hasRet = true) => [
    0x60, ...uleb(nParams), ...new Array(nParams).fill(T_I32),
    ...(hasRet ? [1, T_I32] : [0]),
  ];
  const types = [
    fnType(4, true),  // 0: matchLenSimd(4) -> i32
    fnType(13, true), // 1: buildCacheWasm(13) -> i32
    fnType(10, true), // 2: parseDpWasm(10) -> i32
    fnType(4, true),  // 3: extractTokensWasm(4) -> i32
  ];
  const typeSec = section(1, [...uleb(types.length), ...types.flat()]);

  // Import memory: env.mem (initial 1024 pages = 64 MiB, max 2560 pages = 160 MiB)
  const importSec = section(2, [
    1, ...strBytes('env'), ...strBytes('mem'), 0x02, 0x01, ...uleb(1024), ...uleb(2560),
  ]);

  const funcSec = section(3, [4, 0, 1, 2, 3]);

  const exportSec = section(7, [
    3,
    ...strBytes('buildCache'), 0x00, 1,
    ...strBytes('parseDp'), 0x00, 2,
    ...strBytes('extractTokens'), 0x00, 3,
  ]);

  const bodies = [
    buildMatchLenSimd(),
    buildCacheWasmFunc(0),
    buildParseDpWasm(),
    buildExtractTokensWasm(),
  ];
  const codeSec = section(10, [...uleb(bodies.length), ...bodies.flat()]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec, ...importSec, ...funcSec, ...exportSec, ...codeSec,
  ]);
}

// --- Singleton WASM Instance + Memory Manager ---
let _wasm = null;

export function getWasmDeflate(LEN_SYM, LEN_EXTRA, DIST_SYM_TAB, DIST_EBITS) {
  if (_wasm !== null) return _wasm;
  const mem = new WebAssembly.Memory({ initial: 1024, maximum: 2560 }); // 64 MiB -> up to 160 MiB
  const bin = buildWasmBinary();
  const mod = new WebAssembly.Module(bin);
  const inst = new WebAssembly.Instance(mod, { env: { mem } });

  const u8 = new Uint8Array(mem.buffer);
  const u16 = new Uint16Array(mem.buffer);
  u8.set(DIST_SYM_TAB, OFF_DIST_SYM);
  u16.set(LEN_SYM, OFF_LEN_SYM >>> 1);
  u8.set(LEN_EXTRA, OFF_LEN_EXTRA);
  u8.set(DIST_EBITS, OFF_DIST_EBITS);

  const ensureBytes = (needBytes) => {
    const cur = mem.buffer.byteLength;
    if (needBytes <= cur) return;
    const addPages = Math.ceil((needBytes - cur) / 65536);
    mem.grow(addPages);
  };

  const align8 = (x) => (x + 7) & ~7;

  const prepareBlock = (data, blockStart, blockEnd, maxDepth = 256, hcSteps = 24, hc4Steps = 96, rowStride = 0, bpp = 1) => {
    const histStart = blockStart > WIN_SIZE ? blockStart - WIN_SIZE : 0;
    const histLen = blockStart - histStart;
    const n = blockEnd - blockStart;
    const totalLen = histLen + n;

    // Layout dynamic buffers cleanly
    const dataOff = align8(OFF_DYN_BASE);
    const sameOff = align8(dataOff + totalLen + 32);
    const sameBppOff = align8(sameOff + totalLen * 2 + 16);
    const matchStartOff = align8(sameBppOff + totalLen * 2 + 16);
    const dpCostOff = align8(matchStartOff + (n + 1) * 4 + 16);
    const dpPathOff = align8(dpCostOff + (n + 1) * 4 + 16);
    const matchesOff = align8(dpPathOff + (n + 1) * 4 + 16);

    // Reserve enough match slots to avoid double buildCache pass (up to 156.25 MiB safe ceiling inside 512 MiB sandbox)
    const maxMemBytes = 2500 * 65536; // 156.25 MiB safe ceiling inside 512 MiB sandbox
    const wantMatches = Math.max(65536, Math.min(n * 9 + 65536, Math.floor((maxMemBytes - matchesOff) / 4)));
    ensureBytes(matchesOff + wantMatches * 4);

    let u8View = new Uint8Array(mem.buffer);
    u8View.set(data.subarray(histStart, blockEnd), dataOff);
    // Zero-pad 32 guard bytes after dataEnd for safe SIMD128 unaligned v128.load!
    u8View.fill(0, dataOff + totalLen, dataOff + totalLen + 32);

    let matchesCap = Math.floor((mem.buffer.byteLength - matchesOff) / 4);
    let mLen = inst.exports.buildCache(
      dataOff, totalLen, histLen, maxDepth, hcSteps, hc4Steps, rowStride, bpp,
      sameOff, sameBppOff, matchStartOff, matchesOff, matchesCap
    );
    if (mLen < 0) {
      // Grow up to maxMemBytes and retry once if matches exceeded initial allocation
      ensureBytes(maxMemBytes);
      matchesCap = Math.floor((mem.buffer.byteLength - matchesOff) / 4);
      mLen = inst.exports.buildCache(
        dataOff, totalLen, histLen, maxDepth, Math.min(hcSteps, 8), Math.min(hc4Steps, 24), rowStride, bpp,
        sameOff, sameBppOff, matchStartOff, matchesOff, matchesCap
      );
      if (mLen < 0) return null; // caller can split block or fallback
    }

    const i32View = new Int32Array(mem.buffer);
    const u16View = new Uint16Array(mem.buffer);
    return {
      blockStart, blockEnd, bpp,
      dataOff, histLen, n, matchStartOff, matchesOff, dpCostOff, dpPathOff,
      // Reuse sameOff & sameBppOff for token extraction (no longer needed after buildCache!)
      tokLenOff: sameOff,
      tokValOff: sameBppOff,
      mLen,
      i32View,
      u16View,
      llCostView: i32View.subarray(OFF_LL_COST >>> 2, (OFF_LL_COST >>> 2) + 286),
      dCostView: i32View.subarray(OFF_D_COST >>> 2, (OFF_D_COST >>> 2) + 30),
      llFreqView: i32View.subarray(OFF_LL_FREQ >>> 2, (OFF_LL_FREQ >>> 2) + 286),
      dFreqView: i32View.subarray(OFF_D_FREQ >>> 2, (OFF_D_FREQ >>> 2) + 30),
    };
  };

  const runDp = (ctx, litLenCost, distCost, llFreqOut, dFreqOut, sliceStart = 0, sliceLen = ctx.n, capLen = 258) => {
    const llC = ctx.llCostView;
    const dC = ctx.dCostView;
    for (let i = 0; i < 286; i++) llC[i] = Math.round(litLenCost[i] * COST_SCALE);
    for (let i = 0; i < 30; i++) dC[i] = Math.round(distCost[i] * COST_SCALE);
    const extra = inst.exports.parseDp(
      ctx.dataOff, ctx.histLen, sliceStart, sliceLen, capLen, ctx.bpp,
      ctx.matchStartOff, ctx.matchesOff, ctx.dpCostOff, ctx.dpPathOff
    );
    llFreqOut.set(ctx.llFreqView);
    dFreqOut.set(ctx.dFreqView);
    return extra;
  };

  const extractTokens = (ctx, sliceLen = ctx.n) => {
    const cnt = inst.exports.extractTokens(sliceLen, ctx.dpPathOff, ctx.tokLenOff, ctx.tokValOff);
    const u16View = new Uint16Array(mem.buffer);
    const tokLen = u16View.slice(ctx.tokLenOff >>> 1, (ctx.tokLenOff >>> 1) + cnt);
    const tokVal = u16View.slice(ctx.tokValOff >>> 1, (ctx.tokValOff >>> 1) + cnt);
    return { tokLen, tokVal };
  };

  _wasm = { prepareBlock, runDp, extractTokens, wasmSize: bin.length };
  return _wasm;
}
