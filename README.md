# Squeeze Screenshots into the Smallest PNG (v10.0)

Pure JavaScript/TypeScript + programmatic WebAssembly SIMD128 lossless PNG re-encoder for Node 22 (zero external dependencies, zero precompiled binary blobs, 100% deterministic byte-for-byte, exact pixel-for-pixel RGBA8 lossless including RGB channels of `alpha = 0` pixels).

## Key Techniques

1. **Lossless Colour-Type Reduction & `bg0`-Pinned Palette Optimization (`color.mjs`)**:
   - Evaluates indexed palette (`ct=3`, `PLTE` + minimal `tRNS`), grayscale (`ct=0`, `ct=4`), RGB (`ct=2` + `tRNS` transparency keying), and RGBA (`ct=6`).
   - Evaluates multiple palette orderings: frequency-sorted (`pal-count`), border-pinned (`pal-edge0`), LZ-literal frequency (`pal-lz`), luminance (`pal-lum`), and `bg0`-pinned Zeng adjacency + swap local search (`pal-adj`).

2. **Bidirectional L6 Strip Viterbi + WideSnap + SmartUp (`minTr=3`) + Dual-Band Ranker (`filter.mjs`)**:
   - **Bidirectional L6 `memLevel=9` 8-Row Strip Viterbi (`0.65 * fwd32K + 0.35 * bwd32K`) + WideSnap (`±14`, `[8,4,2,1]`, `32K` dict)**: accurately locks onto 8px-grid UI toolbars, cards, and alpha regions on mixed rich/alpha screenshots (`<= 150KB`), while dense photo-heavy screenshots (`> 150KB`) use 10/16-row dual-strategy strip Viterbi (`min(Z_DEFAULT, Z_FILTERED)`).
   - **SmartUp (`minTr=3`)** on palette images (`ct=3`): selectively applies `Filter 2 (Up)` on exact-identical scanlines with `>= 3` horizontal transitions, preserving unbroken `0x00` Filter-0 runs on sparse/solid rows.
   - **Byte-Entropy Hybrid Viterbi (`EhybEnt = min(E3, E6, Eent)`)**, **50/50 Dual-Band + Whole `L6 memLevel=9` Ranker (`evalDualBand`)**, and **Fast Top-3 Rolling-32K Grey DP (`fastDpRowFilter`)**.

3. **Programmatic WebAssembly SIMD128 30-Bucket Optimal DEFLATE (`wasm_deflate.mjs`, `deflate.mjs`)**:
   - **Readable Pure-JS WebAssembly + SIMD128 Bytecode Builder (`wasm_deflate.mjs`)**: emits a ~7.7 KB WASM module at startup with `matchLenSimd` (`v128.load` + `i8x16.eq` + `i8x16.bitmask` + `i32.ctz`), hybrid **64K Run-Bucket BT3 + Short-Distance 64K HC3 + 4-Byte 64K HC4 + O(1) `LAST_BPP258` + Multi-Stride Probes (`d=1, 2, bpp, 2*bpp`, `k*rowStride (k=1..6)`, `rowStride ± bpp`)**, and **Dual-Stride 258-Streak** (emitting both `d=1` and `d=bpp` on uniform runs so DP collapses distance symbols cleanly).
   - **Single-Cache Slice-Aware SIMD128 `i32x4` Exact Shortest-Path DP**: fixed-point `i32` (scale 256, 1/256-bit precision) 4-wide vectorized `i32x4` exact `3..258` relaxation across all 30 distance buckets sorted descending by `maxL`, with zero cache rebuild between Round 1 and Round 2 block re-optimization.
   - **3-Basin Optimal Parsing + Structural-Cut Run-Aware Union DP Block Splitting**: Basin A (`p3` warm-start), Basin C (Fixed-Huffman escape), and Basin B (pure literal entropy + 10.0 match barrier tracked across up to 5 convergence passes), followed by exact `O(M^2)` global DP block splitting preserving exact filter-run transitions & 258-streak boundaries, plus `oldBits`-prioritized Round-2 block re-optimization.
   - **Exact Package-Merge Huffman + Kraft-Preserving RLE Repair + Post-Parse Multi-Block Palette Optimization**: 15-bit lit/dist and 7-bit code-length Package-Merge trees, 12-preset RLE frequency smoothing, Kraft-equality-preserving exact pair/triple/bridge RLE length repair (`kraftRepairLengths`), and post-parse multi-block dynamic header palette permutation optimization (`optimizePalettePostParse`).

## Verification

- Verified 100% lossless pixel-exact across 32 screenshots (`practice`: `807,608`, `setA`: `~820,000`, `setB`: `815,316`, `setC`: `~799,700`).
- Official `makefun check` passes and `makefun grade-local` reproduces byte-for-byte across dual executions.
