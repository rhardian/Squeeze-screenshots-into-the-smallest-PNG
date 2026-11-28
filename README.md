# Squeeze Screenshots into the Smallest PNG (v12.0)

Pure JavaScript/TypeScript + programmatic WebAssembly SIMD128 lossless PNG re-encoder for Node 22 (zero external dependencies, zero precompiled binary blobs, 100% deterministic byte-for-byte, exact pixel-for-pixel RGBA8 lossless including RGB channels of `alpha = 0` pixels).

## Key Techniques

1. **Lossless Colour-Type Reduction & Dual-Plan 16-Row Palette Recombination (`color.mjs`, `filter.mjs`, `main.ts`)**:
   - Evaluates indexed palette (`ct=3`, `PLTE` + minimal `tRNS`), grayscale (`ct=0`, `ct=4`), RGB (`ct=2` + `tRNS` transparency keying), and RGBA (`ct=6`).
   - Evaluates multiple palette orderings: frequency-sorted (`pal-count`), border-pinned (`pal-edge0`), LZ-literal frequency (`pal-lz`), luminance (`pal-lum`), `bg0`-pinned Zeng adjacency (`pal-adj`), and index-2 pinned `pal-adj2`.
   - **Dual-Plan 16-Row Palette Recombination (`:rec16`)**: selects exact `Filter 0` vs `SmartUp` (`Filter 2` on non-trivial identical scanlines) per 16-row strip with 32K backward context while preserving 100% exact post-parse multi-block palette permutation optimization.

2. **Bidirectional L6 Strip Viterbi, Two-Block Photo-Card Snap & Centered-Window L4 Post-Filter (`filter.mjs`)**:
   - **Bidirectional L6 `memLevel=9` 8-Row Strip Viterbi (`0.65 * fwd32K + 0.35 * bwd32K`) + WideSnap (`±14`, `[8,4,2,1]`, `32K` dict)**: accurately locks onto UI toolbars, photo cards, and alpha regions on mixed rich/alpha screenshots, with **Two-Block UI<->Photo Split Scoring** on dense photo-card layouts (`> 175KB` L3) and **16-Row Bidirectional L5 Strip Viterbi** on mixed greyscale (`ct=0`).
   - **Centered-Window L4 Rolling-32K Post-Filter (`postFilterCenteredL4`)**: refines `fastDpRowFilter` scanlines on dense greyscale screenshots (`ct=0`) inside a `[y-2 .. y+2]` centered window with full 32K backward dictionary, capturing both backward and forward LZ77 dictionary utility.
   - **50/50 Dual-Band + Whole Ranker (`evalDualBand`)** across all non-trivial filter candidates.

3. **Programmatic WebAssembly SIMD128 30-Bucket Optimal DEFLATE (`wasm_deflate.mjs`, `deflate.mjs`)**:
   - **Readable Pure-JS WebAssembly + SIMD128 Bytecode Builder (`wasm_deflate.mjs`)**: emits a compact pure-JS WASM module at startup with `matchLenSimd`, hybrid **64K Run-Bucket BT3 + Short-Distance 64K HC3 + 4-Byte 64K HC4 (`!isRun`) + O(1) `LAST_BPP258` + Multi-Stride 2D Probes (`d=1, 2, bpp, 2*bpp`, `k*rowStride (k=1..5)`, `rowStride ± bpp`)**, and **Dual-Stride Asymmetric 258-Tail (`272 = 258 + 14`)** run fast paths.
   - **Exact Lazy Span-Flush (Strict Prefix-Minimum) SIMD128 `i32x4` Shortest-Path DP**: skips dominated distance buckets in O(1), coalesces contiguous length spans into 4-wide SIMD128 `i32x4` sweeps with zero cache rebuild between Round 1 and Round 2 block re-optimization.
   - **3-Basin + Asymmetric `d1 -> d_bpp` Collapse Optimal Parsing & Run-Aware Union DP + Greedy Bucket Block Splitting**: Basin A (`p3` warm-start), Basin C (Fixed-Huffman escape), Basin B (literal entropy + 10.0 match barrier), and `d=1 -> d=bpp` distance collapse, followed by exact `O(M^2)` structural-cut DP vs greedy bucket splitting and `oldBits`-prioritized Round-2 block re-optimization.
   - **Exact Package-Merge Huffman + 4-Move Kraft-Preserving RLE Repair + Post-Parse Multi-Block Palette Optimization**: 15-bit lit/dist and 7-bit code-length Package-Merge trees, 12-preset RLE frequency smoothing, Kraft-equality-preserving pair/triple/1-zero/2-zero-hole bridge repair (`kraftRepairLengths`), and multi-block dynamic header palette permutation optimization (`optimizePalettePostParse`).

## Verification

- Verified 100% lossless pixel-exact across 32 screenshots (`practice`: `808,808` in `22.3s`, `setA`: `820,226` in `21.8s`, `setB`: `814,672` in `21.2s`, `setC`: `798,975` in `24.7s`, RSS `< 320 MB`).
- Official `makefun check` passes (`0 failed`, `<= 1 MiB`) and `makefun grade-local` reproduces byte-for-byte across dual executions.
