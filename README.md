# Squeeze Screenshots into the Smallest PNG (v16.0)

Pure JavaScript/TypeScript + programmatic WebAssembly SIMD128 lossless PNG re-encoder for Node 22 (zero external dependencies, zero precompiled binary blobs, 100% deterministic byte-for-byte, exact pixel-for-pixel RGBA8 lossless including RGB channels of `alpha = 0` pixels).

## Key Techniques

1. **Automatic Multi-Ramp Shadow-`PLTE` for Greyscale Screenshots (`filter.mjs`, `main.ts`)**:
   - Detects high-contrast linear anti-aliased text/UI ramps `(bg -> c1 -> c2 -> c3 -> fg)` on opaque 8-bit greyscale screenshots (`< 256` unique shades) and places each ramp in a contiguous step-1 shadow block `[b .. b+4]` inside spare palette slots while preserving smooth continuous greyscale ranges for wallpapers and gradients.
   - Uses separable 2D witness affinity voting, horizontal/vertical flat-background run propagation, and 2D relaxation (`COST_LUT`) so every text glyph across multiple foreground/zebra-stripe colors collapses to identical `±1..±4` predictive residuals (`Sub`/`Up`/`Paeth`), then automatically reverts pure `Filter 0` rows back to the un-split base palette and trims trailing unused `PLTE` entries.

2. **Lossless Colour-Type Reduction & Dual-Plan 16-Row Palette Recombination (`color.mjs`, `filter.mjs`, `main.ts`)**:
   - Evaluates indexed palette (`ct=3`, `PLTE` + minimal `tRNS`), grayscale (`ct=0`, `ct=4`), RGB (`ct=2` + `tRNS` transparency keying), and RGBA (`ct=6`).
   - Evaluates multiple palette orderings: frequency-sorted (`pal-count`), border-pinned (`pal-edge0`), LZ-literal frequency (`pal-lz`), luminance (`pal-lum`), `bg0`-pinned Zeng adjacency (`pal-adj`), index-2 pinned `pal-adj2`, and Multi-Ramp Shadow-`PLTE` (`pal-ramp`).
   - **Dual-Plan 16-Row Palette Recombination (`:rec16`)**: selects exact `Filter 0` vs `SmartUp` (`Filter 2` on non-trivial identical scanlines) per 16-row strip with 32K backward context while preserving 100% exact post-parse multi-block palette permutation optimization.

3. **Bidirectional L6 Strip Viterbi, Boundary Transition Polish & Centered-Window L6 Post-Filter (`filter.mjs`)**:
   - **Bidirectional L6 `memLevel=8` 8-Row Strip Viterbi (`0.65 * fwd32K + 0.35 * bwd32K`) + WideSnap (`±14`, `[8,4,2,1]`, `32K` dict, cross-plan memoized + strategy-locked)**: locks onto UI toolbars, photo cards, and alpha regions on mixed rich/alpha screenshots with zero Linux glibc `mmap`/`munmap` overhead (every zlib buffer `<= 64 KB`), plus **Two-Block UI<->Photo Split Scoring** on dense photo-card layouts (`> 175KB` L3) and UI-dominant RGBA (`ct=6 && f0 < f4`).
   - **Dual-Plan Filter Recombination (`bidi8rec`) + Boundary-Zone 1-Row Centered L6 Polish (`polishTransitionsL6`)**: selectively recombines `bidi8p55` and `bidi8p25` on contiguous disagreement runs, then refines scanlines within `±2` rows of filter transitions on mixed rich/alpha layouts (`<= 175KB`).
   - **Centered-Window L6 Rolling-32K Post-Filter (`postFilterCenteredL6`)**: refines scanlines inside a `[y-2 .. y+2]` centered window with full 32K backward dictionary at zlib level 6 (`memLevel: 8`).
   - **Memoized 50/50 Dual-Band + Whole Ranker (`evalDualBand`)** across all non-trivial filter candidates.

4. **Programmatic WebAssembly SIMD128 30-Bucket Optimal DEFLATE (`wasm_deflate.mjs`, `deflate.mjs`)**:
   - **Readable Pure-JS WebAssembly + SIMD128 Bytecode Builder (`wasm_deflate.mjs`)**: emits a compact pure-JS WASM module at startup with `matchLenSimd`, hybrid **64K Run-Bucket BT3 + Short-Distance 64K HC3 + 4-Byte 64K HC4 (`!isRun`) + O(1) `LAST_BPP258` + Multi-Stride 2D Probes (`d=1, 2, bpp, 2*bpp`, full-window `k*rowStride`, `rowStride ± bpp`)** accelerated by SIMD128 bucket-zeroing, `ctz` bitmask collection, 32-bit `w3` prefix filtering, and **Dual-Stride Asymmetric 258-Tail (`272 = 258 + 14`)** run fast paths.
   - **Exact 8-Lane Unrolled SIMD128 Lazy Span-Flush Shortest-Path DP**: uses `minDistTC` early-break, hoisted path-value computation, running pointers, and 8-lane `i32x4` SIMD128 sweeps with zero cache rebuild between Round 1 and Round 2 block re-optimization.
   - **3-Basin + Asymmetric `d1 -> d_bpp` Collapse Optimal Parsing & Edge-Aware 56-Block Splitting** with exact `O(M^2)` structural-cut DP vs edge-probed greedy bucket splitting and Round-2 + Pass-2b block re-optimization.
   - **Exact Package-Merge Huffman + O(N) Exact RLE DP + 4-Move Kraft-Preserving RLE Repair + Post-Parse Multi-Block Palette Optimization**.

## Verification

- Verified 100% lossless pixel-exact across 32 screenshots (`practice`: `815,479` in `18.4s`, `setA`: `828,577` in `16.8s`, `setB`: `815,379` in `17.1s`, `setC`: `799,610` in `19.2s`, peak RSS `< 285 MB`, zero `memLevel: 9` calls).
- Official `makefun check` passes (`0 failed`, `<= 1 MiB`) and `makefun grade-local` reproduces byte-for-byte across dual executions.
