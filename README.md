# Squeeze Screenshots into the Smallest PNG (v9.4)

Pure JavaScript/TypeScript lossless PNG re-encoder for Node 22 (zero external dependencies, 100% deterministic, exact pixel-for-pixel RGBA8 lossless including RGB channels of `alpha = 0` pixels).

## Key Techniques

1. **Lossless Colour-Type Reduction & `bg0`-Pinned Palette Optimization (`color.mjs`)**:
   - Evaluates indexed palette (`ct=3`, `PLTE` + minimal `tRNS`), grayscale (`ct=0`, `ct=4`), RGB (`ct=2` + `tRNS` transparency keying), and RGBA (`ct=6`).
   - Multiple palette orderings: frequency-sorted (`pal-count`), border-pinned (`pal-edge0`), LZ-literal frequency (`pal-lz`), luminance (`pal-lum`), and **`bg0`-pinned Zeng adjacency + swap local search (`pal-adj`)** which pins the dominant background at index `0` so Filter-0 rows merge their `0x00` filter byte into background runs while preserving Filter-1..4 smooth adjacency.

2. **SmartUp + `EhybEnt` Hybrid Viterbi + 10-Row Dual-Strategy Strip DP + 50/50 Dual-Band Ranker (`filter.mjs`)**:
   - **SmartUp (`Exact-Up`)** on palette images (`ct=3`): applies `Filter 2 (Up)` selectively on non-trivial scanlines identical to the prior scanline (`>= 1` horizontal pixel transition), leaving solid background rows as `Filter 0` to preserve unbroken `0x00` runs.
   - **Byte-Entropy Hybrid Viterbi (`EhybEnt = min(E3, E6, Eent)`)**: blends striped LZ77+Huffman costs (`minMatch=3` and `minMatch=6`) with 0-order byte entropy across 18 stripes, followed by exact pixel-row boundary snapping (`snapBoundaries` with `±12` window and `[5, 2, 1]` binary-search stepping).
   - **10-Row Dual-Strategy Strip Viterbi DP**: scores each 10-row strip (`16`-row on `> 200KB` images) with `min(Z_DEFAULT, Z_FILTERED)` using a 32 KiB context dictionary, followed by dual-strategy `mergeWeakBands` and `snapBoundaries`.
   - **50/50 Dual-Band + Whole Ranker (`evalDualBand`)**: scores `bpp >= 2` candidates by blending 50% per-filter-run `min(Z_DEFAULT, Z_FILTERED)` with 50% whole-stream `min(Z_DEFAULT, Z_FILTERED)` at `level=6`, eliminating single-strategy blindness on mixed UI+photo screenshots without over-rewarding excessive filter switching.
   - **Fast Top-3 Rolling-32K Grey DP (`fastDpRowFilter`)** on dense greyscale screenshots (`ct=0`, `bpp=1`).

3. **64K Run-Bucket + Period-`bpp` Binary-Tree Optimal DEFLATE (`deflate.mjs`)**:
   - **64K Multiplicative-Hash Run-Bucket `BT3`**: 64K 3-byte hash BST + collision-free 64K `(b0, b3)` BST for `curSame === 3` + collision-free 64K `(b0, curSame - 4)` BST for `4 <= curSame <= 257` + O(1) `_lastRun258` fallback after BST + O(1) `UNIFORM_SKIP_FLAG` (`>= 264` remaining) for both `dist=1` and period-`bpp` solid RGB/RGBA runs + exact run-boundary & non-EXACT `l > bestLen` 2D scanline-stride probes (`rowStride`, `2*rowStride`).
   - **Zero-Allocation Inlined `fastLazyParse`**: pre-allocated typed arrays and inlined hash chains for fast cost matrices and initial block boundary estimation.
   - **True Dual-Basin 3-Pass Optimal Parsing**: always warm-starts Basin A from `minMatch=3` LZ77 and converges pure-literal Basin B (`rawFreq` + 10.0 match barrier) up to 3 passes before selecting the winning basin, with full `fullLenCap = 258` shortest-path DP (`128` on dense photos, `12` on giant `> 220k`-token streams).
   - **Exact Package-Merge Huffman + 4-Pass DP RLE Headers + Post-Split Re-Opt & Merge**: 15-bit lit/dist and 7-bit code-length Package-Merge trees, 12-preset RLE frequency smoothing, bucketed block splitting + exact `±1` token nudging + Dual-Basin post-split block re-optimization + post-reopt adjacent block merge pass.

## Verification

- Verified 100% lossless pixel-exact across 32 screenshots (`practice`: `804,104`, `setA`: `813,437`, `setB`: `808,137`, `setC`: `796,736`).
- Official `makefun check` passes and `makefun grade-local` reproduces byte-for-byte across dual executions.
