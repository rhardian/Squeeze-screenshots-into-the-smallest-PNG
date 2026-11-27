# Squeeze Screenshots into the Smallest PNG (v7.4)

Pure JavaScript/TypeScript lossless PNG re-encoder for Node 22 (zero external dependencies, 100% deterministic, exact pixel-for-pixel RGBA8 lossless including RGB channels of `alpha = 0` pixels).

## Key Techniques

1. **Lossless Colour-Type Reduction & `bg0`-Pinned Palette Optimization (`color.mjs`)**:
   - Evaluates indexed palette (`ct=3`, `PLTE` + minimal `tRNS`), grayscale (`ct=0`, `ct=4`), RGB (`ct=2` + `tRNS` transparency keying), and RGBA (`ct=6`).
   - Multiple palette orderings: frequency-sorted (`pal-count`), border-pinned (`pal-edge0`), LZ-literal frequency (`pal-lz`), luminance (`pal-lum`), and **`bg0`-pinned Zeng adjacency + swap local search (`pal-adj`)** which pins the dominant background at index `0` so Filter-0 rows merge their `0x00` filter byte into background runs while keeping Filter-1..4 smooth adjacency.

2. **Dual-Basin Viterbi Filter DP + Local-Window Snap + Fast Top-3 Rolling-32K Grey DP (`filter.mjs`)**:
   - Computes striped LZ77+Huffman row cost matrices (`minMatch=3` for UI/LZ rows; `minMatch=6` + hybrid `min(E, Ef)` for smooth photo patches) and runs 5-state Viterbi DP across switch penalties `[0..4000]`.
   - Adaptive `band32` / `band16` lazy filtering, local-window `mergeWeakBands`, and exact pixel-row `snapBoundaries`.
   - Fast 1-pass top-3 rolling-32K DP row filter (`fastDpRowFilter`) on dense greyscale screenshots (`ct=0`, `bpp=1`) evaluating each scanline directly against live mixed-filter 32 KiB history.

3. **Period-`bpp` + Run-Bucket Binary-Tree Optimal DEFLATE (`deflate.mjs`)**:
   - **Run-Bucket + Period-`bpp` BT3 Match Finder**:
     - `curSame === 258` (`dist=1`) and `sameBpp === 258` (`dist=bpp` solid RGB/RGBA runs on Filter-0 rows) bypass BST search in `O(1)` and tag interior runs (`>= 264` bytes remaining) with `UNIFORM_SKIP_FLAG` for exact 1-cycle DP jumps.
     - Collision-free 4-byte bucket `(b0, nextByte)` for `curSame === 3` eliminates giant `h(0,0,0)` collisions; collision-free 64K `(b0, curSame)` BST buckets for `4 <= curSame <= 257`.
     - Bit-packed `(dsym, dist-1, len, flags)` matches eliminate distance-symbol lookups in the hot DP loop; 2D scanline-stride probes (`rowStride`, `2*rowStride`) capture vertical UI coherence.
   - **Dual-Basin Undamped Shortest-Path DP**:
     - Compares LZ77 warm-start (Basin A) against pure raw-byte literal entropy + high match barrier (Basin B) on dense/photo blocks, skipping Basin B on clean UI blocks (`bitsA < 0.62 * rawEntBits`).
     - Multi-tier pixel-aligned length stepping (`bpp` / `2*bpp` / `4*bpp`) recovers full-length optimal match breakpoints up to 258 at a fraction of the cost.
     - Exact Package-Merge length-limited Huffman coding (15-bit lit/dist, 7-bit code-length), multi-preset RLE frequency smoothing, 4-pass exact DP RLE dynamic header encoding, and two-stage bucketed block splitting + exact ±1 token boundary nudging + post-split block re-optimization.

## Verification

- Verified lossless pixel-exact across 32 screenshots (official practice set + 3 unseen synthetic sets `setA`, `setB`, `setC`).
- Official `makefun check` passes and `makefun grade-local` reproduces byte-for-byte across dual executions.
