# Squeeze Screenshots into the Smallest PNG

Pure Node 22 JavaScript/TypeScript lossless PNG compressor built for make.fun's *Squeeze screenshots into the smallest PNG, 27 November 2026* bounty.

## Architecture
- **`color.mjs`**: Exact lossless colour-type reduction (`0`, `2`, `3`, `4`, `6`, `tRNS` keying) plus count, border-0, luminance, LZ77-literal-frequency, and Zeng adjacency-optimized palette orderings.
- **`filter.mjs`**: Dual-basin global 5-state Viterbi filter DP over per-row LZ77+Huffman costs (`minMatch=3` and `minMatch=6`), lazy multi-scale band filtering, weak-band merging, exact pixel-row boundary snapping, and targeted lookahead row polish.
- **`deflate.mjs`**: Run-Bucket Binary-Tree LZ77 (`BT3`) match finder with O(1) uniform-run DP skip and 2D scanline-stride distance probing, Dual-Basin undamped shortest-path DP optimal parsing with exact integer-Huffman polish, exact Package-Merge length-limited Huffman coding, 3-pass exact DP RLE dynamic tree headers, and two-stage optimal block splitting with post-split re-optimization and ±1 token boundary nudging.
- **`png.mjs` / `main.ts`**: Minimal valid 8-bit non-interlaced PNG codec (`IHDR`, `PLTE`, `tRNS`, single `IDAT`, `IEND`) and deterministic single-run entrypoint with `inflateSync` verification.
