# Exploring Structured Storage for Attention KV Data

**Status:** exploratory research note; no novelty or performance claim established  
**Last updated:** 2026-12-18

## Idea

Explore whether attention key/value (KV) tensors—or other inference tensors—can be stored in a representation that reduces data movement or enables more efficient access, with values decoded on demand or consumed directly by the operation.

The motivating intuition has two related parts:

- **Layout:** arrange values (for example, in tiles or interleaved groups) to make the access patterns of interest more locality-friendly.
- **Representation:** aggregate repeated or correlated values, store a compact description, and reconstruct only requested values or blocks. Lossless coding applies only where the data has exploitable structure; lossy coding/quantization trades numerical error for fewer bytes.

The target is not merely to make a reshape call faster. The stronger opportunity would be to avoid materializing a full dense temporary and let the downstream operation work from the structured representation, if its access pattern and implementation permit it.

## Questions

1. Do real model KV tensors exhibit exploitable structure across positions, channels, heads, layers, or requests? How does it vary by model, layer, context, and generation step?
2. Does that structure persist as new KV entries are appended, or would updates force expensive recompression/reorganization?
3. Can attention consume a compressed/structured representation directly, rather than decode a complete dense tensor first?
4. What is the end-to-end cost, including encoding, append/update, metadata, allocation, synchronization, reads, decode, and downstream compute?
5. Which workloads benefit: decode, prefill, long context, batching, CPU, or GPU? What are the accuracy or output-quality costs for lossy representations?
6. How do candidate approaches compare with established KV quantization/compression, low-rank/residual methods, blocked layouts, and existing attention kernels?
7. If a measurable benefit exists, what narrowly scoped implementation and tests would be appropriate for an upstream open-source contribution?

## Distinguish the problem types

- **Layout conversion** changes where values reside without reducing their count.
- **Lossless structured coding** can reduce storage only for inputs with exploitable structure; arbitrary tensors need not compress.
- **Quantization or lossy compression** reduces representation size by accepting bounded error.
- **Direct computation on an encoded representation** may avoid full reconstruction and is a different, potentially more valuable target than encode-then-decode.
- **Fast matrix multiplication complexity** concerns the asymptotic growth of arithmetic operations with matrix dimension; it does not by itself imply a storage codec or a faster tensor-layout conversion.
- **In-place permutation** may reduce extra storage, but values still have to move and access may become less regular. Compare it empirically with out-of-place reordering.

## Preliminary local proof of concept

A small CPU C++ microbenchmark compared row-major, tiled, interleaved-tile, and an exact block codec on synthetic matrices deliberately constructed to have repeated structure. The codec represents each tile using a shared baseline plus row offsets.

For a 4096x4096 float32 matrix and tile size 32, the dense representation used 64 MiB while the encoded representation used 4 MiB. Reading 128 rows, 128 columns, or a mixed set took approximately 144, 169, and 158 microseconds for the codec, versus 98, 4663, and 1867 microseconds for row-major storage. Encoding took approximately 10.7 milliseconds in that setup. In a negative control, none of 100 random 32x32 tiles were exactly representable by this codec.

Artifacts from this prototype are not included here; they are available in the original local experiment workspace. The results demonstrate only that a hand-crafted representation can help a matching synthetic access pattern. They do **not** establish that real model KV has this structure, that the method is novel, or that end-to-end inference improves. The codec's row-read path was slower than dense row-major, and performance depends on data, workload, and implementation.

## Next experiments

1. Capture real KV tensors from a small model across layers, heads, positions, context lengths, and generation steps. Characterize exact and approximate compressibility without assuming the synthetic structure.
2. Compare dense, tiled/interleaved, exact structured, quantized, and residual-coded representations. Report bytes, metadata, encode/decode time, append cost, random-access latency, and numerical error.
3. Benchmark the complete consumer path, including any required conversion and attention computation. Avoid comparing only the codec while excluding its setup or update costs.
4. Sweep tile sizes, sequence lengths, batch sizes, reuse counts, and relevant hardware. Repeat runs and retain raw data.
5. Compare against existing methods and implementations before making novelty claims. Proceed to an upstream patch only if a realistic workload shows a reproducible end-to-end benefit.

## Research and career framing

This is a direction to investigate, not a claim of a paper result. A credible contribution would need a precise representation, correctness or error analysis, realistic workloads, reproducible end-to-end gains, comparison to prior work, and a practical implementation. A rigorous benchmark or focused open-source contribution may be valuable even if the idea is not novel enough for a paper.

A future literature review (including with a research-capable model) should be citation-driven and explicitly check prior art in KV quantization/compression, low-rank/residual methods, blocked/swizzled layouts, and compressed-domain attention. Keep theoretical matrix-multiplication advances separate unless a concrete connection is demonstrated.
