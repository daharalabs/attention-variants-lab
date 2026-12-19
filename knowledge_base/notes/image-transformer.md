# Image Transformer: block-local self-attention

## Citation
- **Title:** Image Transformer
- **Authors:** Niki Parmar, Ashish Vaswani, Jakob Uszkoreit, Łukasz Kaiser, Noam Shazeer, Alexander Ku, Dustin Tran (7 authors; first author Parmar)
- **arXiv:** [1802.05751](https://arxiv.org/abs/1802.05751), v1 submitted 2018-02-15
- **Venue:** ICML 2018 (PMLR 80; page 1 footer "Proceedings of the 35th International Conference on Machine Learning, Stockholm, Sweden, PMLR 80, 2018")

## The problem at that moment
Treating an image as a sequence of pixels makes global self-attention cost O(h·w·l_m·d) with `l_m` up to the whole image: a 32x32 colour image has 3072 positions per sequence, "rendering attending to all positions impractical" (p. 4). Autoregressive pixel models (PixelCNN) had small receptive fields.

## Mechanism
Plain words: split the image into **query blocks** and give each block a larger **memory block** that contains it plus already-generated neighbours. All queries in a block share the same memory matrix, so the whole thing is still two ordinary matmuls per block and all blocks run in parallel (p. 4). Two layouts:
- **1D local attention:** flatten the image in raster order, take non-overlapping query blocks of length `l_q`, and let each attend to its own block plus `l_m` previously generated pixels (p. 5).
- **2D local attention:** rectangular query blocks of size `h_q × w_q` in image space, with memory extending `h_m` rows above and `w_m` columns left and right (p. 5).

In both, positions not yet generated are masked inside the query and memory blocks (p. 5). Attention inside a block is standard multi-head scaled dot-product. Shapes: query block `[B, H, n_blocks, l_q, d]`, memory block `[B, H, n_blocks, l_q + l_m, d]`.

## Complexity
Time O(h·w·l_m·d) per layer for sequence of h·w positions (p. 4), linear in image size for fixed memory block. Decode KV cache: only the last `l_m + l_q` positions per layer are needed at any pixel, `2·L·H·d_k·(l_q + l_m)·bytes` rather than whole-image (my derivation).

## What it buys / what it costs
- Buys: bigger images than global attention; a large effective receptive field after stacking layers ("up to 256 pixels", p. 2); state of the art at the time on ImageNet generation (3.83 -> 3.77 bits/dim, abstract) and matches PixelCNN++ on CIFAR-10.
- Costs: hand-chosen locality; 1D local becomes dominated by pixels to the left rather than above; overlapping memory blocks recompute context; the model is image-specific and was not evaluated at very long contexts.

## When I would pick it
Images or any data with a grid structure where a block-local receptive field is natural; later sparse and window attentions generalise the same idea.

## Implementation notes for our PyTorch reproduction
- CIFAR-10 / unconditional 1D local runs: `l_q = 256`, total memory 512 (p. 6).
- Categorical CIFAR-10 config: 12 layers, d = 512, 4 heads, FFN 2048, dropout 0.3; DMOL: 14 layers, d = 256, 8 heads, FFN 512, dropout 0.2 (p. 6). ImageNet: 12 layers, d = 512, 8 heads, FFN 2048, dropout 0.1 (p. 7).
- Colour channels handled by channel-specific embeddings (a set of 256 d-dimensional embeddings per channel) and position encodings in two coordinates (p. 3).
- Adam with the Transformer warmup schedule; sampling temperature 0.8 for super-resolution (p. 8).
- Pad with zeros for incomplete blocks; mask future positions inside the memory block.

## Reported results worth reproducing
Table 4 (p. 7), bits/dim: CIFAR-10 test PixelCNN++ 2.92, PixelSNAIL 2.85, Image Transformer 2.90 (1D local, `l_q = 256`, both categorical and DMOL); ImageNet validation: Gated PixelCNN 3.83, PixelSNAIL 3.80, Image Transformer 3.77 (checkpoint averaged). Memory size ablation (8-layer, categorical): bsize 8 gives 4.06, 16 gives 3.47, 64 gives 3.13, 256 gives 2.99.

## Connections
- Precedes: Sparse Transformer (2019) strided/fixed patterns and Longformer sliding windows; Sparse Transformer compares directly with it on CIFAR-10 (2.90 vs 2.80).
- Fixed from the Transformer: quadratic cost for long sequences. Built on the Transformer (2017); same first-author group as Shaw et al.
