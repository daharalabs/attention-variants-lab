# Memory-compressed attention (and the decoder-only Transformer)

## Citation
- **Title:** Generating Wikipedia by Summarizing Long Sequences
- **Authors:** Peter J. Liu, Mohammad Saleh, Etienne Pot, Ben Goodrich, Ryan Sepassi, Lukasz Kaiser, Noam Shazeer
- **arXiv:** [1801.10198](https://arxiv.org/abs/1801.10198), v1 submitted 2018-01-30
- **Venue:** ICLR 2018 (first page: "Published as a conference paper at ICLR 2018")

## The problem at that moment
Summarising many source documents into a Wikipedia lead section needs inputs of thousands to tens of thousands of tokens. The standard Transformer encoder-decoder runs out of memory and stopped improving beyond L of roughly 500-1000 and "is unable to learn at L = 2000" (p. 8). A new architecture had to attend over much longer sequences (abstract, p. 1).

## Mechanism
Plain words: two changes to Transformer self-attention. (1) Drop the encoder: concatenate input `m` and output `y` into one sequence `(m_1..m_n, δ, y_1..y_η)` and train a decoder as a plain language model (T-D, p. 5). (2) Make the attention layers cheaper in two alternating ways (T-DMCA, p. 5):
- **Local attention:** split tokens into blocks of 256 and attend only within a block (activations linear in length).
- **Memory-compressed attention:** after the Q, K, V projections, reduce the number of **keys and values** with a strided convolution (kernel 3, stride 3); the number of queries is unchanged, so each query still sees the whole sequence at 1/3 the resolution.

$$\mathrm{Attention}(Q,K',V')=\mathrm{softmax}\!\Big(\frac{QK'^\top}{\sqrt{d_k}}\Big)V',\quad K'=\mathrm{conv}_{k=3,s=3}(K),\ V'=\mathrm{conv}_{k=3,s=3}(V)$$

Shapes: `Q [B, H, T, d_k]`, `K', V' [B, H, T/3, d_k]`, scores `[B, H, T, T/3]`. The final decoder is five layers alternating **L**ocal and **M**emory-compressed attention (LMLML), versus six identical layers in the Transformer (p. 5). Causal masking applies in both.

## Complexity
Memory-compressed layers: O(T²/c) with compression factor c = 3 (attention matrix `T × T/3`); local layers: O(T·b) with b = 256. Decode KV cache per token in a memory-compressed layer shrinks by c to `2·H·d_k·bytes/3`, an early example of shrinking keys and values along the sequence axis (my derivation; the paper counts activations, not cache bytes). "These modifications ... allow us in practice to process sequences 3x in length over the T-D model" (p. 5).

## What it buys / what it costs
- Buys: input lengths up to L = 11,000 trained and still improving; decoder-only framing halves parameters and receives loss on input tokens too (p. 5); a decoder-only Transformer for long-input transduction, which the authors say they "introduce" (abstract); GPT-1 cites it as its Transformer decoder (ref. [34]).
- Costs: convolutional compression blurs local detail inside keys and values (a lossy memory); alternating local/global layers is a hand-crafted pattern; strongly task-specific evaluation (Wikipedia lead sections); extractive stage (tf-idf) matters a lot (Table 3).

## When I would pick it
When memory dominates and a coarse global view is adequate; the key/value-compression idea reappears in latent KV caches (MLA) and block-compressed sparse attention.

## Implementation notes for our PyTorch reproduction
- Tokenisation: 32,000 sub-word vocabulary; training with tensor2tensor; Transformer base v1 hyperparameters for T-ED, 1M steps (p. 6).
- Inference: beam 4, length penalty 0.6 (p. 6).
- Strided conv for K and V only, with causal masking implemented on the compressed positions (a query may attend to compressed blocks fully behind it); padding rules are not specified in the main text.
- One MoE layer (128 or 256 experts) added in the best configurations (p. 5, 8).
- Local blocks: 256 tokens, masks prevent attending to future keys.

## Reported results worth reproducing
Table 4 (p. 8), test perplexity (log) / ROUGE-L: seq2seq-attention L = 500 5.05 / 12.7; Transformer-ED L = 500 2.47 / 34.2; Transformer-D L = 4000 2.22 / 33.6; T-DMCA L = 11000 no MoE 2.05 / 36.2; T-DMCA MoE-128, L = 11000 1.93 / 37.9; T-DMCA MoE-256, L = 7500 1.90 / 38.8. Extractor matters (Table 3, L = 500): cheating 1.73 / 59.3 vs tf-idf 2.47 / 34.2 vs identity 4.80 / 4.0.

## Connections
- Fixed from the Transformer encoder-decoder: memory at long L; removed the encoder.
- Preceded Image Transformer (2018-02, local blocks) and Sparse Transformer (2019); Routing Transformer cites this alternating coarse/local design (p. 2 of that paper).
- Later: GPT-1 and every decoder-only LLM; compressed K/V in MLA and DeepSeek sparse attention.
