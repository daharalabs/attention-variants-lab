# NoPE: the impact of positional encoding on length generalization (added entry)

## Citation
Kazemnejad, Padhi, Natesan Ramamurthy, Das, Reddy. "The Impact of Positional Encoding on Length Generalization in Transformers." arXiv:2305.19466, v1 31 May 2023 (arXiv API `<published>`). NeurIPS 2023 (arXiv comment and PDF footer). The idea of decoder-only models without position embeddings predates it (the paper cites Tsai et al. 2019 and Haviv et al. 2022); this paper is the systematic length-generalization study.

## The problem at that moment
Perplexity-based studies had suggested that RoPE and ALiBi extrapolate better than absolute embeddings, but perplexity does not always align with downstream performance (p. 2). Nobody had compared the five common schemes (APE, T5 relative bias, ALiBi, RoPE, none) on length generalization in reasoning tasks under one controlled setup.

## Mechanism
Plain words: this is an empirical study plus a theory result, not a new layer. Train identical decoder-only Transformers from scratch with each position scheme on short examples and test on longer ones. NoPE means no positional signal at all: the causal mask alone gives the model order information, because under a causal mask each token can count how many tokens it attends to.
Setup (pp. 3-4): `~107M` weights ("base" configuration); same hyperparameters for all schemes; tasks: copy, reverse, addition, polynomial evaluation, sorting, summation, parity, LEGO, SCAN, PCFG; train lengths sampled from `U(1, L)` with `L = 20`, test from `U(1, 2L)`; metric exact-match accuracy; sinusoidal APE (the learned version cannot produce unseen positions).
Theory (pp. 2, 6): NoPE can represent both absolute and relative position; with SGD it learns attention patterns closest to T5's relative bias.

## Complexity
NoPE adds no compute and no cache beyond a standard decoder: training O(T^2 d), decode KV bytes per token `2 * H_kv * d_head * bytes` per layer, with no rotation or bias terms.

## What it buys / what it costs
Buys: aggregate length-generalization ranking over 10 tasks (mean reciprocal rank, Fig. 1, p. 2): NoPE 0.69, T5 relative bias 0.55, ALiBi 0.50, Rotary 0.33, APE 0.22; no extra computation versus explicit PEs.
Costs: results are at ~107M parameters on synthetic algorithmic tasks, not at LLM scale or on natural language (p. 3); NoPE is trained from scratch, so it does not help extend existing RoPE checkpoints; the paper's finding that scratchpad does not always help and depends on format shows the confound of task formatting (p. 2).

## When I would pick it
As a baseline in length-generalization experiments and as the conceptual root of "drop the position embedding" ideas (the course's DroPE item builds on this line); not for adapting a pretrained RoPE model.

## Implementation notes for our PyTorch reproduction
- NoPE = a standard causal decoder with `positions` never added to embeddings or q/k; make sure the causal mask is present (it is the only order signal).
- To compare fairly use identical hyperparameters across PEs and the same seeds; evaluate each task on lengths up to `2L`.
- T5 relative bias: a learned scalar per head per bucketed distance, added to q.k logits; distances beyond a threshold share one parameter (p. 3).
- ALiBi: linearly growing negative bias per head (slopes as in the ALiBi paper).
- Report mean reciprocal rank across tasks plus per-task exact-match accuracy.

## Reported results worth reproducing
- Fig. 1 (p. 2): MRR APE 0.22, Rotary 0.33, ALiBi 0.50, T5 0.55, NoPE 0.69 across 10 tasks.
- Fig. 2 (p. 4): aggregate rankings by group (primitive, math and reasoning, classic length-generalization sets) with NoPE and T5 on top.
- Attention distributions: NoPE and T5 attend to both near and far positions; ALiBi to recent; Rotary and APE to no particular positions (p. 2).

## Connections
Directly contradicts the assumption behind RoPE/ALiBi extrapolation fixes; compare with ALiBi, xPos and YaRN. The 2025 DroPE idea of dropping rotary embeddings after pre-training is the follow-on in this knowledge base (other era file).
