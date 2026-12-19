# Era 2 (2021-2023): misdatings, misattributions and unverified items

Checked 2026-12-19 against the arXiv API (`export.arxiv.org/api/query?id_list=...`, field `<published>`), GitHub API commit/creation dates, and the papers' own text.

## 1. The DeltaNet date (ERA V5 Session 8 course lecture, not public)
Claim: the lecture places the DeltaNet paper in 2024.
Finding: incomplete rather than wrong. The delta rule for linear attention dates from 2021; the 2024 paper contributes the DeltaNet name as used today and the sequence-parallel training algorithm.
- The delta rule for linear attention is Schlag, Irie, Schmidhuber, "Linear Transformers Are Secretly Fast Weight Programmers", arXiv 2102.11174, v1 2021-02-22, ICML 2021 (first page of the PDF). The paper itself calls the model a "Delta Network" (p. 9, Table 4).
- Its immediate precursor is Schlag, Munkhdalai, Schmidhuber, "Learning Associative Inference Using Fast Weight Memory", arXiv 2011.07831, v1 2020-11-16 (cited at p. 4 as the inspiration). The rule itself is Widrow-Hoff 1960, and fast weight programmers date to Schmidhuber 1991-93 (both cited at pp. 2, 4).
- The 2024 paper is Yang, Wang, Zhang, Shen, Kim, "Parallelizing Linear Transformers with the Delta Rule over Sequence Length", arXiv 2406.06484, v1 2024-06-10. It introduces the hardware-efficient, sequence-parallel training algorithm (Householder-product representation) that made "DeltaNet" practical at 1.3B/100B tokens. It applies the name DeltaNet to the 2021 model and cites Schlag et al. 2021 as "[DeltaNet; 101]" (abstract/intro text; reference [101] is Schlag, Irie, Schmidhuber, ICML 2021).
- Complete framing: delta rule in linear attention 2021; the DeltaNet name applied retroactively and parallelised training 2024; Gated DeltaNet later (other era file).

## 2. Identifier check
All 18 arXiv IDs recorded for the mechanisms below were checked against the arXiv API and every title matched. No ID was wrong:
2102.11174, 2104.09864, 2108.12409, 2205.14135, 2307.08691, 2306.15595, 2305.13245, 2309.00071, 2309.17453, 2310.06825, 2307.08621, 2312.00752, 2312.06635, 2212.10554, 2212.14052, 2305.16300, 2307.09288, 2308.12950.
Exact titles (as returned by the API) differ in wording from the short names commonly used for these: FlashAttention ("...Fast and Memory-Efficient Exact Attention with IO-Awareness"), YaRN ("YaRN: Efficient Context Window Extension of Large Language Models"; first author listed as Bowen Peng, who is the Reddit user bloc97), Mamba, RetNet ("Retentive Network: A Successor to Transformer for Large Language Models"), GQA ("GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"), H3 ("Hungry Hungry Hippos: Towards Language Modeling with State Space Models"), xPos ("A Length-Extrapolatable Transformer", whose model is named LeX Transformer and whose embedding XPOS). Note xPos is by Sun et al., the same first author as RetNet.

## 3. Misdating traps
- arXiv ID month is the announcement month, not the submission month. YaRN is `2309.00071` but v1 was submitted 2023-08-31 (`<published>` 2023-08-31T18:18Z). S4 is `2111.00396` but v1 was submitted 2021-10-31. Date by `<published>`, not by ID.
- RoPE is 2021, not 2022 or 2023. RoFormer v1 is 2021-04-20. The YaRN paper cites it as "Su et al., 2022" (the arXiv version year in its reference list); the latest arXiv PDF carries the date line "November 9, 2023". Both are later versions; the mechanism dates from March 2021 (see 4).
- Mamba is 2023-12-01 (v2 31 May 2024); GLA is 2023-12-11 (published at ICML 2024). Citations by publication year say 2024.
- Mistral 7B: the model and announcement (mistral.ai, dated September 27, 2023) preceded the arXiv paper (2023-10-10) by 13 days. The timeline should use the release date.
- Llama 2 and GQA: GQA is used only in the 34B and 70B models (Llama 2 paper Table 1, p. 6; text p. 5). The 34B was trained but not released (p. 4), so among released models only 70B uses GQA. The 7B and 13B are multi-head attention.
- Code Llama's "RoPE base 10^4 to 10^6" is described by the Code Llama paper as changing the base period (p. 4) and by YaRN as "NTK-aware" scaling with the base set manually (YaRN p. 4 footnote, "adjusted base frequency"); the two papers use different names for the same operation.
- H2O: the arXiv API returns the title as "H$_2$O: ...", which is a LaTeX artefact; the title is "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models".

## 4. First appearance before the well-known paper
- RoPE: Jianlin Su's blog post kexue.fm/archives/8265 is dated 2021-03-23 (Wayback snapshot of 2021-04-17T23:37:03Z: byline, "Mar. 23, 2021" citation line, comments dated March 23rd, 2021). ZhuiyiTechnology/roformer was created 2021-03-22 and its README describes RoPE and links the post in the commit of 2021-03-23T13:27:58Z. arXiv v1 followed on 2021-04-20. The ALiBi paper (p. 4) notes RoPE was popularised in the open by GPT-J.
- Position Interpolation: kaiokendev's SuperHOT blog entry "Extending Context to 8K" scales RoPE positions by 1/4 (`t *= 1/4`), i.e. the same linear scaling, about a week before the PI paper (arXiv 2023-06-27). The entry was shared on r/LocalLLaMA (post 14fgjqj, created 2023-06-21T19:14:58Z per the Arctic Shift archive mirror) and the Wayback Machine holds it in a snapshot of 2023-06-21T07:12:10Z; the blog's own changelog says 6/20/23, which no capture confirms. The registry dates the mechanism 2023-06-21 and credits kaiokendev. PI states the blog as concurrent work (p. 3), and Hugging Face transformers PR 24653 credits linear scaling to kaiokendev.
- NTK-aware scaling: not a paper. Reddit post by bloc97, r/LocalLLaMA id 14lz7j5, title "NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning and minimal perplexity degradation.", created_utc 1688026889 = 2023-06-29T08:21:29Z (read from an archive mirror of the Reddit API object). It was posted two days after PI. Formalised in YaRN (arXiv 2023-08-31), App. A.2.
- Dynamic NTK: Reddit post by emozilla, r/LocalLLaMA id 14mrgpr, "Dynamically Scaled RoPE further increases performance of long context LLaMA with zero fine-tuning", created_utc 1688103246 = 2023-06-30T05:34:06Z (read from the Arctic Shift archive mirror). It followed the bloc97 thread by about a day, and HF transformers PR 24653 (opened 2023-07-04T17:36Z) already links it.
- NTK-by-parts: GitHub PR jquesnelle/scaled-rope#1 by bloc97, opened 2023-07-07, merged 2023-07-09 (GitHub API).
- Mistral SWA: sliding-window attention is from Longformer (2020) and Sparse Transformer (2019), which Mistral cites; Mistral popularised it in a large LLM.
- ALiBi, FlashAttention, attention-sinks, YaRN code: repositories were created 0-8 days before the arXiv papers (ALiBi 2021-08-24 vs 2021-08-27; flash-attention 2022-05-19 vs 2022-05-27; streaming-llm same day; YaRN "publish" commit 2023-08-31, same day). Repository creation dates do not prove public visibility, so these were not used as launch dates.
- GQA: Rabe (2023) independently developed it with a public implementation (GQA paper p. 4). MQA is Shazeer 2019.
- RWKV: BlinkDL/RWKV-LM repository created 2021-08-08 (first commit 2021-08-09), long before the paper (2023-05-22); early code was not inspected, so the registry keeps the arXiv date.
- Softmax-off-by-one (Miller 2023) is cited by the attention-sink paper (p. 6) as an alternative sink fix; its date was not checked.

## 5. Internal inconsistencies found in sources
- YaRN (arXiv v3): main-text Eq. 9 writes Position Interpolation as `g(m) = s * m, h(theta) = theta` with `s = L'/L`, while Appendix A.1 Eq. 16 gives `m L / L'` (that is, `m / s`). The `m / s` form is correct. Using Eq. 9 literally would stretch positions instead of compressing them.

## 6. Could not verify
- The Reddit timestamps (bloc97's NTK-aware post, emozilla's Dynamic NTK post, the post sharing kaiokendev's blog) were read from an archive mirror of Reddit's API objects (Arctic Shift), not from reddit.com, which blocks automated clients. They are consistent with PI (2023-06-27) and HF PR 24653 (2023-07-04).
- The exact first-publication time of kaiokendev's blog entry: its changelog says 6/20/23, but the earliest capture is 2023-06-21T07:12:10Z, so the registry uses 2023-06-21.
- Whether Mamba appeared on OpenReview (an ICLR 2024 submission) before 2023-12-01 (the OpenReview API needs a bot challenge); the registry uses 2023-12-01.
- Venues for FlashAttention, FlashAttention-2, RoFormer, YaRN, RetNet, Mamba, xPos, Hyena, H2O, Llama 1/2, Code Llama, PaLM, RWKV: not stated on their arXiv records or PDF first pages, so `venue` is null. Confirmed venues: delta rule (ICML 2021), ALiBi (ICLR 2022), S4 (ICLR 2022), H3 (ICLR 2023), GQA (EMNLP 2023), Landmark (NeurIPS 2023), NoPE (NeurIPS 2023), StreamingLLM (ICLR 2024), GLA (ICML 2024).
- Meta's release dates for Llama 2 (2023-07-18 arXiv) and Code Llama (2023-08-24 arXiv) were not checked against their announcement pages.
- Numeric results of Hyena (WikiText/Pile tables), RWKV benchmark tables and Llama 1 benchmark tables were not read; the notes quote only numbers that were read and say so.

## 7. Tooling note
`pdftotext` was not installed; text was extracted with PyMuPDF (`knowledge_base/text/<id>.txt`). Other agents wrote some of the same text files in a different page-marker format (`=====PAGE n=====`), which is equivalent.
