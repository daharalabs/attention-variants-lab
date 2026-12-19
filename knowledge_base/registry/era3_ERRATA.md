# Era 3 (2024-2026) errata: misdatings, misattributions and inconsistencies

Checked 2026-12-19. Sources: arXiv API `<published>` (v1), GitHub commit history (`gh api`), Hugging Face repo history (HF API), vendor pages named in each item. Page numbers are PDF pages.

## A. Identifier check
All 14 arXiv IDs the registry records for this era were checked against the arXiv API and every title matched (MLA 2405.04434, DeltaNet 2406.06484, Gated DeltaNet 2412.06464, Differential Transformer 2410.05258, Titans 2501.00663, MiniMax-01 2501.08313, NSA 2502.11089, MoBA 2502.13189, Gated Attention 2505.06708, gpt-oss 2508.10925, Kimi Linear 2510.26692, DroPE 2512.12167, MiMo-V2-Flash 2601.02780, Depth Delusion 2601.20994). DeepSeek-V4 is arXiv 2606.19348 (taken from its Hugging Face model card, then verified against the API). Qwen3-Next has no paper. DSA has a GitHub report (Sept 2025) and a later arXiv paper (2512.02556).

## B. Claims in the ERA V5 Session 8 course lecture (not public)

The items below check statements made in the ERA V5 Session 8 course lecture (not public) and its accompanying notes against public sources. They are paraphrased, not quoted.

1. **Invention of sparse or top-k attention.** The lecture attributes the invention of sparse, top-k attention to DeepSeek. This is wrong as stated: sparse and top-k attention predate DeepSeek's work by years. arXiv v1 dates from the API:
   - Sparse Transformer (Child et al.), 2019-04-23, arXiv 1904.10509
   - Explicit Sparse Transformer (Zhao et al.; explicit top-k selection of attention weights), 2019-12-25, arXiv 1912.11637
   - Reformer (LSH bucket attention), 2020-01-13, 2001.04451; Routing Transformer, 2020-03-12, 2003.05997; Longformer, 2020-04-10, 2004.05150; BigBird, 2020-07-28, 2007.14062
   - Memory-compressed attention (Liu et al.), 2018-01-30, 1801.10198
   - Memory-efficient Transformers via Top-k Attention (Gupta et al.), 2021-06-13, 2106.06899
   - Memorizing Transformers (kNN top-k retrieval), 2022-03-16, 2203.08913

   DeepSeek's actual contributions, with dates: NSA (arXiv 2025-02-16), natively trainable block-aligned sparsity; DSA (GitHub report 2025-09-29), a trainable ReLU "lightning indexer" distilled from the dense attention by a KL loss (DSA report eq. 1-4) and retrofitted on MLA; CSA/HCA (2026-04-24), compression combined with DSA. The lecture notes describe top-k attention without attributing its invention; the attribution appears only in the spoken lecture. A defensible wording is: DeepSeek made trainable, hardware-friendly top-k selection practical (NSA, DSA).

2. **Context reach of the LightningLM model through DroPE.** The lecture materials state that the model was trained at 8K and reaches 256K, a 32x extension through DroPE. The public report for that model (arXiv 2606.07404, "LightningLM 0.1V") says the DroPE long-context reach is "reported here as theoretical for this model rather than measured" and that "the production models here were trained and evaluated at 4K and 8K, the longer reaches were not tested" (PDF p. 17). The extracted text of that report does not contain "256K"; it extrapolates the original DroPE factors to roughly 64K (8x) and 640K (80x) from an 8K base. The 32x figure may come from a non-public source and is unverified.

3. **Naming hazard: "V4".** In the lecture, "V4" means the course's own ERA V4 / LightningLM model (DDDGDDDG schedule, Memory Stream, DroPE before annealing), not DeepSeek-V4. DeepSeek-V4 is a separate model (CSA/HCA, arXiv 2606.19348). The lecture's LightningLM sections and its DeepSeek-V4 section should not be conflated.

4. **Compression-rate ablation.** The lecture mentions ablation studies of the compression block size for DeepSeek's compressed attention (block sizes of about 32 and 100 tokens). No such ablation appears in the extracted text of the DeepSeek-V4 report (the word "ablation" does not occur there). The report states m = 4 (CSA) and m' = 128 (HCA) without a sweep. The lecture claim is unsupported by the public report.

5. **Layer schedule across scale.** The lecture notes say the DDDGDDDG schedule was kept from the 1.78B seed to the 120B run. This is partly supported: the report's Table 5 (p. 11) lists D:G as 6:2 for the 8-layer 2B and 5B models and 15:5 (20 layers) for the 9B and 120B models, so the 3:1 ratio is kept but the literal 8-layer motif is repeated 2.5 times at 20 layers (DDDG x 5). "The DDDG motif and 3:1 ratio" is accurate; "DDDGDDDG at 120B" is not.

## C. Date traps for the timeline (arXiv ID or arXiv date is not the launch date)

| Mechanism | Naive date (arXiv) | Actual earliest public primary source | Note |
|---|---|---|---|
| Titans | ID 2501.00663 suggests Jan 2025 | arXiv v1 2024-12-31 | ID prefix is the month after submission date; December 2024 |
| MiMo-V2-Flash | arXiv v1 2026-01-06 | 2025-12-16 (GitHub release commit adding paper.pdf; HF repo same day) | Three weeks earlier |
| DeepSeek-V2 / MLA | arXiv 2024-05-07 | 2024-05-06 (Wayback captures of the public GitHub repo and HF page, both listing the report) | One day; the commit that added the PDF is titled "rebase commits", so only the day is claimed |
| gpt-oss | arXiv v1 2025-08-08 | 2025-08-05 (OpenAI page) | Model card appeared on arXiv 3 days later |
| Gemma 3 | arXiv v1 2025-03-25 | 2025-03-12 (Google blog) | 13 days |
| DSA | arXiv 2512.02556 (2025-12-02) is V3.2, not V3.2-Exp | 2025-09-29 (GitHub PDF, API news) | Mechanism first public in Sept 2025 |
| Qwen3-Next | none | 2025-09-11 (Qwen blog) | HF repos created 2025-09-09 |
| DeepSeek-V4 | ID 2606.* suggests June 2026 | 2026-04-24 (API news, HF release commit); arXiv page says 2026-04-26 | See D1 |
| DroPE | PDF header 2025-12-16 | arXiv v1 2025-12-13 | |
| LightningLM | PDF header June 8, 2026 | arXiv v1 2026-06-05 | HF weights repos created 2026-05-25 |

## D. Other anomalies and inconsistencies

1. **DeepSeek-V4 arXiv ID versus date.** `arxiv.org/abs/2606.19348` shows "[v1] Sun, 26 Apr 2026 14:49:33 UTC", yet arXiv IDs encode the submission month (2606 = June 2026). Both the arXiv API and the HF model card agree on the ID, so the registry uses the primary-source date (2026-04-24) and records the ID as given. The mismatch is unexplained; cite by title and date.

2. **The Depth Delusion (2601.20994) internal inconsistencies** (relevant because the repo replicates it):
   - 7B parameter counts disagree. Abstract, Sec. 4.8 text and Table 6: 32L x 4096W = 6.86B (6,863.1M) vs 64L x 2816W = 6.38B (6,379.7M). Sec. 4.6 text and appendix Table 7: "64 layers with 7.08B parameters" vs "32 layers with 6.92B", the deep model widths given as 2896 in the appendix and 2816 in the main text, and "160 million more parameters". With the paper's own formula N ~ 12 D W^2 + 2 V W (V = 50,257), 64 x 2896 gives 6.73B, 64 x 2816 gives 6.37B and 32 x 4096 gives 6.85B, so Table 6 (6.38B, 6.86B) is the consistent set.
   - Two different critical-depth forms. `D_crit ∝ W^0.44` (power law, from a fit of the gradient persistence length tau = 2.06 W^0.44, R^2 0.982) versus `D_crit = 2.43 ln W` (used in all tables). They agree only near W = 512. Anchoring a power law at 15.2 (W = 512) gives about 24.6 at W = 1536 and 61.5 at W = 12,288; the log fit gives 17.8 and 22.9. The paper's own audit (GPT-3 22.9, PaLM 23.9, Llama-3 21.9 at W 12,288 / 18,432 / 8,192) uses the log form, which yields far lower D_crit than the power-law form would at those widths.
   - Sec. 4.8 says the 1B sweep's transition "matches our D_crit prediction (W = 2816, D_crit about 24.1)". The 1B sweep widths in Table 6 are 1024-2560, and 2.43 ln 2816 = 19.3, not 24.1.
   - Compute-optimal exponents: `D* ∝ C^0.12` and `W* ∝ C^0.34` imply `N ∝ D W^2 ∝ C^0.80`, versus the Chinchilla-style `C^0.5`; the paper does not discuss this.
   - Sec. 4.5 says GPT-3's D/W = 96/12288 = 0.0078 is "an even shallower ratio" than the best config (0.0104), which undercuts the claim that GPT-3 is too deep when judged by ratio; the argument relies on the log-law D_crit instead.
   - Parameter range: abstract "17M to 7B" and Sec. 5.3 "17M-355M initial sweep", versus Table 6 smallest 27.5M and baseline largest 609M.
   - Token budgets: Sec. 4.1 says baselines 6.4B tokens and large-scale "up to 140B"; appendix says "Chinchilla-optimal training tokens for each model size". Per-model token counts are not tabulated. From footnote 2 FLOPs (5.89e21 and 5.30e21) and C = 6NT, the 7B runs imply about 143B and 138B tokens, consistent with "up to 140B".
   - "Table 8" is cited in Sec. 4.1 for performance differences, but Table 8 in the appendix is the flagship-model audit; the loss results are in Tables 2, 3, 6.
   - All runs use one seed (42); no variance across seeds; standard errors in Table 3 are within-run (last 10% of tokens). Code "will be released upon acceptance".

3. **Venues.** No venue is recorded where the PDF and arXiv API do not state one (Titans, TTT, Griffin, FlashAttention-3, Gemma 3, MiniMax, MoBA, DroPE, MiMo, Kimi Linear, MLA, V4, LightningLM). Confirmed venues: DeltaNet NeurIPS 2024 (PDF header); Gated DeltaNet ICLR 2025 and Differential Transformer ICLR 2025 oral (arXiv comments); Mamba-2 ICML 2024 (arXiv comment); NSA ACL 2025 Best Paper (ACL Anthology 2025.acl-long.1126); Gated Attention NeurIPS 2025 oral, Best Paper Award (NeurIPS page; authors' repo).

4. **Text extraction.** Text used for these checks was extracted with PyMuPDF (`get_text`), not `pdftotext -layout`. Two-column and table-heavy pages can interleave; the Depth Delusion paper was re-extracted in reading order and its equations checked against the page text, and notes flag where table columns did not extract cleanly (Differential Transformer Table 1).
