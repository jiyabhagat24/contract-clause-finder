# Evaluation report: contract clause search

## 1. Summary

I built a clause-level search system over the CUAD contracts of LegalBench-RAG-mini that returns ranked passages with source contract and character offsets, or explicitly returns nothing. On the held-out **test** split (54 answerable and 9 unanswerable queries) the final configuration reaches character-level recall@5 of **0.386** (baseline 0.060) and precision@5 of 0.084 (baseline 0.015). It correctly refuses 1.00 of the unanswerable queries while wrongly refusing 0.09 of answerable ones (baseline: 1.00 / 0.09). The final configuration was chosen by a train-only improvement loop (12 proposals, 5 accepted). The test split was evaluated 2 time(s).

## 2. System design

**Pipeline:** contracts → chunking → index → (optional contract routing) → retrieval → post-processing → abstention decision. Every choice is a key in a YAML config (`configs/`); the loop changes configs, never code.

| decision | chosen | alternatives considered | why |
|---|---|---|---|
| Chunking | baseline: 500-char windows. Candidates: sentence-packed, **clause-aware** (splits at ARTICLE/Section/numbered/ALL-CAPS headings, falls back to sentences when a contract has too few headings) | fixed windows with overlap | answers are clauses; cutting a clause in half caps recall. Offsets stay exact (`chunk.text == doc[start:end]`) |
| Lexical retrieval | own BM25 on a sparse matrix | TF-IDF cosine | contract questions share rare, exact terms ("sublicense", "exclusivity") with their answers; BM25 is a strong, cheap, explainable baseline |
| Semantic retrieval | LSA (TF-IDF → SVD), fused with BM25 by reciprocal-rank fusion | dense sentence embeddings (optional, `sentence-transformers`) | runs offline with no model download; RRF needs no score calibration |
| Query handling | split `"Consider the <contract>; <question>"` into scope + question; contract-domain synonym lexicon | none | the scope names the contract, the question names the clause type. They need different treatment |
| Contract routing | BM25 over each contract's first 2,500 chars (title, parties, date) boosts passages from the named contract | none | most failures on multi-contract corpora are "right clause type, wrong contract" |
| Abstention | threshold on top-1 confidence, fitted on **train** so that ≤10% of answerable queries are refused, maximising correctly refused unanswerable queries. Three confidence features: raw score, score normalised by the best attainable score for that query, z-score against all passages | LLM judge of relevance | a threshold is cheap, auditable and measurable; it is tuned on train only |
| Post-processing | de-duplicate heavily overlapping hits | none | char-level precision counts every retrieved character once, so duplicates waste top-k slots |

Not implemented (listed in Limitations): cross-reference/definition resolution at indexing time, trained rerankers.

## 3. LLM use

**No LLM is used in the retrieval pipeline or in the improvement loop.** The task is a retrieval problem, and lexical + latent-semantic retrieval with a fitted abstention threshold can be measured and iterated on in seconds, offline. Privacy was a deciding factor: real agreements are confidential, so a hosted model would send contract text to a third party. If a model were added (query rewriting, reranking), the options are a local model (e.g. Ollama) so text never leaves the machine, or a hosted model under a data-processing agreement with zero retention. `clausefinder/llm.py` implements the optional hooks with a disk cache for reproducibility, but they were not enabled for the reported results. I did not run an LLM variant, so there are no LLM results to report. I preferred to spend the available time measuring and improving the non-LLM pipeline rather than add an untested model call. The brief lists LLM use as optional.

## 4. Evaluation setup

- **Data:** LegalBench-RAG-mini, CUAD only: the 194 queries chosen by the authors' `mini()` function; only the contracts they reference are indexed. Offsets were verified (`scripts/check_data.py`: `document[start:end]` equals the answer text for every span).
- **Split:** `assign_split` (SHA-256 of the query) → train 140 / test 54 answerable queries. All tuning used train only.
- **Unanswerable set:** 36 hand-written queries in `eval_sets/unanswerable.json`, committed before any pipeline work or iteration, split with the same function → train 27 / test 9. Four groups: out-of-domain, absent clause type, a contract that is not in the corpus, and a real contract's name combined with an absent clause. `scripts/check_unanswerable.py` greps the indexed corpus for terms that would make a query answerable.
- **Retrieval metrics** (answerable queries, raw ranked list): character-level precision and recall at k ∈ [1, 2, 3, 5, 10], as in the LegalBench-RAG paper: characters of the union of the top-k passages that fall inside the ground-truth spans, divided by retrieved characters (precision) or ground-truth characters (recall), averaged over queries. Also: right-contract rate, any-overlap rate, MRR.
- **Abstention metrics:** *correct abstention* = share of unanswerable queries for which nothing is returned; *wrongful abstention* = share of answerable queries for which nothing is returned. The threshold is fitted on train and merely loaded for test.
- **Test usage:** the test split was run **2** time(s): baseline (2026-11-02T07:02:49), final (2026-11-02T07:02:51).

## 5. Results

Primary metric: **recall@5**. n = answerable + unanswerable queries behind each column.

| metric | baseline / train<br>(n=140+27) | final / train<br>(n=140+27) | baseline / test<br>(n=54+9) | final / test<br>(n=54+9) |
|---|---|---|---|---|
| precision@1 | 0.000 | 0.090 | 0.000 | 0.099 |
| recall@1 | 0.000 | 0.086 | 0.000 | 0.079 |
| precision@2 | 0.005 | 0.081 | 0.000 | 0.114 |
| recall@2 | 0.007 | 0.161 | 0.000 | 0.215 |
| precision@3 | 0.007 | 0.074 | 0.000 | 0.098 |
| recall@3 | 0.022 | 0.224 | 0.000 | 0.287 |
| precision@5 | 0.011 | 0.067 | 0.015 | 0.084 |
| recall@5 | 0.051 | 0.316 | 0.060 | 0.386 |
| precision@10 | 0.015 | 0.052 | 0.015 | 0.056 |
| recall@10 | 0.137 | 0.448 | 0.146 | 0.477 |
| doc_hit@5 (right contract in top 5) | 1.000 | 0.950 | 1.000 | 0.944 |
| span_hit@5 (any overlap with answer) | 0.129 | 0.386 | 0.130 | 0.481 |
| MRR | 0.056 | 0.240 | 0.050 | 0.276 |
| wrongful abstention rate (answerable refused) ↓ | 0.079 | 0.100 | 0.093 | 0.093 |
| correct abstention rate (unanswerable refused) ↑ | 0.815 | 0.889 | 1.000 | 1.000 |
| end-to-end recall@5 (refused = 0) | 0.044 | 0.274 | 0.053 | 0.356 |


Correct abstention by unanswerable group:

| unanswerable group (n) | baseline / train | final / train | baseline / test | final / test |
|---|---|---|---|---|
| absent_clause | 1.00 (n=9) | 1.00 (n=9) | 1.00 (n=5) | 1.00 (n=5) |
| missing_contract | 1.00 (n=5) | 1.00 (n=5) | 1.00 (n=3) | 1.00 (n=3) |
| out_of_domain | 1.00 (n=7) | 1.00 (n=7) | 1.00 (n=1) | 1.00 (n=1) |
| scoped_absent | 0.17 (n=6) | 0.50 (n=6) | – | – |


**Train vs test gap (recall@5):** final 0.316 → 0.386 (gap -0.070); baseline 0.051 → 0.060 (gap -0.008). Test is higher than train for both configurations, which is the opposite of what overfitting looks like. The loop only ever saw train, and the baseline moved by less than 0.01 between splits, so the 0.07 difference for the final configuration is not a sign that tuning on train hurt. I do not read it as the system being better on test either. The test split has only 54 answerable queries, and queries about the same contract are correlated (several test queries come from the same agreements), so a different split could easily move recall@5 by several points. Test may also happen to contain more of the question types the system handles well. What I do conclude is that the improvement is real: recall@5 goes from about 0.05 to above 0.3 on both splits. I would not quote 0.386 as more precise than 0.316. For abstention the test evidence is weak. There are only 9 unanswerable test queries, and none are of the `scoped_absent` type, the only realistic group, where the final configuration refused just 3 of 6 on train. The test figure of 1.00 correct abstention should be read with that in mind.

## 6. Iteration history

**Objective:** maximise `recall@5` (char-level recall of the answer within the top 5) on train.
**Guardrails** (must not get meaningfully worse): `precision@5` (drop rel ≤ 0.15), `correct_abstention_rate` (drop abs ≤ 0.05), `wrongful_abstention_rate` (rise abs ≤ 0.03).
Recall alone is gameable with huge chunks, so precision is guarded; refusing unanswerable questions is a requirement; wrongful refusals are the mirror-image failure.

**Loop** (`python -m clausefinder.improve`, one command): evaluate the current best configuration on train → diagnose failures (wrong contract / right contract wrong section / partial span / over-retrieval / wrongful abstention) → a proposer suggests one change (*rule*: failure category → targeted change; *coordinate*: untried single-parameter change from `configs/search_space.yaml`; proposers alternate) → evaluate the candidate on train → **accept only if** mean per-query gain ≥ 0.005, paired bootstrap P(gain>0) ≥ 0.8, and all guardrails hold (or, for abstention settings that cannot move retrieval recall, the secondary rule in `configs/loop.yaml`) → log. The loop reads train queries only; ground truth is used for scoring, never at inference time.



| # | proposer | change | why tried | recall@5 | prec@5 | correct abst. | wrongful abst. | Δ | P(Δ>0) | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | - | `baseline` | baseline | 0.051 | 0.011 | 0.815 | 0.079 | +0.0000 | - | **baseline**:  |
| 1 | rule | `{"query.expand": true}` | 87% of queries miss the answer section: add contract-domain synonyms to the question | 0.141 | 0.028 | 0.815 | 0.050 | +0.0899 | 1.000 | **accepted**: gain +0.0899, P(gain>0)=1.00, guardrails ok |
| 2 | coordinate | `{"chunk.strategy": "sentences"}` | explore chunk.strategy=sentences | 0.205 | 0.038 | 0.815 | 0.079 | +0.0639 | 0.997 | **accepted**: gain +0.0639, P(gain>0)=1.00, guardrails ok |
| 3 | rule | `{"text.stem": true}` | lexical mismatch (license/licensed/licensing): enable light stemming | 0.209 | 0.043 | 0.852 | 0.086 | +0.0037 | 0.559 | **rejected**: gain +0.0037 < min_delta 0.005 |
| 4 | coordinate | `{"abstain.feature": "norm_top"}` | explore abstain.feature=norm_top | 0.205 | 0.038 | 0.593 | 0.079 | +0.0000 | 0.000 | **rejected**: gain +0.0000 < min_delta 0.005 |
| 5 | rule | `{"retriever.type": "hybrid"}` | add a latent-semantic retriever fused with BM25 to bridge vocabulary gaps | 0.227 | 0.044 | 0.815 | 0.079 | +0.0219 | 0.846 | **accepted**: gain +0.0219, P(gain>0)=0.85, guardrails ok |
| 6 | coordinate | `{"chunk.strategy": "fixed"}` | explore chunk.strategy=fixed | 0.221 | 0.040 | 0.815 | 0.050 | -0.0061 | 0.419 | **rejected**: gain -0.0061 < min_delta 0.005 |
| 7 | rule | `{"text.stem": true}` | lexical mismatch (license/licensed/licensing): enable light stemming | 0.277 | 0.059 | 0.852 | 0.086 | +0.0497 | 0.971 | **accepted**: gain +0.0497, P(gain>0)=0.97, guardrails ok |
| 8 | coordinate | `{"abstain.feature": "norm_top"}` | explore abstain.feature=norm_top | 0.277 | 0.059 | 0.630 | 0.057 | +0.0000 | 0.000 | **rejected**: gain +0.0000 < min_delta 0.005 |
| 9 | rule | `{"text.ngram": 2}` | legal phrases carry meaning ('governing law', 'terminate for convenience'): add bigrams | 0.219 | 0.043 | 0.778 | 0.000 | -0.0577 | 0.001 | **rejected**: gain -0.0577 < min_delta 0.005 |
| 10 | coordinate | `{"retriever.b": 0.6}` | explore retriever.b=0.6 | 0.281 | 0.059 | 0.852 | 0.086 | +0.0040 | 0.578 | **rejected**: gain +0.0040 < min_delta 0.005 |
| 11 | rule | `{"chunk.contextualize": true}` | give chunks their contract title and clause heading as extra index context | 0.316 | 0.067 | 0.889 | 0.100 | +0.0390 | 0.972 | **accepted**: gain +0.0390, P(gain>0)=0.97, guardrails ok |
| 12 | coordinate | `{"retriever.lsa_dim": 300}` | explore retriever.lsa_dim=300 | 0.305 | 0.062 | 0.889 | 0.100 | -0.0110 | 0.237 | **rejected**: gain -0.0110 < min_delta 0.005 |


## 7. Error analysis


## covered low precision  (4 shown)

_the answer is covered but most retrieved characters are other text: chunks are much longer than the answer_
- **b0116** `Consider the Endorsement Agreement between ABG-Shaq, LLC and Papa John's International, Inc.; Are any of the licenses granted under this contract irrevocable or`
  - gold (787 chars, cuad/PapaJohnsInternationalInc_20190617_8-K_EX-10.1_11707365_EX-10.1_Endorsement Agreement.txt @28102): PAPA JOHN'S hereby grants to ABG and CELEBRITY, a royalty-free, perpetual, irrevocable, fully- paid, assignable, transferable, sublicensable right and license to utilize the Materials, in their entirety or any portions t…
  - top hit: PAPA JOHN'S hereby grants to ABG and CELEBRITY, a royalty-free, perpetual, irrevocable, fully- paid, assignable, transferable, sublicensable right and license to utilize the Materials, in their entirety or any portions t…  (doc matches)
  - recall@10=0.54 precision@10=0.088, confidence=32.983, median chunk ≈ 503 chars
- **b0118** `Consider the Endorsement Agreement between ABG-Shaq, LLC and Papa John's International, Inc.; Is there a cap on liability under this contract?`
  - gold (638 chars, cuad/PapaJohnsInternationalInc_20190617_8-K_EX-10.1_11707365_EX-10.1_Endorsement Agreement.txt @58826): TO THE MAXIMUM EXTENT PERMISSIBLE UNDER APPLICABLE LAW, NEITHER ABG NOR AUTHENTIC BRANDS GROUP LLC NOR CELEBRITY SHALL BE LIABLE TO PAPA JOHN'S FOR ANY CONSEQUENTIAL, INCIDENTAL, PUNITIVE, EXEMPLARY, OR SPECIAL DAMAGES, …
  - top hit: Exhibit 10.1  ENDORSEMENT AGREEMENT  THIS ENDORSEMENT AGREEMENT ("Agreement") is made and entered into effective March 15, 2019 (the "Effective Date") by and among, on the one hand, ABG-Shaq, LLC, a Delaware limited liab…  (doc matches)
  - recall@10=0.61 precision@10=0.079, confidence=37.550, median chunk ≈ 503 chars
- **b0084** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Is there an anti-assignment clause in this contract?`
  - gold (335 chars, cuad/KINGPHARMACEUTICALSINC_08_09_2006-EX-10.1-PROMOTION AGREEMENT.txt @28504): Except pursuant to Section 16.9 or in connection with the use of Third Party Sales Representatives, King shall not assign, subcontract or otherwise transfer or delegate any of its rights or obligations under this Agreeme…
  - top hit: In consideration of the mutual covenants in this Assignment, and other good and valuable consideration, the Parties agree as follows: AGREEMENT 1. Assignment and Assumption. a. The Assignor hereby assigns, transfers, and…  (doc differs)
  - recall@10=0.62 precision@10=0.063, confidence=22.054, median chunk ≈ 503 chars
- **b0122** `Consider the Agency Agreement between General Electric Capital Corporation and Duckwall-Alco Stores, Inc. for Equipment Leasing; What licenses are granted under`
  - gold (542 chars, cuad/ALCOSTORESINC_12_14_2005-EX-10.26-AGENCY AGREEMENT.txt @5588): with respect to any documentation, technical or confidential business information and/or software relating to the Equipment (collectively, "Software"), the Purchase Order will grant Lessor a license to use the Software a…
  - top hit: Exhibit 10.26  AGENCY AGREEMENT  THIS AGENCY AGREEMENT, dated November 9, 2005 ("Agreement"), between General Electric Capital Corporation, a Delaware corporation (together with its successors and assigns, if any, "Lesso…  (doc matches)
  - recall@10=0.75 precision@10=0.094, confidence=48.801, median chunk ≈ 503 chars

## partial span  (4 shown)

_the answer is only partly covered: chunk boundaries cut through the clause, or the answer is long compared with the chunk size_
- **b0055** `Consider the Intellectual Property Agreement for COVID-19 Treatment Development between Marv Enterprises, LLC, Premier Biomedical, Inc., and Technology Health, `
  - gold (1348 chars, cuad/PREMIERBIOMEDICALINC_05_14_2020-EX-10.2-INTELLECTUAL PROPERTY AGREEMENT.txt @3388): The licenses granted herein are exclusive worldwide licenses to:   1.         make, have made, use, lease, sell and import Licensed Products for the legal purposes of researching, developing, manufacturing, assembling, d…
  - top hit: Premier may partner with other organizations as needed to effectuate the development of technology in the Field of Covid-19 Treatments.   (c) Marv will have no direct role in the development of technology in the Field of…  (doc matches)
  - recall@10=0.07 precision@10=0.028, confidence=52.832, median chunk ≈ 503 chars
- **b0151** `Consider the Walabot HOME Reseller Agreement between Vayyar Imaging Ltd. and Inde Living Holdings, Inc.; Is there an anti-assignment clause in this contract?`
  - gold (316 chars, cuad/HealthcareIntegratedTechnologiesInc_20190812_8-K_EX-10.1_11776966_EX-10.1_Reseller Agreement.txt @15974): Supplier and/or Reseller may assign or novate this Agreement and the rights and obligations under it to any of its affiliates or upon any merger or acquisition or the sale of all or substantially all of its assets relati…
  - top hit: In consideration of the mutual covenants in this Assignment, and other good and valuable consideration, the Parties agree as follows: AGREEMENT 1. Assignment and Assumption. a. The Assignor hereby assigns, transfers, and…  (doc differs)
  - recall@10=0.24 precision@10=0.015, confidence=37.183, median chunk ≈ 503 chars
- **b0092** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Is there a cap on liability under this contract?`
  - gold (248 chars, cuad/KINGPHARMACEUTICALSINC_08_09_2006-EX-10.1-PROMOTION AGREEMENT.txt @85867): Except as set forth above, Depomed shall be under no liability whatsoever to compensate King or make any other payment to King for any decision to recall, initiate a market withdrawal or take any other corrective action …
  - top hit: Such liability shall not exceed the        other Party's contractual liability to its customers. The Parties        acknowledge that their contract of carriage with their customers provides        that liability for loss…  (doc differs)
  - recall@10=0.27 precision@10=0.089, confidence=22.054, median chunk ≈ 503 chars
- **b0085** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Does this contract include any revenue or profit-sharing arr`
  - gold (284 chars, cuad/KINGPHARMACEUTICALSINC_08_09_2006-EX-10.1-PROMOTION AGREEMENT.txt @98802): In consideration for King's performance of its obligations under this Agreement, Depomed shall pay promotion fees (the "Promotion Fees") to King as follows: following each Agreement Quarter during the Term, Depomed shall…
  - top hit:  purchase the 1000mg Formulation in commercial quantities under the BLS Supply Agreements, or (c) King's economic benefits hereunder.  ARTICLE VII  COMPENSATION  Section 7.1 Promotion Fees.  (a) In consideration for King…  (doc matches)
  - recall@10=0.39 precision@10=0.059, confidence=22.054, median chunk ≈ 503 chars

## right doc wrong section  (4 shown)

_right contract, wrong passage: vocabulary mismatch between the question and the clause, or a competing clause that mentions the same terms_
- **b0158** `Consider the Joint Venture Agreement between MJ Syndicated, Inc. and Simply Herbals for Manufacturing and Selling Health-Related Products; Can this contract be `
  - gold (94 chars, cuad/MJBIOTECH,INC_12_06_2018-EX-99.01-JOINT VENTURE AGREEMENT.txt @9312): Any Participant will have the right to voluntarily withdraw from the Joint Venture at any time…
  - top hit: All Eligible Contracts shall be deemed accepted by the Joint Venture Company and become a Transferred Contract on the date Loop delivers the Proposed Contract Notice for such Eligible Contract to the Joint Venture Compan…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=53.924, median chunk ≈ 503 chars
- **b0160** `Consider the Joint Venture Agreement between MJ Syndicated, Inc. and Simply Herbals for Manufacturing and Selling Health-Related Products; Are there any service`
  - gold (281 chars, cuad/MJBIOTECH,INC_12_06_2018-EX-99.01-JOINT VENTURE AGREEMENT.txt @16180): Each Participant must account to the Joint Venture for any benefit derived by that Participant without the consent of the other Participants from any transaction concerning the Joint Venture or any use by that Participan…
  - top hit: The rights and obligations of the JVP will be as stated in the applicable legislation of The State of Florida except as otherwise provided in this Agreement.  Name  A.  B.  1.      The firm name of the Joint Venture will…  (doc matches)
  - recall@10=0.00 precision@10=0.000, confidence=53.924, median chunk ≈ 503 chars
- **b0163** `Consider the Joint Venture Agreement between MJ Syndicated, Inc. and Simply Herbals for Manufacturing and Selling Health-Related Products; What are the insuranc`
  - gold (278 chars, cuad/MJBIOTECH,INC_12_06_2018-EX-99.01-JOINT VENTURE AGREEMENT.txt @19086): The Joint Venture may acquire insurance on behalf of any Participant, employee, agent or other person engaged in the business interest of the Joint Venture against any liability asserted against them or incurred by them …
  - top hit: 9.4    Each Party shall maintain the insurance coverages provided for in        paragraph 9.1 hereof, in full force and effect during the term of        this Agreement and covenants that nothing shall be done whereby any…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=53.924, median chunk ≈ 503 chars
- **b0166** `Consider the Agency Agreement for Asset Sale between The Bon-Ton Stores, Inc., GA Retail, Inc., Tiger Capital Group, LLC, and Wilmington Savings Fund Society, F`
  - gold (212 chars, cuad/BONTONSTORESINC_04_20_2018-EX-99.3-AGENCY AGREEMENT.txt @104235): This Agreement shall be governed by and interpreted in accordance with the laws of the State of Delaware without reference to any conflict of laws provisions thereof, except where governed by the Bankruptcy Code.…
  - top hit: This Agreement shall be governed by, and construed in accordance with, the laws of the State of New York, without giving effect to the conflict of laws principles thereof. For purposes of this  Source: DELTATHREE INC, S-…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=52.943, median chunk ≈ 503 chars

## wrong document  (4 shown)

_all top-k passages come from another contract: the query does not identify the contract strongly enough, or a similar clause in another contract outscored it_
- **b0013** `Consider the Service Agreement between Theravance Biopharma UK Limited and Brett Haumann; What is the expiration date of this contract?`
  - gold (323 chars, cuad/THERAVANCEBIOPHARMA,INC_05_08_2020-EX-10.2-SERVICE AGREEMENT.txt @4382): The Executive's employment with the Company will commence on the Commencement Date and shall continue, subject to the remaining terms of this Agreement, until terminated by either party giving the other the following min…
  - top hit: This Agreement shall commence on the Effective Date and continue in full force and effect until the end of the fifteenth (15th) Contract Year, and shall continue in full force and effect thereafter until terminated by ei…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=53.815, median chunk ≈ 503 chars
- **b0016** `Consider the Service Agreement between Theravance Biopharma UK Limited and Brett Haumann; Can this contract be terminated for convenience, and under what condit`
  - gold (319 chars, cuad/THERAVANCEBIOPHARMA,INC_05_08_2020-EX-10.2-SERVICE AGREEMENT.txt @18678): The Company may, in its sole and absolute discretion, terminate the Executive's employment under this Agreement at any time and with immediate effect by notifying the Executive that the Company is exercising its right un…
  - top hit: This Agreement begins on the Effective Date and shall continue indefinitely unless sooner terminated as provided in this Article 5. 5.2 Termination for Breach. If a Party commits a material breach of this Agreement, the …  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=52.226, median chunk ≈ 503 chars
- **b0017** `Consider the Service Agreement between Theravance Biopharma UK Limited and Brett Haumann; How is intellectual property ownership assigned in this contract?`
  - gold (302 chars, cuad/THERAVANCEBIOPHARMA,INC_05_08_2020-EX-10.2-SERVICE AGREEMENT.txt @16945): To the extent that the Company IP does not vest automatically in the Company the Executive hereby assigns all right, title and interest in the Company IP to the Company with full title guarantee by way of a present assig…
  - top hit: INTELLECTUAL PROPERTY RIGHTS        7.1 The Incorporated Technology Works shall be the sole property of On2, and all right, title and interest therein shall vest solely in On2 and shall be deemed to be a work made for hi…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=52.226, median chunk ≈ 503 chars
- **b0004** `Consider the Service Agreement between BicycleTX Ltd and Nigel Crockett for Chief Business Officer Position; Does this contract include any right of first refus`
  - gold (296 chars, cuad/BICYCLETHERAPEUTICSPLC_03_10_2020-EX-10.11-SERVICE AGREEMENT.txt @6235): On or as soon as practicable following the Effective Date, it is intended that you will be granted an option under the Option Plan to acquire 107,417 ordinary shares in the capital of BTL ("Shares") (representing approxi…
  - top hit: In the event of a contradiction between the terms of this Article 11 and any Support Services Agreement, the terms of the Support Services Agreement shall govern.  12. RIGHT OF FIRST REFUSAL; TERMINATION OF THE JOINT VEN…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=32.677, median chunk ≈ 503 chars

## wrongful abstentions (14 in total, up to 4 shown)

_a relevant passage exists but the top confidence fell below the threshold_
- **b0078** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; What is the expiration date of this contract?` confidence=22.054
- **b0082** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Does this contract include an exclusivity agreement?` confidence=22.054
- **b0084** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Is there an anti-assignment clause in this contract?` confidence=22.054
- **b0085** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Does this contract include any revenue or profit-sharing arr` confidence=22.054


### Diagnosis by cause

Sixteen of the failures above are discussed here. Across the 140 train queries at k=5 the final configuration breaks down as: 14 success, 79 right contract but wrong section, 32 covered but low precision, 8 partial span, 7 wrong contract. The same counts on test are 3, 25, 16, 7 and 3 out of 54. Most failures are therefore about ranking the right clause inside the right contract, not about finding the contract.

**Wrong document (b0013, b0016, b0017, b0004).**
- b0013 asks for the expiration date of the Theravance service agreement. The top hits come from a different contract whose term clause ("until the end of the fifteenth Contract Year") matches the word *term* better. The gold clause in the right contract expresses the term as a notice period for an employment agreement and never says *expiration*.
- b0016 (termination for convenience) and b0017 (IP ownership) fail the same way for the same agreement. A termination article and an IP article from other contracts outscore the right ones, because the query's contract name is not used strongly enough. In b0017 the top hit is an IP clause from an unrelated On2 contract.
- b0004 asks about a right of first refusal in the BicycleTX service agreement. The top hit is an Article 12 "RIGHT OF FIRST REFUSAL; TERMINATION OF THE JOINT VENTURE" from a different contract, while the gold clause is a share-option grant that only loosely answers the question.
- Cause: the final configuration does not use contract routing (the loop never proposed it, because doc_hit@5 is already about 0.95). A similar clause in another contract wins. Fix: query/contract handling, such as boosting passages from the contract named in the query. A reranker would not help, since the right contract is not in the candidates.

**Right contract, wrong section (b0158, b0160, b0163, b0166).**
- b0158 is a termination question on the MJ Syndicated joint venture. The gold passage is a 94-character sentence saying a participant may "voluntarily withdraw". It shares no keywords with the question, so BM25 cannot find it.
- b0160 asks about services after termination. The gold passage is about a participant accounting for benefits and shares no vocabulary with the question.
- b0163 asks about insurance. The gold sentence says the joint venture "may acquire insurance", but the top hit is an insurance-requirements clause from a different contract. The lexical match is good, but the passage is the wrong one.
- b0166 asks about governing law in the Bon-Ton agency agreement. The top hit is a governing-law clause from a different contract (New York law, DELTATHREE) and the gold clause (Delaware law) is not ranked. Governing-law wording is nearly identical across contracts, so only the contract name can separate them.
- Cause: vocabulary mismatch (b0158, b0160) and near-identical boilerplate across contracts (b0163, b0166). Fix: a richer lexicon and a cross-encoder reranker for the first two, contract handling for the last two. Better chunking would not change any of them.

**Partial span (b0055, b0151, b0092, b0085).**
- b0055 has a 1,348-character gold span (a numbered list of licences) but chunks are about 500 characters, so at most a third can be recovered per chunk. Recall@10 is 0.07 because the top chunks come from neighbouring text about partnering. Larger or clause-aware chunks would help.
- b0151 asks about anti-assignment in the Walabot reseller agreement. The top hit is a stand-alone assignment-and-assumption form from another contract, and the gold clause (assignment allowed on merger) is a permission, not a prohibition, so it does not match the question's wording.
- b0092 and b0085 are Promotion Agreement queries. b0092 gets a liability clause from another contract, and b0085 gets the heading of the compensation article, next to but not covering the fee clause. Both need better ranking inside the right contract (a reranker).

**Covered but low precision (b0116, b0118, b0084, b0122).**
- b0116 is a good retrieval: the top hit is the gold licence clause. Recall@10 is only 0.54 because the 787-character gold span is longer than a chunk, so precision stays low even when ranking is right.
- b0118 (cap on liability) and b0122 (licences granted) put the cover and opening paragraph of the right contract first. These pages repeat the scope words in the query (the agreement title and party names). The gold clause appears lower, so recall@10 is 0.61 and 0.75. This suggests the scope text in the query is pulling the title page to the top, and removing or down-weighting the scope words in the retrieval text is a fix worth testing.
- b0084 puts a stand-alone assignment form from another contract first, while the gold King anti-assignment clause is reached by rank 10 (recall@10 0.62).

**Wrongful abstentions (14 on train, the maximum the 10% cap allows).** At least 10 of the 14 are queries on the Depomed/King Promotion Agreement for Glumetza, and 3 are on the Wildform contract. Five of the Promotion Agreement queries have exactly the same confidence (22.054) whatever the question. This indicates the confidence score is dominated by something the queries share, probably the scope words, and not by the clause being asked about. One global threshold then refuses these queries as a block. It is an abstention-rule weakness, not a retrieval one. I did not try per-contract thresholds or a margin between the top two hits. On test, 3 of the 5 wrongful abstentions are again Glumetza queries, with confidence between 22 and 25.

**What retrieval cannot fix.** Even a perfect ranker would need legal reasoning for b0158: a right to withdraw answers a termination question only by inference. Cross-references and defined terms are also out of reach, because each passage is scored on its own.


## 8. Limitations and next steps

- **Cross-references and definitions are not resolved.** "As defined in Section 4.2" and defined terms ("Territory", "Licensed Content") are indexed as plain text, so a clause whose meaning depends on a definition elsewhere is retrieved on surface wording only. Next: resolve references at indexing time and attach definitions to the chunks that use them.
- **Abstention is a score threshold.** It separates "nothing similar" from "something similar" but cannot tell that a clause is about the right topic yet answers a different question (e.g. exclusivity *for a territory* vs. exclusivity *in general*). The unanswerable set is small (36); the train/test abstention numbers are noisy and the threshold was fitted on 27 train unanswerable queries.
- **Style confound and the scoped group.** Only the `scoped_absent` queries have the same shape as benchmark queries ("Consider the X; question"). That is where abstention is weakest (0.50 on train after tuning) and it has no test queries, because the hash split put none there. The other groups are easy to refuse because they look nothing like a contract question, so the overall abstention figure is optimistic.
- **Short questions without a contract name are mostly refused.** The abstention score is a raw BM25 score, which grows with the number of matching query words. Benchmark queries carry a long contract description, so their scores are higher. In the demo, questions such as "What is the governing law for this contract?" typed with no contract named were all refused (7 of 7 tried, confidence 19–25 against a threshold of 31), while the same question with a real contract named was answered. The web app therefore has a Contract menu that adds the "Consider the …;" prefix. A normalised confidence feature (`norm_top`) was tried by the loop and rejected on train; a length-independent score is the first thing to fix.
- **Evaluation scope.** One corpus (CUAD), 140 train / 54 test queries; confidence intervals are wide. Contracts are cleaned text; scanned/OCR'd or table-heavy contracts are untested.
- **No cross-document or multi-clause answers.** "Does the agreement allow X?" sometimes needs a grant plus an exception; the system returns passages, not a reconciled answer.
- **Before legal users rely on it:** a recall target set with the legal team (missing a clause is worse than showing an extra one), a larger and independently written evaluation set, reranking, citation of defined terms, an audit trail for every refusal, and a review of privacy and access control for confidential agreements.
