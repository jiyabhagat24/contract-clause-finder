# Experiment log (train only)

Primary metric: `recall@5`. Guardrails: `precision@5` (drop_rel 0.15), `correct_abstention_rate` (drop_abs 0.05), `wrongful_abstention_rate` (rise_abs 0.03).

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
