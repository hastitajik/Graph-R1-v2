# Evidence-Certificate GraphRAG on top of Graph-R1

A training-free layer on top of the Graph-R1 knowledge hypergraph. No RL policy is trained: a frozen LLM plus a
decision-time controller. The answer comes with an Evidence Certificate that says what supports it.

## Architecture

```
question
  -> obligations      evidence/obligations.py   Evidence Obligations O(q): retrieve / derive steps with ?variables
  -> state            evidence/state.py         evidence items, bindings, support per obligation, guards
  -> audit            evidence/audit.py         coverage C, robustness R, conflicts X, provenance independence D,
                                                critical cuts, counterfactual fragility, Pareto vector, scalar Risk
  -> controller       evidence/controller.py    actions FillGap, Bridge, Diversify, Challenge, Verify, Answer
                                                chosen by VNE = p * gain - cost
  -> answer + certificate (evidence/derive.py computes date comparisons from the certified dates)
```

- Provenance unit = Wikipedia article title (`evidence/provenance.py`); an unknown source counts once, never as independent.
- Guards against wrong evidence (all in `evidence/state.py`): quote must occur in the passage, binding must occur in the
  passage, type check (date vs place), subject check, self-reference check, alias-aware conflicts.
- A certificate is issued only if the audit passes AND the final answer is grounded: a retrieve answer must be the value of the answer obligation itself (a bridge value does not count), a derive answer must be computed, or name an option of the question, or be yes/no (`answer_basis` in the trace says which; only `retrieved` and `computed` check the last step against the evidence).
- Independence: passages that share an article title are one source (union-find); an UNKNOWN passage is independent of nothing; an answer that depends on no retrieve obligation can never be certified.
- Model confidence is not used in the stop rule.
- Risk(s) = (1 - C) + lam_x * X + lam_r * (1 - R), hand-set weights (`--risk-mode scalar --lam-x --lam-r`).
  The default judges a step by the Pareto vector (C, R, D, -X). A search that discovers a conflicting value counts
  as a successful step.

## Full rerun from scratch

1. Build the hypergraph and start the retrieval API exactly as in `README_GRAPH_R1.md` (`script_process.py`, `script_build.py`,
   `script_api.py`). The LLM used for graph construction is read from `GRAPHR1_LLM_BASE_URL`
   (default `http://localhost:8000/v1`).
2. Evidence image (adds `openai<3`, `networkx`, `matplotlib` to the Graph-R1 image):
   `docker build -f Dockerfile.evidence -t graphr1:evidence-v1 .`
3. Endpoints (flags win over variables):
   ```
   EVIDENCE_LLM_BASE_URL   OpenAI-compatible server of the frozen LLM
   EVIDENCE_LLM_MODEL      model name served there
   EVIDENCE_SEARCH_URL     http://<api-host>:8001/search
   EVIDENCE_DATA_DIR       folder of the corpus (graphml, chunk store, provenance index); no default
   ```
3b. After a graph rebuild delete `$EVIDENCE_DATA_DIR/provenance_index.json` (the pipeline reuses an existing one) or pass `--force`.
4. Everything in one command (provenance index, obligations, controller, baseline, report, graphs):
   ```
   python3 -m evidence.pipeline --dataset datasets/2WikiMultiHopQA/raw/qa_test.json --n 100 \
       --search-url http://<api-host>:8001/search --api-base http://<llm-host>/v1 --model <name> \
       --out-dir runs/main
   ```
   Add `--exclude obligations_dev30.jsonl obligations_bonsai30.jsonl` to sample a held-out set that does not
   overlap the questions the guards were tuned on.

Outputs in `--out-dir`: `obligations.jsonl`, `trace_<system>.jsonl`, `graphs/` (graphml, dot, png of the
evidence support graph of each question), one `log_<step>.txt` per step.

## Single steps

```
python3 -m evidence.provenance build
python3 -m evidence.obligations --input <qa.json> --n 100 --out obligations.jsonl
python3 -m evidence.controller --obligations obligations.jsonl --n 100 --search-url ... --api-base ... --model ...
python3 -m evidence.baseline   --obligations obligations.jsonl --n 100 --short --search-url ... --api-base ... --model ...
python3 -m evidence.compare --run controller=trace_ctrl.jsonl --run baseline=trace_base.jsonl      # printed to the terminal, no file
python3 -m evidence.export_graph --trace trace_ctrl.jsonl --obligations obligations.jsonl --out graphs/
python3 -m evidence.diag --trace trace_ctrl.jsonl      # why did a failed question fail: retrieval or mapping
python3 -m unittest discover -s tests -t .
```

Controller switches: `--disable Diversify,Verify`, `--learn-p` (carry p over the questions of the run; off by default because with `--concurrency > 1` it makes a run not bit-reproducible), `--risk-mode scalar`,
`--no-det-compare`, `--answer-uncertified` (answer even without a certificate; the answer may come from the model memory), costs and prior `--w-c-search --w-c-llm --w-prior-succ --w-prior-att` (the value of an action is derived from the expected risk reduction, there are no per-action weights).

## Policy: the Navigator

`--policy navigator` replaces the VNE choice of the next action by a frozen-LLM Navigator (`evidence/navigator.py`),
similar to the Navigator of Argus but without training. The model sees the evidence state (obligations, sources,
conflicts, certificate status) and the legal candidate actions, names the weakness to fix (uncovered, corroborate,
resolve), may write the search queries, and may say the evidence is sufficient. It only proposes: guards, audit and
certificate are unchanged, `end` is honoured only when the certificate is complete, and an unusable reply or a failed
call falls back to the VNE choice (counted as `fallback` in the trace). The default policy stays `vne`.
`evidence.pipeline --navigator` runs it as an extra system next to the controller (`trace_navigator.jsonl`).

## Closed-book reference

`evidence.baseline --no-search` answers the same questions from the model's own knowledge, with no retrieval (the
NaiveGeneration system of the Graph-R1 paper). `evidence.pipeline --closed-book` adds it to the comparison, which then
shows for every system that searches how many of its right answers the model already had without evidence. The model
may have seen the source texts in training, so this is not a measure of zero knowledge, and it must be measured again
when the model changes.

## Dynamic hypergraph

`python3 -m evidence.dynamic_graph --trace <trace_controller.jsonl> --src $EVIDENCE_DATA_DIR --dst <copy>` adds the
verified claims and their evidence to a COPY of the main hypergraph. A claim is a required retrieve obligation of a
certified question, written with its values. It is stored the way Graph-R1 stores the hyperedges it extracts: a
`<hyperedge>` node, edges to the entities that already exist and are named in it, an entry in
`kv_store_hyperedges.json` and one more vector in `index_hyperedge.bin`. The evidence articles of the claim go to
`provenance_index.json`, so a claim and the passage it restates are one source for the audit, never two. Retrieval is
not changed; start the API on the copy with `python3 script_api.py --data_source <copy name>`.

- The base graph is never modified; the same trace can be added again without duplicating claims.
- `--dry-run` counts what would be added without loading the embedding model.
- A certified answer can still be wrong and its claims are added too; the command prints how many claims come from
  questions whose answer was wrong.
- Measure the benefit on questions that are not in the trace (`evidence.pipeline --exclude`): the claims of a question
  answer that question.
- Needs a trace of this version (the obligations carry their `support`), `networkx`, `faiss` and FlagEmbedding.

## What the report shows

EM / F1, searches and LLM calls per system; for controller runs the share of certified answers, EM on certified
and uncertified answers, and the selective EM (answer only when certified). The baseline is the Graph-R1 agent loop
(think / query / answer) with the same frozen LLM and the same retrieval API, without the RL-trained policy.
Numbers from different LLMs are not comparable; use one model for all systems of a table.

## Conformance with the plan (Evidence-Certificate GraphRAG)

| plan element | status | where |
|---|---|---|
| Evidence Obligations O(q) from the frozen LLM | done | `obligations.py` (validated: ids, dependencies, cycles) |
| Evidence Support Graph G_E(q, a) | one persistent object per question, updated after every step; each step logs its Delta G_E (`ge_delta`), the result logs the size (`evidence_graph`); can be exported | `audit.EvidenceGraph`, `Episode.certify`, `export_graph.py` |
| kappa = provenance-independent support paths, unit = article, unknown source counts once | done | `state.unit`, `state.kappa` |
| evidence cuts, counterfactual fragility, conflicts X, provenance diversity D, robustness R, coverage C | done | `audit.py`, all in the certificate |
| actions FillGap, Bridge, Diversify, Challenge, Verify, Answer | done (Answer = the stop rule) | `controller.py` |
| step reward r = dC + alpha dR + beta dD - gamma dX - lam cost | computed and logged for every step (`reward` in the trace, mean per action in the summary); the controller itself is training-free, so it is a diagnostic and not a learning signal | `controller.execute` |
| Pareto evidence state | done (default); scalar Risk = (1-C) + lam_x X + lam_r (1-R) as an option | `audit.risk`, `--risk-mode` |
| VNE(a|s) = E[Risk(s) - Risk(s')] - Cost(a) | approximated: p (success rate per action kind, optionally learned across questions) times a hand-set gain per situation (uncovered obligation, conflict, single source, unverified cut) minus cost. The gains mirror the terms of the Risk but are not computed as an exact expected Risk difference | `Weights`, `Episode.price` |
| Reasoning Pathology Monitor | retrieval loop = `stall_limit` search steps with Delta G_E = 0 and no Pareto gain; over-retrieval; confirmation bias; ungrounded reasoning leap, checked on every step (a covered obligation over an unsupported hop, or a support edge that Verify found unsupported by its own passage; the edge leaves G_E and the gap reopens); ungrounded answer. Premature confidence needs a model that is ready to answer: no answer is requested without a certificate, so it is measured only with `--probe-uncertified` (one extra call per uncertified question, answer recorded as `probe_answer`, never released) | `Episode.monitor`, `solve` |
| STOP: core obligations covered, graph connected, no unresolved critical conflict, critical cuts audited, max VNE <= cost | done; model confidence is not used | `Episode.run`, `audit` |
| Answer only with a certificate | by default no answer is requested from the LLM without a complete certificate (the trace field `abstained` is true), so nothing can come from the model memory; `--answer-uncertified` restores the old behaviour for analysis, and the comparison output shows the selective EM | `solve`, `compare.py` |
| frozen retrieval (entity + hyperedge dual path, rank fusion) | untouched, used through `/search` | Graph-R1 |
| comparison with the Graph-R1 agent loop | done, same LLM and API | `baseline.py` |
| informed query (repair of a missed first hop) | when the plain queries of an obligation are used up: one blind paraphrase, then up to two LLM queries that read titles and openings of the passages retrieved so far | `controller.informed_queries`, `Episode.fillgap_mode` |
| entity type in matching | the matcher sees the question and skips same-named entities of another kind; obligations must keep the type word (film, album, village ...) | `matcher.MAP_SYSTEM`, `obligations.validate` |
| statistics | Wilson CI of EM, paired wins / losses, exact McNemar, bootstrap CI of the difference, selective prediction by certified / coverage / grounded | `compare.py` |

Not implemented: a confidence / answer-stability stop rule as a contrast baseline (the plan removes model
confidence from the controller), and the learned classifier for sufficiency that was mentioned as future work.

## Assumptions (what is specific to 2WikiMultiHopQA / English / Wikipedia)

- Provenance unit = article title read from the graph's chunk store (`provenance.py`). On a corpus with another chunk layout every passage is UNKNOWN; the controller prints a warning when more than half of the supporting passages have no title.
- All word lists are English and live in `evidence/lexicon.py` (type cues such as `born on`, month names, comparison words, function words). The type word of an entity is read from the question's structure, not from a list of entity types. On another language, replace the lists there; nothing else is tied to a dataset (the corpus folder comes from `EVIDENCE_DATA_DIR`, there is no default).
- The deterministic comparison only fires for `A or B` questions about two dates.

The method section for the paper is `paper/evidence_certificate.tex` (compiles standalone).

## Known limits

- The certificate covers retrieved facts. The Verify step cannot catch a passage that is about a different entity
  with the same name; the final comparison is computed only for dates, other derive steps are an LLM step.
- Independent second sources are rare in 2WikiMultiHopQA (a fact lives in one article), so D stays near 0 there.
- A first-hop miss is only repaired when the informed queries find the right title; if the corpus never returns it, the question stays uncertified.

## Second sources (Diversify)

A second source of a fact is another article that mentions it. The first Diversify query is now the entity pair (the
chosen value plus the entities of the fact, for example `Ann Lee Blue River`), which reaches the article of the value, instead
of the sentence of the fact, which returns the article already held. Whether this raises the 4% success of Diversify
is measured by the action table of the summary; it is a retrieval question, so no unit test can answer it.

## Measured limits of the optional actions (2WikiMultiHopQA, 100 questions)

* Diversify needs a second independent article for a fact. In the final run 187 of 194 covered retrieval obligations
  (96%) had a single source: the corpus has one article per fact, so Diversify cannot succeed. The summary prints this share.
* Bridge was used in 6 questions and never helped. In 5 of the 6 no required fact was covered at the end (the first hop of the chain was not
  retrieved), which is a retrieval failure, not a controller decision. The summary prints how many questions without a certificate
  had nothing found, a partly found chain, or all facts found.
* Challenge could not be chosen with the old hand-set weights (p * gain below the cost of two queries). The gain of every
  action is now the expected risk reduction (one unit per missing certificate condition, at most 1/n of a unit for
  robustness and diversity), Challenge sends one query and runs only after the obligation is audited and nothing is uncovered.

## Layout and fixes after the first controller run

- `evidence/matcher.py` holds the shared pieces (retrieval, matcher, answer prompt). The old single-action loop (`run_mvp.py`) and `losses.py` were removed.
- `evidence/lexicon.py` is the only file with English word lists (stop words, type words, date/place cues, comparison words).
- Self-reference guard compares the value with the question outside parentheses, so `In My Car (Ringo Starr Song)` may be answered with Ringo Starr.
- LLM search queries (paraphrase, counter, informed) keep only names and numbers found in the fact, the question or the passages seen; guessed names and glued tokens are dropped.
- An obligation may not state a year that the question does not give (leaked model knowledge).
