# Documentation

| Document | What it covers |
|---|---|
| **[AlluAI_Project_Documentation.pdf](AlluAI_Project_Documentation.pdf)** | The complete project in three sections: **Overview** (plain English), **Detail** (how each part works), **Deep Dive** (every engineering decision and the evidence behind it) |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | System shape, request lifecycle, retrieval design, measured results, CI gates |
| **[CALIBRATION.md](CALIBRATION.md)** | How the two decision thresholds were set from measured score distributions — and why a single threshold could not work |

## The four findings

Short version of what this project actually taught, each backed by data in the
documents above.

**1. Accuracy can reward hallucination.** A retrieval failure still scored a
*pass* because the model answered from pretraining memory, while a model that
honestly abstained scored a *fail*. Accuracy and faithfulness must be separate
metrics.

**2. Semantic caching is unsafe for factual QA without a guard.**
`"Pushpa 2 release date"` vs `"Pushpa 1 release date"` = **0.91** cosine, while
a true paraphrase = **0.64**. The classes overlap, so a similarity threshold
alone would serve a confidently wrong cached answer. Fixed with a
discriminative-entity guard.

**3. Adversarial testing finds real bugs.** The red-team suite's first run
caught a filter defeated by a typo, and a **credit card misclassified as an
Aadhaar number** — leaving four digits unredacted.

**4. Keyword evaluation is blind to retrieval noise.** Recall reads 100%, but
context precision is **0.69** — roughly a third of every prompt is irrelevant
context that keyword scoring counts as perfect.

## Running the evaluations

```bash
pytest tests/ -q                       # 25 unit tests, <1s
python evals/run_redteam.py            # adversarial safety (CI gate)
python evals/gate_retrieval.py         # retrieval regression (CI gate)
python evals/ragas_metrics.py          # faithfulness / precision / recall
python evals/run_evals.py --evidence   # 31-case end-to-end exam
```
