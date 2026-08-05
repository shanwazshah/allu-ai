# Threshold Calibration

Two thresholds in this system decide whether the pipeline *acts* or *refuses*.
Both were set from measured score distributions, not intuition — and in both
cases the first guessed value was wrong.

---

## 1. Retrieval abstention gate

**Question:** below what similarity should retrieval return *nothing*, so the
bot refuses instead of answering off-topic?

**Method.** Score on-domain and off-domain queries, then look for a gap.

| Query type | Best dense score |
|---|---|
| On-domain (worst case) | 0.553 |
| Off-domain: *"Who is the president of the United States?"* | 0.146 |
| Off-domain: *"Where is the best biryani in Hyderabad?"* | 0.321 |

The hard cases are off-domain queries that **share vocabulary** with the corpus
— "Hyderabad" appears in the corpus because that is where Allu Arjun married.
An initial eyeballed floor of **0.20** let both of those through.

**Result:** dense floor **0.35**, plus a cross-encoder floor of **0.0**. The
cross-encoder separates far more cleanly (worst on-domain **+4.90**, best
off-domain **−8.78** — a 13-point gap), because it reads the query and passage
together rather than comparing two independent embeddings.

Verified: 5/5 off-domain queries abstain, 100% recall retained on-domain.

---

## 2. Semantic cache threshold

**Question:** above what similarity are two questions "the same question", so a
cached answer can be reused?

**Method.** Score 8 true paraphrase pairs (should hit) against 8 distinct
question pairs (must miss).

### Paraphrases — should HIT

| Score | Pair |
|---|---|
| 0.9706 | "What are Allu Arjun's best movies?" ~ "Best Allu Arjun films?" |
| 0.9268 | "Who is Allu Arjun's wife?" ~ "Allu Arjun wife name" |
| 0.8904 | "Who directed Arya and what year did it release?" ~ "Arya movie director and release year?" |
| 0.8864 | "Who directed Arya?" ~ "Arya director?" |
| 0.8858 | "When was Pushpa 2 released?" ~ "Pushpa 2 release date" |
| 0.7796 | "Who composed music for Pushpa?" ~ "Pushpa music director?" |
| 0.6524 | "Tell me about his National Award" ~ "What about Allu Arjun's National Award?" |
| 0.6356 | "What is Pushpa Raj's catchphrase?" ~ "Pushpa famous dialogue?" |

### Distinct questions — must MISS

| Score | Pair |
|---|---|
| **0.9134** | **"When was Pushpa 2 released?" vs "When was Pushpa 1 released?"** |
| 0.8524 | "Who is Allu Arjun's wife?" vs "Who is Allu Arjun's father?" |
| 0.7608 | "Who directed Arya?" vs "What year did Arya release?" |
| 0.7112 | "Who composed music for Pushpa?" vs "Who acted in Pushpa?" |
| 0.5147 | "Tell me about his awards" vs "Tell me about his family" |
| 0.4115 | "What are his best movies?" vs "What are his best dance numbers?" |
| 0.3747 | "Who directed Arya?" vs "Who directed Pushpa?" |
| 0.2095 | "What is his catchphrase?" vs "What is his net worth?" |

### The finding

**The classes overlap.** Lowest paraphrase **0.6356** sits far below highest
distinct pair **0.9134** — a separation gap of **−0.28**. No single cosine
threshold works:

| Threshold | Paraphrases hit | **False hits** |
|---|---|---|
| 0.80 | 5/8 | **2/8** |
| 0.85 | 5/8 | **2/8** |
| 0.88 | 5/8 | **1/8** |
| 0.90 | 2/8 | **1/8** |

A false hit here is not a small cost. `"Pushpa 2 release date"` and
`"Pushpa 1 release date"` score **0.91**, so a threshold low enough to be
useful would serve **Pushpa 1's answer to a Pushpa 2 question** — a
confidently wrong answer, far worse than a cache miss.

**Why it happens:** sentence embeddings compress meaning into a fixed vector.
The token that distinguishes these two questions — a single digit — is exactly
the kind of low-frequency, high-information token that gets blurred.

### The fix: similarity **and** an entity guard

A cache hit now requires both:

1. cosine similarity ≥ **0.88**, and
2. identical **discriminative entities** — numbers and proper nouns
   (`{"pushpa", "2"}` vs `{"pushpa", "1"}` → blocked).

Capitalised grammar words (*What, Who, Best, Tell…*) are excluded by a
stopword list rather than by position, because a question can *begin* with its
entity ("Arya director?").

**Result:** 5/8 paraphrases cached, **0/8 wrong answers**, verified by 13
tests in `tests/test_core.py`.

---

## The transferable lesson

Both cases followed the same shape:

1. A guessed threshold looked fine in casual testing.
2. Measuring the actual distribution showed the classes **overlap**.
3. A single scalar could not separate them — a **second, orthogonal signal**
   was needed (cross-encoder scores for retrieval; lexical entities for the
   cache).

Where correctness and cost trade off, prefer the failure that costs money over
the one that costs trust: a cache miss is a few hundredths of a cent; a wrong
cached answer is a user being confidently misled.
