# ai201_project3_takemeter_hung
# TakeMeter — AI201 Project 3 Evaluation Report

TakeMeter is a text classifier trained on Reddit posts from r/television and r/TrueFilm. The task is to assign each post to one of three discourse categories: **critique**, **news\_promo**, or **reaction**. This report covers dataset construction, model training, and a full evaluation of both a zero-shot baseline and a fine-tuned DistilBERT classifier.

---

## Label Definitions

| Label | Definition |
|---|---|
| `critique` | A post that offers critical analysis or evaluation of a TV show or film — structured arguments, thematic readings, or detailed assessments of craft. |
| `news_promo` | A post that shares news, announcements, trailers, casting updates, or industry information. The post's function is to inform, not to evaluate. |
| `reaction` | A post expressing a personal, often casual response — recommendations, questions, first impressions, or viewer discussions without analytical depth. |

---

## Dataset

- **Source:** Reddit — r/television, r/TrueFilm
- **Total examples:** 200
- **Split:** 70% train / 15% validation / 15% test (stratified)
- **Test set size:** 30 examples

**Label distribution (full dataset):**

| Label | Count |
|---|---|
| `critique` | ~80 |
| `news_promo` | ~67 |
| `reaction` | ~53 |

---

## Models

### Baseline — Zero-Shot (Groq / LLaMA 3.3-70B)

`llama-3.3-70b-versatile` via the Groq API, prompted with label definitions and one example per class. No training; classification by prompt alone.

### Fine-Tuned — DistilBERT

`distilbert-base-uncased` fine-tuned with a sequence classification head using HuggingFace Transformers.

**Hyperparameters:**

| Parameter | Value |
|---|---|
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Weight decay | 0.01 |
| Warmup steps | 50 |
| Max sequence length | 256 |

**Training curves:**

| Epoch | Training Loss | Validation Loss | Accuracy |
|---|---|---|---|
| 1 | — | 1.0659 | 0.5333 |
| 2 | 1.0755 | 1.0250 | 0.5333 |
| 3 | 1.0469 | 0.9641 | 0.5333 |

Validation loss decreased across all three epochs, but accuracy never moved off 0.533. This is the first warning sign: the model is improving its calibration but not its decision boundaries, which points to a training distribution problem rather than an optimization failure.

---

## Results

### Overall Accuracy

| Model | Accuracy |
|---|---|
| Zero-shot baseline (Groq / LLaMA 3.3-70B) | **0.800** |
| Fine-tuned DistilBERT | **0.533** |
| Δ (fine-tuned vs. baseline) | −0.267 |

Fine-tuning made the model meaningfully worse. The baseline outperforms it by 26.7 percentage points. This result is analyzed in depth in the error analysis section below.

---

### Per-Class Metrics — Baseline (Groq / LLaMA 3.3-70B)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `critique` | — | — | — | 16 |
| `news_promo` | — | — | — | 10 |
| `reaction` | — | — | — | 4 |
| **Accuracy** | | | **0.800** | 30 |

> Per-class metrics for the baseline were not captured in `evaluation_results.json`. The 0.800 overall figure is confirmed from the results file; class-level breakdown should be re-run from the notebook output if needed.

---

### Per-Class Metrics — Fine-Tuned DistilBERT

From the classification report produced in Section 4 of the notebook:

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `critique` | 0.53 | 1.00 | 0.70 | 16 |
| `news_promo` | 0.00 | 0.00 | 0.00 | 10 |
| `reaction` | 0.00 | 0.00 | 0.00 | 4 |
| **Accuracy** | | | **0.533** | 30 |
| Macro avg | 0.18 | 0.33 | 0.23 | 30 |
| Weighted avg | 0.28 | 0.53 | 0.37 | 30 |

---

### Confusion Matrix — Fine-Tuned Model (Test Set)

Rows are true labels; columns are predicted labels.

| | Predicted: `critique` | Predicted: `news_promo` | Predicted: `reaction` |
|---|---|---|---|
| **True: `critique`** | 16 | 0 | 0 |
| **True: `news_promo`** | 10 | 0 | 0 |
| **True: `reaction`** | 4 | 0 | 0 |

![Confusion matrix](confusion_matrix.png)

The matrix tells the whole story in one look: the model predicted `critique` for every single test example. It correctly classified all 16 genuine `critique` posts, but misclassified every `news_promo` (10 errors) and every `reaction` (4 errors) as `critique`. The model has not learned `news_promo` or `reaction` as distinct categories at all — it collapsed to a single-class output.

---

## Error Analysis

**14 wrong predictions out of 30.** All 14 share the same directional pattern: the true label is `news_promo` (10 cases) or `reaction` (4 cases), and the predicted label is always `critique`. This is not noise — it is a total failure to learn two of the three class boundaries.

---

### Example 1 — `news_promo` predicted as `critique`

**Text:** `The Kelly Clarkson Show`
**True label:** `news_promo`
**Predicted:** `critique` (confidence: 0.37)

**Which labels are being confused?** `news_promo` → `critique`, consistently. This example is the starkest case: five words and a proper noun, nothing else.

**Why is the boundary hard here?** There is no boundary to evaluate. The model has no signal to work with. A show title is not inherently news, a review, or a reaction — it could be any of them. The boundary is hard because the text was truncated during preprocessing to just a headline fragment. The original Reddit post almost certainly had a URL, a thumbnail, or a short description that would have made the `news_promo` label unambiguous. That context was lost.

**Is this a labeling problem or a data problem?** It is a data problem. The label is consistent and correct — a post that just titles a show and links to a clip is clearly `news_promo`. The failure is that the training set likely contains similarly truncated `news_promo` examples alongside short `critique` titles, and the model cannot tell them apart from five words alone. The training signal for `news_promo` is too weak and too inconsistently textured.

**What would fix it?** Two things: preserve more of the original post text (URLs, descriptions, anchor text from links) during preprocessing, and audit the `news_promo` training examples to ensure they carry enough distinctive surface features — publication names, verbs like "announces" or "confirms," proper URL domains like `deadline.com` or `variety.com` — so the model has something to learn from.

---

### Example 2 — `news_promo` predicted as `critique`

**Text:** `CBS Suspends Takedown Notices on Bootleg YouTube Uploads of Stephen Colbert's 'Only in Monroe' Public Access Show After Outcry` (with a `variety.com` URL)
**True label:** `news_promo`
**Predicted:** `critique` (confidence: 0.37)

**Which labels are being confused?** Again `news_promo` → `critique`. This example is more interesting because the text is a complete headline with a news publication URL — exactly the kind of signal that should make `news_promo` straightforward.

**Why is the boundary hard here?** The vocabulary in this headline — "Suspends," "Bootleg," "Outcry" — is evaluative and conflict-framed. It reads like the opening line of a long critical piece about media industry practices. The phrase "After Outcry" in particular sounds like commentary. DistilBERT's attention over these tokens would skew toward the analytic register, not the news-report register. The URL domain `variety.com` is a strong `news_promo` signal, but only if the model has seen enough Variety links in training to weight that feature. Given the small dataset size (~140 training examples), it likely hasn't.

**Is this a labeling problem or a data problem?** Data problem. The label is correct. But the training set probably does not include enough examples where industry-conflict headlines are labeled `news_promo` — meaning the model never learned that adversarial or critical-sounding headlines can still be news. The `critique` examples it saw during training may have used similar combative vocabulary, which the model overgeneralized.

**What would fix it?** Add more `news_promo` training examples that are conflict-framed — industry disputes, cancellations, controversies — so the model learns that the news register is defined by sourcing and function (reporting an event), not by neutral tone. Explicitly including publication domains in the text and labeling them consistently would also help.

---

### Example 3 — `reaction` predicted as `critique`

**Text:** `funmighthold What are the best love stories in TV history?`
**True label:** `reaction`
**Predicted:** `critique` (confidence: 0.37)

**Which labels are being confused?** `reaction` → `critique`. This is one of four `reaction` examples the model failed on, and they all share the same structure: an open question about TV, framed in a way that invites analysis.

**Why is the boundary hard here?** "What are the best love stories in TV history?" sounds like the kind of question a critic would pose as a rhetorical device before answering it themselves. The phrase "TV history" signals scope and seriousness. A model without conversational context cannot tell whether this is a post-opener inviting community discussion (reaction) or the framing of an analytical essay (critique). The critical difference — that this is a question, not an answer — is exactly the kind of structural signal DistilBERT should be able to detect in principle, but apparently hasn't learned to use for this distinction.

**Is this a labeling problem or a data problem?** Possibly both. It is worth asking whether the training set contains `critique` posts that *also* use rhetorical questions as openers, which would make the boundary genuinely ambiguous at the feature level. If `critique` examples like "Is The Wire the greatest TV drama ever made? Here's why it is..." appear in training alongside `reaction` examples like this one, the model has no reliable cue. If the training set's `reaction` examples are predominantly declarative ("I just finished The Shield and...") rather than interrogative, the model never learned that questions can be reactions.

**What would fix it?** Increase the diversity of `reaction` examples to include more question-style posts, list requests ("what are your top X"), and discussion-starter formats. Simultaneously, audit `critique` posts to ensure they are all followed by substantive analytical content — not just a question — so the interrogative structure becomes a reliable signal for `reaction`.

---

## AI-Assisted Pattern Detection

Before writing the examples above, all 14 misclassified posts were submitted to Claude (Sonnet 4.6) with a prompt asking it to identify common patterns across the errors. The AI surfaced four hypotheses:

1. **Truncated headline collapse** — short `news_promo` titles with no body text gave the model nothing to work with. *Verified.* Examples 1, 3, 7, 10, 11, 12 all show this.
2. **Evaluative vocabulary in news headlines** — headlines using words like "Suspends," "Says," or "Tells" sounded like critique openers. *Verified.* Examples 2, 6, 8 show this.
3. **Conversational question format mistaken for rhetorical opener** — `reaction` posts framed as open questions were categorized as `critique` setups. *Verified.* Examples 13, 14 show this clearly.
4. **Username/badge noise as feature contamination** — the AI flagged that usernames and Reddit badge text (e.g., "Profile Badge for the Achievement Top 1% Poster") may have confused the model. *Discarded.* While plausible in theory, these prefixes appear in both correctly classified and misclassified examples, so there is no clear directional signal there.

The AI's pattern hypotheses were useful as a starting checklist. The fourth pattern (username noise) was tested against the full error list and discarded because it does not predict the direction of the error.

---

## Root Cause Summary

The fine-tuned model's failure is not a hyperparameter problem or a training duration problem. The training and validation loss curves show the model was learning — it just could not learn the right distinctions. The root causes are:

**1. Class imbalance in training.** With ~140 training examples split across three classes, `critique` is the plurality class (~56 examples). The model found it optimal to predict `critique` for everything and still score 53% on the test set — better than random chance. The asymmetric training signal essentially taught the model to be a `critique` detector, not a three-way classifier.

**2. Insufficient textual signal in `news_promo` examples.** Many `news_promo` posts are titles and URLs. After tokenization, the most distinctive features (URL domains, source attribution) may not be weighted correctly by a model with only ~50 `news_promo` training examples.

**3. `reaction` underrepresentation.** With the fewest examples of any class, `reaction` is the hardest label to learn. The interrogative question format — the most common `reaction` structure — probably appears too rarely in training for the model to generalize it.

---

## What Would Improve Performance

- **Balance the training set** — oversample `news_promo` and `reaction` to at least 60 examples each, or undersample `critique`.
- **Preserve post structure in preprocessing** — keep URL domains, source attributions, and post body text rather than truncating to titles.
- **Add harder training examples** — include conflict-framed `news_promo` headlines and question-format `reaction` posts that push against the `critique` boundary explicitly.
- **Tighten the label boundary for `critique`** — the definition should require that analytical content is present in the post body, not just implied by the title. This prevents borderline cases from diluting the training signal.
- **Consider more epochs or a lower learning rate** — though the primary issue is data, 3 epochs on 140 examples with `load_best_model_at_end=True` may not give the model enough passes to internalize the minority classes.

---

## Files

| File | Description |
|---|---|
| `tv_discourse_final.csv` | Full labeled dataset (200 examples) |
| `evaluation_results.json` | Accuracy scores for both models |
| `confusion_matrix.png` | Confusion matrix for fine-tuned model |
| `Copy_of_ai201_project3_takemeter_starter_clean.ipynb` | Full training and evaluation notebook |