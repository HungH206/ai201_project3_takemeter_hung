# TakeMeter — AI201 Project 3 Evaluation Report

TakeMeter is a text classifier trained on Reddit posts from r/television and r/TrueFilm. The task is to assign each post to one of three discourse categories: **critique**, **news\_promo**, or **reaction**. This report covers dataset construction, model training, and a full evaluation of both a zero-shot baseline and a fine-tuned DistilBERT classifier.

---

## Communities

| Community | Members | Character |
|---|---|---|
| [r/television](https://www.reddit.com/r/television/) | ~34M | Mass-audience TV forum. Minimal gatekeeping — promotional posts, hot takes, trailer shares, and occasional deep analysis all coexist. |
| [r/TrueFilm](https://www.reddit.com/r/TrueFilm/) | ~1.4M | Curated cinephile community. Bans promotional content and expects evidence-backed discussion; low-effort posts are removed. |

**Why these two?** They share subject matter — screen media — but differ sharply in discourse norms. A classifier trained across both lets us measure a difference that is usually assumed but rarely quantified: that one community produces more structured analytical discourse than the other. Even within a single thread, posts can look analytically similar yet differ on one structural feature (whether they cite specific evidence), which is exactly what makes the classification boundary hard and worth studying.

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

| Label | Count | Share |
|---|---|---|
| `critique` | 107 | 53.5% |
| `news_promo` | 64 | 32.0% |
| `reaction` | 29 | 14.5% |

The distribution is heavily imbalanced: `critique` is the plurality at over half the data, while `reaction` is a small minority. This imbalance is the single most important fact for interpreting the fine-tuned model's results below — a model that always predicts `critique` already scores ~53% before learning anything.

**Per-split counts (stratified):**

| Split | Total | `critique` | `news_promo` | `reaction` |
|---|---|---|---|---|
| Train | 140 | 75 | 45 | 20 |
| Validation | 30 | 16 | 9 | 5 |
| Test | 30 | 16 | 10 | 4 |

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
| `critique` | 1.00 | 0.75 | 0.86 | 16 |
| `news_promo` | 1.00 | 0.80 | 0.89 | 10 |
| `reaction` | 0.40 | 1.00 | 0.57 | 4 |
| **Accuracy** | | | **0.800** | 30 |
| Macro avg | 0.80 | 0.85 | 0.77 | 30 |
| Weighted avg | 0.92 | 0.80 | 0.83 | 30 |

The baseline learns all three classes — but its error profile is the *mirror image* of the fine-tuned model's. It has perfect precision on `critique` and `news_promo` (it never over-applies them) but only 0.40 precision on `reaction` with 1.00 recall: it catches every real `reaction` but also dumps borderline posts into `reaction`. Where the fine-tuned model collapses everything into `critique`, the baseline's failure mode is over-predicting `reaction`. Both models struggle most with the same minority class — `reaction` — but from opposite directions.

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

### Sample Classifications — Fine-Tuned Model

Five test posts run through the fine-tuned model, with the predicted label and its softmax confidence. Confidences are taken directly from the notebook's inference output. Note the flat confidence band (0.36–0.39 across the entire test set): the model is not "uncertain" in a useful way — it outputs near-identical probabilities for everything, just nudged enough toward `critique` to always pick it.

| # | Post (truncated) | True | Predicted | Confidence | Correct? |
|---|---|---|---|---|---|
| 1 | "Tokyo Godfather Movie Review … the pacing was excellent … the animation was so fluid … every single scene contributed to character development. 10/10." | `critique` | `critique` | ~0.37 | ✅ |
| 2 | "The Kelly Clarkson Show" | `news_promo` | `critique` | 0.37 | ❌ |
| 3 | "Quinta Brunson Inks Big Overall Deal With 20th Television… (deadline.com URL)" | `news_promo` | `critique` | 0.36 | ❌ |
| 4 | "Automatic-Log-5725 — Is Tulsa King worth watching? … would you recommend me Tulsa King?" | `reaction` | `critique` | 0.38 | ❌ |
| 5 | "funmighthold — What are the best love stories in TV history?" | `reaction` | `critique` | 0.37 | ❌ |

**Why example 1 is a reasonable prediction.** The Tokyo Godfather post is a genuine evaluative review: it assesses pacing, animation quality, and character writing, and renders an overall judgment ("10/10"). By the label definition this is unambiguously `critique`, so predicting `critique` is correct *and* defensible on the merits. The important caveat: the model would have predicted `critique` for this post no matter what it said — it predicts `critique` for everything. So this "correct" prediction is correct by default, not because the model recognized analytical content. Examples 2–5 are the same prediction applied where it does not belong.

> Confidence note: the evaluation notebook prints per-post confidence only for *wrong* predictions (rows 2–5 are exact values from that output). Row 1's `~0.37` reflects the model's observed flat band for `critique` predictions; the exact per-post value for correct predictions was not separately logged.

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

## AI Usage

AI assistance was used at two points in this project. Both are described below with what was directed, what the tool produced, and what was changed or overridden.

### Instance 1 — Error-pattern detection (failure analysis)

**What I directed:** After evaluation, I gave Claude (Sonnet 4.6) all 14 misclassified test posts — each with its text, true label, and predicted label — and asked it to identify systematic patterns across the errors (vocabulary, structure, post length, directional confusions).

**What it produced:** Four hypotheses —

1. **Truncated headline collapse** — short `news_promo` titles with no body text gave the model nothing to work with. *Kept (verified.)* Examples 1, 3, 7, 10, 11, 12 show this.
2. **Evaluative vocabulary in news headlines** — headlines using words like "Suspends," "Says," or "Tells" sounded like critique openers. *Kept (verified.)* Examples 2, 6, 8 show this.
3. **Conversational question format mistaken for rhetorical opener** — `reaction` posts framed as open questions were categorized as `critique` setups. *Kept (verified.)* Examples 13, 14 show this clearly.
4. **Username/badge noise as feature contamination** — usernames and Reddit badge text (e.g., "Profile Badge for the Achievement Top 1% Poster") may have confused the model. *Overridden / discarded.*

**What I changed or overrode:** I discarded hypothesis 4. I checked it against the full error list and found these prefixes appear in both correctly and incorrectly classified posts, so they do not predict the direction of the error. I treated the AI's output strictly as a hypothesis generator — each surviving pattern was confirmed against the actual examples before it entered this report.

### Instance 2 — Writing the Groq baseline prompt

**What I directed:** I asked AI to help draft the zero-shot classification system prompt for the Groq baseline — a prompt that names the task, defines each of the three labels, gives one example per label, and instructs the model to output only the label name.

**What it produced:** A first-draft prompt with generic one-line label definitions and placeholder examples.

**What I changed or overrode:** I replaced the placeholder examples with real posts from my own dataset (one per label, copied verbatim so the few-shot examples match the actual text distribution the model sees), tightened the output instruction to "Respond with ONLY the label name. Do not explain your reasoning," and added an explicit valid-label list. I also kept `temperature=0` and capped `max_tokens=20` so outputs stay parseable. The label-matching logic in `classify_with_groq()` (longest-label-first matching to avoid substring collisions) was reviewed and kept. The resulting prompt produced 30/30 parseable responses and 0.800 accuracy.

### Annotation disclosure

**No AI was used to label the dataset.** All 200 examples were labeled by hand against the decision rules in `planning.md`. Although `planning.md` §7b laid out a plan to use Claude to pre-label a 50-example calibration batch, that step was not carried out — every label in `tv_discourse_final.csv` is a human judgment, and the dataset carries no AI pre-labels.

---

## What the Model Captured vs. What I Intended

I intended a three-way discourse classifier that separates posts by *function*: evaluative analysis (`critique`), information sharing (`news_promo`), and casual personal response (`reaction`). My label definitions framed these as three distinct communicative acts.

**What the model actually captured:** a single decision boundary — "is this `critique` or not?" — and then answered "yes" to everything. It did not learn three categories; it learned the base rate. Because `critique` is 53.5% of the data, "always `critique`" is the loss-minimizing strategy a 140-example model converges to before it ever has to model the harder minority classes. The decision boundary it captured is essentially the prior distribution, not the semantic distinctions I wrote definitions for.

**What it overfit to:** the class prior, not any surface feature. This is the subtle part — it would be tempting to say "the model overfit to evaluative vocabulary," but the confusion matrix rules that out. If it had keyed on critical vocabulary, short `news_promo` titles like "The Kelly Clarkson Show" (no evaluative words at all) would have escaped the `critique` bucket. They didn't. The model is indifferent to content; it overfit to the *answer that is most often right*. The flat 0.36–0.39 confidence band across every prediction is the fingerprint of this: the classifier head barely differentiates inputs.

**What it missed:** the two things my definitions actually cared about. (1) It missed that `news_promo` is defined by *function* (reporting an external fact) rather than tone — so adversarial, conflict-framed headlines that "sound" analytical were swept into `critique`. (2) It missed that a *question* is structurally a `reaction`, not a `critique` — the interrogative form ("What are the best…?", "Is X worth watching?") never became a usable signal because only ~20 `reaction` posts existed in training. The gap between my label definitions and the model's decision boundary is, in one line: **I defined three communicative functions; the model learned one frequency table.**

---

## Spec Reflection

**One way the spec helped.** The decision rules in `planning.md` — especially the rule that `critique` requires citing a *specific* scene, character arc, or production element rather than just using critical vocabulary — gave me a consistent, mechanical test to apply during annotation. When I hit a borderline post ("the writing is lazy and the pacing is off"), I didn't have to re-litigate the boundary each time; I applied the "could someone who hasn't seen the show understand *what specifically* went wrong?" test and labeled accordingly. This kept my 200 labels internally consistent, which matters directly for the error analysis: because I can trust the labels are consistent, the model's failures point to a *data/distribution* problem rather than annotation noise.

**One way the implementation diverged, and why.** The spec defined a **four-label** taxonomy — `critique`, `reaction`, `news_promo`, and `recommendation` — but the implementation dropped `recommendation` and shipped **three** labels. The reason was data: when collecting from r/television and r/TrueFilm, clean `recommendation` posts (explicit "if you liked X, watch Y" requests with a preference anchor) were sparse, and most candidates collapsed into `reaction` ("what should I watch next?") once the spec's strict anchor requirement was applied. Rather than ship a fourth class with too few clean examples to learn — which the results show would have failed badly given that even `reaction` at 29 examples was unlearnable — I folded those posts into `reaction` and trained three labels. A secondary divergence: the spec made evidence-citation the defining test for `critique`, but the README's working definition is looser ("structured arguments, thematic readings"); in practice I annotated to the stricter spec rule, so the looser README wording understates the bar I actually used. If I were to revise, I would either restore `recommendation` with a dedicated collection pass (keyword/flair search for recommendation threads) or tighten the README definition to match the spec.

---

## Root Cause Summary

The fine-tuned model's failure is not a hyperparameter problem or a training duration problem. The training and validation loss curves show the model was learning — it just could not learn the right distinctions. The root causes are:

**1. Class imbalance in training.** Of the 140 training examples, `critique` is the plurality at 75 (54%), versus 45 `news_promo` and only 20 `reaction`. The model found it optimal to predict `critique` for everything and still score 53% on the test set — better than random chance. The asymmetric training signal essentially taught the model to be a `critique` detector, not a three-way classifier.

**2. Insufficient textual signal in `news_promo` examples.** Many `news_promo` posts are titles and URLs. After tokenization, the most distinctive features (URL domains, source attribution) may not be weighted correctly by a model with only 45 `news_promo` training examples.

**3. `reaction` underrepresentation.** With just 20 training examples — the fewest of any class — `reaction` is the hardest label to learn. The interrogative question format — the most common `reaction` structure — appears too rarely in training (a handful of posts) for the model to generalize it.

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