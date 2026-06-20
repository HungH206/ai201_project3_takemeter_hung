# planning.md — Discourse Quality Classifier
## r/television × r/TrueFilm

---

## 1. Community

**Communities chosen:** [`r/television`](https://www.reddit.com/r/television/) (~34M members) and [`r/TrueFilm`](https://www.reddit.com/r/TrueFilm/) (~1.4M members).

**Why these two?** They share subject matter — screen media — but differ sharply in discourse norms. `r/television` is a mass-audience forum with minimal gatekeeping: promotional posts, hot takes, trailer shares, and occasional deep analysis all coexist. `r/TrueFilm` explicitly bans promotional content and requires evidence-backed discussion; low-effort posts are removed by moderators. This contrast is the point: a classifier trained on both communities can quantify a difference that is assumed but rarely measured — that one community genuinely produces more structured analytical discourse than the other.

**Why is this a good fit for classification?** The discourse is varied enough to be interesting because even within a single thread, you see posts that look analytically similar but differ in a single structural feature (whether they cite specific evidence). That fine-grained difference is exactly what makes a machine learning boundary hard to learn and worth studying. The communities are also large enough to collect hundreds of labeled examples without exhausting the available data.

---

## 2. Labels

Four mutually exclusive labels:

**`critique`** — The post makes a structured argument or evaluation about a film or show's narrative, themes, craft, or production, supported by at least one specific scene, shot, character arc, or production element as evidence.

- Example 1: "The pacing in Shogun Episode 4 perfectly mirrors Toranaga's political strategy — slow, deliberate, withholding information from the audience until the final 10 minutes, forcing the viewer into the same uncertainty as Blackthorne."
- Example 2: "Chungking Express uses spatial restriction (the tight apartment, the snack bar counter) to literalize emotional unavailability — every character is physically proximate but structurally isolated."

**`reaction`** — An immediate, highly subjective response that asserts quality or emotional impact using broad claims, without citing specific textual evidence from the work itself.

- Example 1: "I literally can't stop crying after that Succession finale. Give everyone an Emmy right now — best show of the decade."
- Example 2: "Unpopular opinion but The Office is not funny at all and severely overrated. I just don't get the hype."

**`news_promo`** — Objective sharing of industry information (trailers, release dates, casting announcements, award results, renewals or cancellations) without original analysis appended.

- Example 1: "HBO announces The Last of Us Season 2 will officially premiere April 2025."
- Example 2: "Anora wins the Palme d'Or at Cannes 2024."

**`recommendation`** — A post that explicitly solicits or offers viewing suggestions tied to a stated preference, comparison, or anchor title ("If you liked X, watch Y" / "What should I watch if I loved X?").

- Example 1: "Just finished The Bear Season 2 and feel emotionally destroyed — what should I watch next?"
- Example 2: "If you loved the slow-burn dread of Hereditary, you need to see The Wailing (2016) — same family-collapse structure but with folklore as the mechanism."

---

## 3. Hard Edge Cases & Decision Rules

### Edge Case 1: `critique` vs. `reaction` — the buzzword post

**The problem:** Posts that use critical vocabulary ("lazy writing," "bad pacing," "underdeveloped characters") without ever pointing to a specific scene, episode, or character arc as evidence.

**Ambiguous example:** "This season of True Detective is terrible because the writing is incredibly lazy and the pacing is all over the place."

The post uses critical terms. It makes a causal claim. But it provides no specific evidence — no scene, no example of a poorly-written moment, no episode where pacing fails.

**Decision rule:** `critique` requires citing at least one specific scene, character arc, shot, or production element by name or episode. Critical vocabulary without a concrete referent = `reaction`. The test: could someone who hasn't seen the show understand *what specifically* went wrong? If no, it's `reaction`.

### Edge Case 2: `reaction` vs. `recommendation` — the "everyone should watch this" post

**The problem:** Posts that praise a work and implicitly suggest others watch it, without a formal comparison or anchor.

**Ambiguous example:** "Paterson (2016) is one of the most quietly profound films ever made. Everyone who loves film needs to see it."

This could be `reaction` (unprompted praise) or `recommendation` (implicit suggestion).

**Decision rule:** `recommendation` requires either (a) an explicit preference anchor ("if you liked X," "for fans of slow cinema") or (b) a direct request for suggestions. Standalone praise, even if it ends with "you should watch this," is `reaction`. The structural test: is there a request or a comparison? If neither, it's `reaction`.

### Edge Case 3: `news_promo` vs. `critique` — the analysis-lede post

**The problem:** Posts that open with a factual announcement but pivot to original argument.

**Ambiguous example:** "The Bear renewed for Season 4 — but is this a mistake? The show has clearly run out of story and the renewal feels like a cash grab."

**Decision rule:** Label by the primary content. If the factual announcement is the payload and analysis is a brief aside (one sentence), it's `news_promo`. If the announcement is a hook and the post develops an original argument beyond the fact itself, it's `critique`. Heuristic: is the factual announcement removable without gutting the post's purpose? If yes, it's `critique`.

---

## 4. Data Collection Plan

**Sources:**
- `r/television` — hot, top (month), top (year) feeds scraped via Reddit's public JSON API (`/r/television/hot.json`, `.../top.json?t=month`)
- `r/TrueFilm` — same feeds, same method

**Target distribution:**

| Label | Target count | Expected source |
|---|---|---|
| `critique` | 75 | Heavily r/TrueFilm; some r/television |
| `reaction` | 75 | Heavily r/television |
| `news_promo` | 30 | Exclusively r/television (r/TrueFilm bans it) |
| `recommendation` | 30 | Exclusively r/television |
| **Total** | **210** | Buffer of 10 for rejected/ambiguous posts |

**If a label is underrepresented after 200 examples:**

- `critique` underrepresented: go deeper into r/TrueFilm comment sections; top posts of all time
- `news_promo` or `recommendation` underrepresented: search r/television for flair tags ("News", "Discussion") or keyword searches ("what should I watch", "just announced")
- If `reaction` is underrepresented (unlikely): pull from r/television's rising feed, which surfaces fresher, lower-quality posts

**What I will collect per example:** post title, post body (first 500 characters), subreddit source, flair if present, upvote count, label.

---

## 5. Evaluation Metrics

**Primary metrics:**

- **Macro F1** — the primary metric. Because the label distribution is imbalanced (more `critique` and `reaction` than `news_promo` and `recommendation`), macro F1 averages performance equally across all four labels. A high accuracy score could be achieved by ignoring the minority classes entirely; macro F1 will catch that.

- **Per-class F1** — reported separately for all four labels. The `critique`/`reaction` boundary is the hardest and most important; I want to see its F1 in isolation, not averaged away.

**Secondary metrics:**

- **Confusion matrix** — to identify which misclassifications are systematic. The most expected error pattern is `critique` predicted as `reaction` (the buzzword problem). If the matrix shows this, the feature engineering needs to add evidence-phrase detection.

- **Precision/Recall tradeoff for `critique`** — in a real deployment (a moderation tool that surfaces analytical posts), false positives (labeling `reaction` as `critique`) are costly because they dilute the feed. Higher precision on `critique` is more valuable than higher recall; I'll track this separately.

**Why not accuracy alone:** With four labels and an imbalanced distribution (~35%/35%/14%/14%), a classifier that always predicts `critique` or `reaction` can achieve ~70% accuracy while being completely useless for `news_promo` and `recommendation`. Accuracy hides this failure. Macro F1 does not.

---

## 6. Definition of Success

**Minimum viable threshold (good enough for deployment):**

- Macro F1 ≥ 0.72 on held-out test set (80/20 train/test split)
- Per-class F1 ≥ 0.65 for every label, including minority classes
- `critique` precision ≥ 0.75 (acceptable false positive rate for a feed-surfacing tool)

**Rationale:** A macro F1 of 0.72 across four labels with this level of semantic difficulty is meaningfully better than a majority-class baseline (~0.35 macro F1). It means the model has learned the evidence-citation distinction, not just surface vocabulary. The `critique` precision floor of 0.75 is the deployment gate: below that, the tool misleads users about what counts as analysis.

**Stretch target:**

- Macro F1 ≥ 0.80
- `critique` F1 ≥ 0.78 (precision and recall both pulling weight)

**How I'll know objectively whether I hit the threshold:** At the end of evaluation, I will compute macro F1 and per-class F1 on the held-out test set using sklearn's `classification_report`. If macro F1 ≥ 0.72 AND all per-class F1 ≥ 0.65 AND `critique` precision ≥ 0.75, the classifier meets the deployment bar. If any single condition fails, it does not — regardless of accuracy.

---

## 7. AI Tool Plan

### 7a. Label Stress-Testing (before annotation)

**Plan:** Before annotating any examples, I will give Claude the four label definitions and all three edge case descriptions and ask it to generate 10–15 posts that sit at the boundary between two labels — specifically targeting the `critique`/`reaction` boundary and the `reaction`/`recommendation` boundary.

**What I'll do with the output:** For each generated post, I'll try to apply my own decision rules without looking at Claude's suggested label. If I can't reach a confident classification in under 30 seconds, my definitions need tightening. I'll revise the decision rules until every stress-test post is classifiable without hesitation.

**Why this matters:** Discovering definition failures at this stage costs nothing. Discovering them at example 150 means relabeling dozens of posts.

### 7b. Annotation Assistance

**Decision:** I will use Claude to pre-label a first batch of 50 examples before reviewing them myself, as a calibration exercise — not as ground truth.

**Protocol:**
1. Collect 50 raw posts
2. Label them myself (blind to Claude's labels)
3. Give the same 50 posts to Claude with the label definitions and ask for classifications with reasoning
4. Compare where we agree and disagree
5. For every disagreement, apply my decision rules and produce the final label — human judgment wins

**Tracking:** Each row in the dataset CSV will have a `pre_labeled_by_ai` boolean column. This will be disclosed in the AI usage section of the final writeup. I will not use AI pre-labels for any of the 50 calibration examples in the final training set without human review.

**Tool:** Claude Sonnet 4.6 via Claude Code or claude.ai.

### 7c. Failure Analysis

**Plan:** After model evaluation, I will collect all misclassified examples from the test set and give them to Claude with the prompt: "Here are N posts that a text classifier misclassified. Each row shows the post text, the true label, and the predicted label. Identify any patterns in why the classifier failed — look for systematic confusions, vocabulary patterns, post structures, or post lengths that correlate with errors."

**What I'll look for:**
- Does the model systematically predict `reaction` for short `critique` posts? (Length bias)
- Does the model predict `critique` for any post containing critical vocabulary? (Vocabulary shortcut)
- Are `news_promo` posts being confused with `reaction` because both lack specific evidence?

**How I'll verify the patterns:** For each pattern Claude identifies, I'll manually pull all examples matching that pattern from the test set and confirm the error rate is actually higher in that subset before including it in the writeup. Claude's failure analysis is a hypothesis generator, not a final answer.
