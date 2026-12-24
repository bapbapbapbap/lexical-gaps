# Leftover features: criteria fixed before any results (2026-12-23)

Question: do language models hold features that are real (repeat, are shared across
independently trained models, and do something) but that an automatic labeler cannot put into words?

Models: Pythia-1.4B, OLMo-2-1B, Qwen2.5-1.5B, SmolLM2-1.7B (all base models, different labs and tokenizers).
Dictionaries: TopK sparse autoencoders, 16,384 features, k=40, 3 seeds per model, about 60% depth,
first principal component removed before training (Delisle & Tan 2026).

A feature is a SURVIVOR only if it passes all of these.

1. Usable: fires on at least 40 held-out positions and on fewer than 5% of them.
2. Repeats: decoder cosine >= 0.7 with some feature in BOTH other seeds of the same model.
3. Shared: activation correlation >= 0.5 with some feature in at least 2 of the 3 other models,
   on the same text at word positions where all four tokenizers agree.
   The same maximum computed on misaligned text is reported as the null.
4. Unlabeled: the best of 3 explanations scores <= 0.60 balanced accuracy at telling held-out
   activating positions from random positions (0.50 is chance). Random positions are the EASY test,
   so failing it is a real failure.
5. Causal: removing it where it fires changes the next-token prediction more than removing a random
   direction of the same size (above the 95th percentile of random directions).

Reported either way: the count at each step, and the same causal numbers for labeled features.
If nothing survives, the finding is "none found at this scale, with this labeler".

Known weak link: criterion 4 can fail because the labeler is bad, not because the concept has no word.
So survivors are candidates. They get read by hand before anyone calls them anything else.

---

## Addendum, fixed Thu 2026-12-24 at 3 pm Central, before any of these analyses ran

Cutoffs 1–5 above are unchanged. Stages 1 and 2 are done (results in `claude/HANDOFF.md`).
These tests are added because prior work (`claude/LITERATURE.md`, QCRI 2022) found that most of the
"unaligned" residue in BERT-family models was combinations of ordinary human categories. Our survivors
have to get past that explanation before they count.

### A. Survivors as computed from leftovers-s2-full
- Unlabeled: the best `bal` over a feature's tries is <= 0.60.
- Causal, as first applied: for each feature, divide `kl` and each of its 8 random-direction KLs
  (`kl_iso0-3`, `kl_dat0-3`) by the mean of those 8. The feature passes if its ratio is above the 95th
  percentile of all the random ratios within its model. Stricter version: `kl` beats all 8 of its own
  random directions. Report both (747 and 749 survivors out of 2,000).

### B. Sanity checks (descriptive, no pass/fail)
1. Find the feature(s) behind the scrambled-text match of 1.0 and say whether they're constant or dead.
2. Single-word share: a feature is "single-word" if at least 80% of its held-out firings fall on one
   lowercased word type. Report the rate for labeled features, unlabeled features and survivors.

### C. Composition test
Search on odd chunks (`CH % 2 == 1`), score on even chunks (`CH % 2 == 0`), the same split the labeler used.
Positives are positions where the feature fires. Negatives are an equal number of random non-firing positions.
Score is balanced accuracy, the same as cutoff 4.

Formulas allowed: at most 3 literals, as L1, L1∧L2, L1∨L2, L1∧L2∧L3, L1∨L2∨L3, (L1∧L2)∨L3 or (L1∨L2)∧L3.
Literals may be negated. Beam search with a beam width of at least 20.

**C1, inventory route (primary).** Literals are human-defined labels of the marked word, plus the same
labels for the previous word: spaCy coarse POS, fine tag, dependency relation, entity type, morphology
features, word shape and casing, first or last word of its sentence, sentence-position quintile, the 200
most common 3-character prefixes and suffixes, and the WordNet lexname of its first noun or verb sense.
A survivor is **explained** if its best formula scores > 0.60 on the scoring half. That is the same bar as
cutoff 4, so words and inventories face one standard. Also report how many clear 0.80.
Explained survivors drop out. What's left are the **survivors after composition**.
Reference run: apply C1 to a random 200 of the labeled features too.

**C2, feature route (secondary, descriptive).** Literals are the other features of the same seed-0
dictionary ("fires" or "doesn't fire"). Candidates can be limited to the 200 features that co-fire most
with the survivor, by Jaccard similarity. Report how many survivors are explained at > 0.60 and at > 0.80,
and for each explaining formula, how many of its parts are labeled features. C2 removes nothing.

**C3, token route (secondary, descriptive).** Added Thu 2026-12-24 after 5 pm Central, before any part of C
had run; the commit that adds it is the record of the time. Literals are (offset, token) pairs in each model's own
tokens, fit as monotone linear threshold functions by the method of Singh (2026), "Executable annotations of SAE
features," ICLR 2027, [arXiv 2612.29416](https://arxiv.org/abs/2612.29416).
- Why: on the standard detection benchmark, Singh's token rules outscore LLM descriptions, and at natural
  prevalence they score about 5–24× higher (abstract). In his census of the layer-19 65k dictionary, 75% of true
  positives need at most 3 literals (Section 4). Short token phrases are the likeliest place for an "unlabeled" survivor to turn out
  describable after all, and C1's categories don't cover them.
- Code: Singh's released code, unchanged, with default settings except the label threshold, which the
  code makes you set (`-t 0` for the primary run, `-t 0.15 --band-exclude` for the secondary), at
  [github.com/ansingh1214/feature-dissection](https://github.com/ansingh1214/feature-dissection), commit
  `de30e4e90dff01d33dd4fa2ac99b1c27f69300ca` (MIT). Its defaults split the text into contiguous blocks of 25%
  train, 25% tune and 50% test, fit an ℓ1-penalized non-negative logistic model over 75 λ values, and pick λ
  and the decision threshold by F1 at natural prevalence on the tune block (Section 2 and the appendices).
  The only new code is the activation step, which the README says each new model must supply.
- Features: all 2,000 sampled in s2-full, so one run covers survivors, labeled features and C1's 200
  reference features.
- Activations: each model's seed-0 dictionary, rerun on every token (s1c stored aligned word positions only).
  This step needs a GPU.
- Text given to Singh's pipeline: the odd chunks of `eval.json`, plus the first 5M tokens (counted in each
  model's own tokens, documents in file order) of FineWeb `sample/10BT/001_00000.parquet`, a file stage 1
  didn't use. The even chunks are never shown to it. The extra text is there because the code skips any
  feature with fewer than 10 train or 5 tune positives, and the odd chunks alone would leave many rare
  features below that.
- Labels: primary τ = 0, so a token is positive if the feature fires at all. That is the setting of Singh's
  Section 3, where his rules were compared with LLM descriptions, and it matches cutoff 4. Secondary τ = 0.15
  of the range, the setting of his Section 4 census, with firing tokens below it dropped. For TopK the floor
  of the range is 0 and the top is the feature's largest activation in Singh's text.
- Scores: Singh's own F1, TPR and FPR at natural prevalence on his test block. Then, on the same scale as
  cutoff 4 and C1, balanced accuracy and ROC AUC on the even chunks with C1's positives and negatives. Each
  aligned word position is scored at the token that ends at that word boundary, with its own chunk as context,
  using the rule exactly as output (weights, intercept and threshold).
- Report: how many features fall below Singh's floors (a separate category, neither explained nor
  unexplained); how many survivors, survivors after composition, and labeled features clear 0.60 and 0.80
  balanced accuracy; the number of literals per rule; and each rule's share of weight on offsets > 0. For these
  autoregressive models, those literals are correlates of firing, not inputs to it (Singh 2026, footnote 1).
- C3 removes nothing. A rule like "*as* right after *such*" fits exactly but may not be a concept. Whether such
  a rule counts as a word gets decided in F, with the actual rules in hand.

### D. Stronger labeler
Runs on the survivors after composition, plus a random 100 labeled features as a check.
- Model: the strongest open model that fits in 4-bit on Kaggle's 2×T4 (first choice Qwen3-30B-A3B,
  then Qwen3-32B). Thinking is allowed.
- Same prompts in spirit, still the best of 3 tries, still the 0.60 bar. But each description is scored
  on at least 40 held-out positives and 40 random negatives, which fixes the noise in cutoff 4.
- The wrong-label control must land between 0.45 and 0.55, or the run doesn't count.
- At least 90% of the 100 check features must stay labeled, or the labeler is judged broken.
- Features still at or below 0.60 are the **final candidates**.

### E. Shared vs unshared
- Sample 500 features per model that are usable and repeat, but match (r >= 0.5) at most 1 other model.
- Label them with the identical stage-2 pipeline (Qwen3-8B, same prompts and scoring), and run the
  same causal step.
- Question: once firing density is held fixed, does being shared change how often a feature is unlabeled,
  in either direction?
- Test: Cochran–Mantel–Haenszel stratified by model × firing-density quartile (quartiles of the held-out
  firing rate, computed within each model on the pooled shared + unshared sample), two-sided, α = 0.05.
  Report the pooled odds ratio (shared vs unshared, odds of unlabeled) with a 95% CI, plus rates per model
  and per quartile. Also report the model-only CMH, the analysis as first written.
- Reading: OR > 1 means shared features are harder to describe, as nameless concepts in a shared vocabulary
  would predict. OR < 1 means the shared vocabulary is the describable core and the hard features are
  model-specific. A null means labeling failures don't depend on sharing. Reported either way.
- Corrected Thu 2026-12-24, 5 pm Central, before any E data existed. The first version (in the 4:43 pm
  repo commit) was one-sided, betting that shared features are unlabeled more often, and stratified by model
  only. Prior work found after it was written points the other way, and sharing tracks firing density
  (`claude/LITERATURE.md`, Novelty check). So the one-sided version would have reported the likeliest
  outcome as a plain null.

### F. Hand reading
Every final candidate is read by chud and Claude: top examples, held-out examples, the words they're
most often confused with, and the tokens it pushes toward (`promotes`). Nothing gets a name before that.

---

## Amendment 2, fixed Thu 2026-12-24 evening, before any data from C, D or E

The commit that adds this (repo `lexical-gaps`, PR #3) is the record of the time. Cutoffs 1–5 and steps A and B
are unchanged. Where this amendment conflicts with the addendum above, this amendment holds. Each change comes
from a pass over what the question needs: a feature counts as nameless only if it is real (cutoffs 1–3 and 5,
B1), no human-terms route describes it (C1, C3, D), and two readers can't name it (F).

### G1. One bar for every describing route: the two-bar rule
- Problem: C1 as written scored against random negatives only. Cutoff 1 caps density at 5%, so every feature
  is a strict subset of any category more common than that. A survivor that stays within one part of speech is
  "explained" by that single literal (for nouns, TPR ≈ 1 and FPR ≈ the noun share, about 0.85–0.9 balanced
  accuracy). Such a formula names a superset, not the feature.
- Rule: a route describes a feature only if its description scores > 0.60 balanced accuracy against **both**
  (a) random non-firing positions (the registered bar) and (b) **POS-matched** non-firing positions: drawn to
  match the positives' distribution of coarse spaCy POS on the marked word, same count as the positives, same
  chunk parity. If a POS has too few non-firing positions, all of them are used and the shortfall is reported.
- Applies to C1, C3 and D. Each bar alone is also reported, and C1's result under the addendum's rule
  (random negatives only) is reported as the version first written.

### G2. C1
- Beam search on odd chunks maximizes the smaller of the two balanced accuracies. Scored on even chunks.
- Explained = passes the two-bar rule on even chunks. Explained survivors drop out. The 200-feature labeled
  reference run is scored the same way.

### G3. C2 is cut
Its literals are other features, not words, so it can't show a feature is describable in human terms, and it
removed nothing. It will not be run.

### G4. C3 removes features
- A short token rule is a description in human terms ("the word before *of*"), so leaving it to F would turn
  a mechanical test into a judgment call.
- Order: survivors → C1 removes → C3 removes → D.
- A survivor left after C1 is explained by C3 if its primary (τ = 0) rule passes the two-bar rule on the even
  chunks, scored as the addendum says. Rules that use offsets > 0 count: they describe where the feature fires,
  even though they are correlates, not inputs. Their share is reported.
- Features below Singh's floors can't be scored. They are not removed, go on to D, and are counted separately.
- τ = 0.15 stays secondary and descriptive. Singh's own F1, TPR and FPR are still reported.

### G5. D
- Positives: 40 held-out (even-chunk) firing positions spread evenly over the sorted activation range, as in
  stage 2. If a feature has fewer than 40, all are used and the number is reported.
- Negatives: 40 random and 40 POS-matched non-firing positions, even chunks.
- Labeled = the best of 3 descriptions passes the two-bar rule. Features not labeled are the **final
  candidates**.
- Secondary, reported alongside: the same with positives drawn from the top half of activations only.
- Validity checks use the registered bar alone (random negatives), because that is the rule the check features
  were labeled by: the wrong-label control must land between 0.45 and 0.55, and at least 90% of 100 check
  features must stay labeled. The check features are drawn at random from those with a stage-2 best `bal` ≥ 0.70,
  so that stage-2 lucky passes don't fail the check.

### G6. E
- Unlabeled means the stage-2 rule (best `bal` ≤ 0.60, random negatives), whatever cutoff 5 says. E compares
  labelability by the 8B pipeline. It does not measure namelessness.
- Added secondary: CMH stratified by model × firing-density quartile × single-word (B2's definition).
- Reported per group: how many sampled features labeling skipped (fewer than 6 odd-chunk or 5 even-chunk
  firings), and strata that drop out of the CMH.

### G7. F
- Each final candidate gets one verdict: junk, describable after all, or nameless.
- chud and Claude record verdicts separately before discussing them. A feature counts as nameless only if
  both mark it nameless. Disagreements are reported.

### G8. Headline estimand
- Population: the 13,872 shared features (cutoffs 1–3) in these four models. Sample: the 2,000 drawn in
  s2-full, 500 at random per model.
- Reported: the share that end as final candidates, and the share marked nameless in F. Per model with Wilson
  95% CIs. Pooled weighted by each model's number of shared features, with a 95% CI from a stratified bootstrap
  (10,000 resamples within model).

### G9. Scope of the claim
"Nameless" here means no automatic route described the feature and two readers couldn't name it. Nothing in
this study tests every human language or speaker. The human test (ROADMAP task 7) would, and it is outside this
registration.
