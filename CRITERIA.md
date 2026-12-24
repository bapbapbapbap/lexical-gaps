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
