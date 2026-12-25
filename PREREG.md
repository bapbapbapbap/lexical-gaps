# Preregistration: leftover features

OSF Preregistration template. Written Thu 2026-12-24, 6 pm Central, before any data from C, D, E or F. Where this
and `CRITERIA.md` disagree, this holds.

---

## 1. Study information

**Title.** Leftover features: how much of the vocabulary shared by four language models resists every description?

**Question.** Some SAE features are real (repeat across seeds, shared across separately trained models, causal) but
an automatic labeler can't describe them. How many still resist description after composed linguistic categories,
token rules, a strong labeler and two blinded readers? Hewitt, Geirhos & Kim (2025) argued machine-only concepts
exist; Ayonrinde & Jaburi (2025) defined Alien Concepts; we found no prior count.

**Aims (both primary).**
1. **Count (estimation).** Share of shared features that end as final candidates; share both readers mark nameless.
2. **H-E (test).** Among usable, repeating features, the odds of being unlabeled differ between shared and unshared
   features, stratified by model × firing-density quartile. H0: common OR = 1. Two-sided.

---

## 2. Design

**Study type.** Observational (trained models).

**Models.** Pythia-1.4B, OLMo-2-1B, Qwen2.5-1.5B, SmolLM2-1.7B (base). **Dictionaries.** TopK SAEs, 16,384
features, k = 40, 3 seeds per model, ~60% depth, first principal component removed. **Text.** Held-out English web
text, 1,464,918 word positions, split into odd and even chunks.

| Step | Does | Removes? | State |
|---|---|---|---|
| Cutoffs 1–3 | usable, repeats, shared | yes | done |
| Cutoffs 4–5 | unlabeled by Qwen3-8B; causal | yes | done |
| A | recompute survivors | — | |
| B | sanity checks | no | |
| C1 | composed linguistic categories | yes | |
| C3 | token rules (Singh 2026) | yes | |
| D | strong labeler | yes | |
| F | two blinded readers | verdicts | |
| E | unshared arm, labeled as in stage 2 | no | |

**Blinding.** Only F involves judgment; it is blinded with decoys (§5).

**Randomization.** Seed 0 for every draw: the 2,000 shared features (500 per model), E's 2,000 unshared, F's
decoys, shuffle and IDs.

---

## 3. Sampling

**Existing data.** Registration prior to analysis of the data. Stages 1–2 have run. Seen: stage-1 counts (13,872
shared); cross-model match (median 0.69 vs 0.05 scrambled); stage-2 totals on the 2,000 (889 unlabeled, 1,654
causal, 747 both; 749 strict); wrong-label control (0.49); a handful of descriptions; one scrambled match of 1.0.
Not seen: any C1, C3, D, E or F result, or any stage-2 breakdown by firing density. E's shared arm is the stage-2
labels (overall 44% seen); its unshared arm doesn't exist yet. Both arms use identical code in separate Kaggle runs.

**Sample size.** Aim 1: 500 per model, Wilson 95% half-width ≤ 4.4 points. Aim 2: 2,000 per arm, ~80% power for
OR 1.2 (or 0.83) at α = 0.05, normal approximation, before stratification and skips. Equal label noise in both arms
biases the OR toward 1. Sizes were set by compute (~7.5 GPU-h per labeling arm).

**Stopping rule.** Samples are fixed.

---

## 4. Variables

- **Usable:** fires on ≥ 40 held-out positions and < 5% of them.
- **Repeats:** decoder cosine ≥ 0.7 with a feature in both other seeds.
- **Shared:** activation correlation ≥ 0.5 with a feature in ≥ 2 of 3 other models, at word positions where all four
  tokenizers agree. **Unshared:** usable, repeats, matches ≤ 1.
- **Unlabeled (stage 2):** best of 3 Qwen3-8B descriptions ≤ 0.60 balanced accuracy against random non-firing
  positions.
- **Causal:** ablation KL ratio above the 95th percentile of random-direction ratios in its model.
- **Firing density:** held-out firing rate. **Single-word:** ≥ 80% of held-out firings on one lowercased word type.
- **Two-bar rule (C1, C3, D):** a route describes a feature only if it scores > 0.60 balanced accuracy on even chunks
  against both random and POS-matched non-firing positions (built as in CRITERIA G1).
- **Survivor:** passes cutoffs 1–5. **Survivor after composition:** not described by C1 or C3. **Final candidate:**
  not described by D either. **Nameless:** a final candidate both readers mark nameless.

---

## 5. Analysis

**C1.** Formulas of ≤ 3 literals (negation allowed) over spaCy POS, tag, dependency, entity, morphology, shape and
casing, sentence position, top-200 3-character prefixes and suffixes, and WordNet lexname, for the marked word and
the one before. Beam ≥ 20 on odd chunks, maximizing the smaller of the two balanced accuracies. Reference run on 200
random labeled features.

**C3.** Singh's code at commit `de30e4e`, defaults except `-t 0` (primary) and `-t 0.15 --band-exclude`
(secondary). Primary rule scored under the two-bar rule. Features below Singh's floors go on to D, counted separately.

**D.** Strongest open model in 4-bit on 2×T4 (Qwen3-30B-A3B, then Qwen3-32B), thinking allowed, best of 3.
Positives: 40 held-out, spread over the activation range. Negatives: 40 random, 40 POS-matched. Validity (random bar
only): wrong-label control within 0.45–0.55; ≥ 90% of 100 check features (stage-2 best ≥ 0.70) stay labeled.

**F.**
- *Decoys:* equal in number to candidates, minimum 20, maximum 200 (above 200 candidates, all are read against
  200 decoys). Drawn with seed 0, in order from (1) survivors after composition that D described, (2) survivors C1
  or C3 explained, (3) D's check features. Source recorded per decoy.
- *Materials:* top examples, held-out examples, promoted tokens. No description, score, model or feature index.
  Fresh IDs; the key is a separate file opened only after all verdicts.
- *Before F:* no one sees a candidate's examples, description or index. C and D results report counts only;
  materials are built by script from the Kaggle outputs.
- *Readers:* chud, and Claude in an incognito chat outside any project with only the materials file (model and
  version recorded). Each records junk / describable / nameless alone, before discussing. Disagreements reported.
- *Validity:* per reader, decoys marked nameless ≤ 20%, and candidates marked nameless more often than decoys
  (one-sided Fisher, α = 0.05). If either reader fails, the nameless share is reported as unreliable and the headline
  is the final-candidate share. No candidates: F doesn't run.

**Aim 1.** Per model: final-candidate and nameless shares, Wilson 95% CIs. Pooled: weighted by shared features per
model (3,857 / 3,798 / 3,218 / 2,999), stratified bootstrap 95% CI (10,000 resamples within model); a model with
zero events gets a weighted Wilson interval instead. Counts at every step, per model.

**Aim 2.** CMH, unlabeled × shared, stratified by model × density quartile (quartiles within model on the pooled
sample); two-sided α = 0.05; common OR with 95% CI; rates per model and quartile. Unlabeled = stage-2 rule,
whatever cutoff 5 says. H-E is the only hypothesis test.

| Result | Reading |
|---|---|
| Final candidates ≈ 0 | The shared vocabulary is describable at this scale; upper bound reported as a ceiling. |
| Candidates, few or none nameless | Residue is labeler failure or junk; share is a ceiling on machine-only concepts. |
| Some nameless, F valid | Candidates, not discoveries, within §6's scope. |
| E: OR > 1 | Shared features are harder to describe. |
| E: OR < 1 | The shared vocabulary is the describable core. |
| E: CI includes 1 | No dependence detected; OR within ~0.83–1.2 not ruled out. |

**Exclusions and missing data.** Features too sparse to label (< 6 odd- or < 5 even-chunk firings), counted per
group; features below Singh's floors, skipped by C3 only. Crashed runs are rerun with the same seeds; crash outputs
reported, not used.

**Deviations.** D failing validity: rerun once with the second model; if it fails again, survivors after
composition become final candidates, marked "not checked by a strong labeler." Anything that can't run as written
runs in its closest form, named in the write-up. Thresholds never change; a bad one is reported both ways.

**Exploratory (no significance claims).** Strict causal rule; B1, B2; each bar of the two-bar rule alone; C1 with
random negatives only; C3 at τ = 0.15, Singh's F1/TPR/FPR, literals per rule, weight on offsets > 0; D on top-half
positives; E by model only and by model × quartile × single-word; Breslow–Day; causal numbers for labeled features.

---

## 6. Scope, biases, materials

**Scope.** "Nameless" = no route here described it and two readers couldn't name it. Four 1–2B base models, one
layer each, English web text.

**Biases.** Toward fewer leftovers: cutoff 4's noise (about a third of undescribable features pass as labeled);
balanced scoring flatters vague descriptions. Toward more: the 8B labeler (D addresses it); whole-range positives
penalize clean-top, messy-tail features (D's top-half secondary). Overlapping training text makes "shared" not
independent. Both readers designed the study, one is a Claude model that helped write it, and both know roughly the
decoy share; decoys measure this bias, not remove it.

**Materials.** Code MIT; text and data CC BY 4.0. Attached: `CRITERIA.md`, `stage1c.py`, `stage2.py`,
this document. Repo `bapbapbapbap/lexical-gaps` and Kaggle runs `leftovers-s1c`, `leftovers-s2-full` are private
until the write-up, then public.

---

## Change history (Central)

| When | What | Before |
|---|---|---|
| Wed 12-23 | Cutoffs 1–5 | all data |
| Thu 12-24, 3 pm | Addendum A–F | A–F |
| 4:43 pm | Repo first commit | A–F |
| 5:03 pm, PR #1 | E two-sided, density-stratified | E |
| 5:10 pm, PR #2 | C3 added | C |
| 5:40 pm, PR #3 | Amendment 2: two-bar rule, C2 cut, C3 removes, D/E/F, estimand | C, D, E |
| PR #4 (this registration) | E co-primary; F blinded (decoys, fresh IDs, sealed key, counts-only results, incognito reader, validity rule); "words most often confused with" dropped from F (never defined); zero-count interval; deviation rules; exploratory list | C, D, E, F |
| Thu 12-24, before registering | `ROADMAP.md` dropped from attachments (internal work plan); no change to method | — |
