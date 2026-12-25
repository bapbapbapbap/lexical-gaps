# lexical-gaps

Do language models share a vocabulary of their own, and does part of it have no English translation?

In linguistics, a *lexical gap* is a concept that one language has a word for and another doesn't. This project treats
an LLM as its own language. It builds a dictionary of the units that separately trained models share, then asks which
entries can't be put into English. Interpretability pipelines usually throw these out as features with no clean label.
Here they're the object of study.

**Status (Dec 24, 2026): in progress. Nothing about untranslatable concepts has been found or ruled out yet.**

Hewitt, Geirhos & Kim (2025) argued that some concepts are machine-only. As far as a literature check in Dec 2026
found, nobody has counted them. The study reports three things: (1) the share of the shared vocabulary that no
automatic route (composed linguistic categories, short token rules, a stronger labeler) can describe, with Wilson
CIs; (2) whether being shared across models changes how describable a feature is (test E); (3) any candidates
that two readers still can't name. "Nameless" means exactly that: no automatic route and two readers. Nothing
here tests every human language or speaker.

## What is and isn't preregistered

- Cutoffs 1–5 in [`CRITERIA.md`](CRITERIA.md) were fixed on Dec 23, 2026, before any data. They were recorded in a
  private project, not timestamped publicly.
- Stages 1 and 2 (cutoffs 1–5 on a sample) have already run. Results are below.
- The addendum in `CRITERIA.md` (tests A–F: sanity checks, a composition test, a stronger labeler, and shared vs unshared
  features) was fixed on Dec 24, 2026 at 3 pm Central, before any of those tests ran. Test E was corrected at
  5 pm the same day, still before any E data, from a one-sided test stratified by model to a two-sided test
  stratified by model and firing density. The reason is in `CRITERIA.md`, and the first version is in this
  repository's first commit.
- C3, a token-pattern version of the composition test that uses the method and released code of Singh (2026), was
  added after 5 pm the same day, before any part of C had run.
- Amendment 2 in `CRITERIA.md` was fixed the evening of Dec 24, before any data from C, D or E. It sets one
  bar for every describing route (balanced accuracy > 0.60 against both random and part-of-speech-matched
  negatives), cuts C2, makes C3 remove features, specifies the stronger labeler and the hand reading, adds a
  lexicality stratum to E, and fixes the headline estimand. The reason for each change is given there.
- [`PREREG.md`](PREREG.md) (OSF Preregistration template, added in PR #4 on Dec 24, 2026, before any data from C,
  D, E or F; registered on OSF as [osf.io/msw79](https://osf.io/msw79) the same evening) is the binding plan; where it and `CRITERIA.md` disagree, it holds. It makes E co-primary, blinds the
  hand reading with decoys, and fixes the deviation rules.
- This repository's first commit is the first outside record of that plan. Git commit dates can be set by hand, so it
  isn't proof on its own.

## Method

- Four base models from different labs, with different tokenizers: Pythia-1.4B, OLMo-2-1B, Qwen2.5-1.5B, SmolLM2-1.7B.
- TopK sparse autoencoders at about 60% depth: 16,384 features, k = 40, three seeds per model, with the first principal
  component removed before training (Delisle & Tan 2026).
- Five cutoffs: a feature must be **usable** (fires often enough, but not too often), **repeat** across seeds, be
  **shared** with at least 2 of the 3 other models (activation correlation at word positions where all four tokenizers
  agree, with misaligned text as the null), be **unlabeled** (an automatic labeler can't describe it), and be **causal**
  (removing it changes next-token predictions more than removing random directions).
- Held-out text: English web text from FineWeb. 1,464,918 aligned word positions.

## Results so far

### Stage 1: the shared vocabulary

| Model | Usable | Repeats in all 3 seeds | Shared with 2+ other models | Same test, scrambled text |
|---|---|---|---|---|
| Pythia-1.4B | 11,601 | 5,414 | 3,857 | 0 |
| OLMo-2-1B | 11,833 | 5,058 | 3,798 | 0 |
| Qwen2.5-1.5B | 11,136 | 3,781 | 3,218 | 0 |
| SmolLM2-1.7B | 9,709 | 3,956 | 2,999 | 0 |
| **Total** | **44,279** | **18,209** | **13,872** | **0** |

- 76% of repeating features are shared with at least 2 other models, and 58% with all 3. That's about 5,800
  cross-model groups.
- Median best cross-model match among repeating features: 0.69, against 0.05 on scrambled text.
- The cross-model matching follows Lan et al. 2024. What's added here is four labs with four tokenizers, plus the
  seed-repeat filter.

### Stage 2: labeling and causal tests (a random 500 shared features per model)

Labeler: Qwen3-8B, best of 3 descriptions, each scored by balanced accuracy against random positions.
The wrong-label control scored 0.49, right at chance.

| Model | Unlabeled (≤ 0.60) | Causal | Both |
|---|---|---|---|
| Pythia | 223 | 446 | 207 |
| OLMo | 195 | 439 | 170 |
| Qwen | 245 | 356 | 182 |
| SmolLM | 226 | 413 | 188 |
| **Total** | **889** | **1,654** | **747** |

The 747 are candidates, not findings. The main reasons:

1. **The residue may be compositional.** Earlier work on BERT-family models (Sajjad et al., NAACL 2022) found 28–56% of
   latent concepts unaligned with human categories, mostly combinations of several of them. Our 44% falls in that range.
   Test C checks this.
2. **The labeler is weak.** An 8B model describes features badly, and each description is scored on only about 20
   examples. Test D reruns the leftovers with a stronger model and more examples.
3. **The causal cutoff barely filters.** 84% of unlabeled and 82% of labeled features pass it.
4. **No comparison group yet.** Test E asks whether shared features are harder to describe than unshared ones. That's
   the result that would tie "untranslatable" to the shared language rather than to the labeler.

## Weak points

- The four models learned from overlapping web text, so "shared" isn't fully independent.
- One layer per model, English text only.
- The labeling cutoff is noisy and undercounts leftovers (a useless description beats 0.60 by luck about 35% of the
  time over three tries).

## Files

| File | What |
|---|---|
| `PREREG.md` | The binding plan (OSF Preregistration template) |
| `CRITERIA.md` | Cutoffs 1–5, the Dec 24 addendum (tests A–F) and Amendment 2 |
| `stage1c.py` | Dictionaries and cross-model matching, as run on Kaggle (2×T4) |
| `stage2.py` | Labeling and causal tests. As saved, `TINY = True`. The full run used `TINY = False` (500 features per model). |

The scripts are Kaggle notebooks: each writes a worker script and runs one per GPU. `stage2.py` reads stage 1's outputs
(`features.csv`, `codes_*`, `sae_*`, `eval.json`) as a Kaggle input. Paths in `CRITERIA.md` that start with `claude/`
refer to the project notes this repo was made from.

## License

Code: MIT ([`LICENSE`](LICENSE)). Text and documentation: CC BY 4.0 ([`LICENSE-docs.md`](LICENSE-docs.md)).
