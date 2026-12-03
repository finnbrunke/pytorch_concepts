# Temporal Concept Memory Reasoner (CMR-TS)

This document describes the temporal extension of the Concept Memory Reasoner
(CMR) in this fork of `pytorch_concepts`: what is implemented, how the parts fit
together, how to run it, and what we have learned so far. It is kept up to date
with the code; the [changelog](#changelog) at the end lists every change.

- **Branch:** `cmr` of `finnbrunke/pytorch_concepts` (push access to the
  `upstream` and `daviddebot` remotes is disabled on purpose).
- **Base:** David Debot's CMR branch (static CMR: `cmr.py`,
  `low/predictors/rule.py`, examples 09 and 11). Everything below is built on
  top of it, without changing its code.

## Contents

1. [The idea](#1-the-idea)
2. [Quick start](#2-quick-start)
3. [Data](#3-data)
4. [Signal temporal logic semantics](#4-signal-temporal-logic-semantics)
5. [The model](#5-the-model)
6. [Rule decoders](#6-rule-decoders)
7. [Rules of any structure: grammar, embedding, policy, REINFORCE](#7-rules-of-any-structure)
8. [Simplification](#8-simplification)
9. [Training](#9-training)
10. [Interpretability metrics and interventions](#10-interpretability-metrics-and-interventions)
11. [Monitoring and plots](#11-monitoring-and-plots)
12. [Examples](#12-examples)
13. [Cluster runs](#13-cluster-runs)
14. [Tests](#14-tests)
15. [Results so far](#15-results-so-far)
16. [Limitations and next steps](#16-limitations-and-next-steps)
17. [File map](#17-file-map)
18. [Changelog](#changelog)

---

## 1. The idea

CMR predicts concepts and then decides each task with a rule chosen from a
learned rule memory, so every prediction comes with the rule that made it. The
temporal version applies this to time series:

```
inputs (B, T, F) ──encoder──► latent (B, T, L) ──concept head──► concepts (B, T, C)
                                   │                                   │
                                   └─pool over time──► rule selector   │
                                                       (B, tasks, R)   │
                                                            │          ▼
                                                            └──► rule decoder: robustness of
                                                                 each rule's STL formula on the
                                                                 concept traces → task (B, tasks)
```

- **Concepts are per time step** (e.g. "ventricular beat now").
- **Rules are Signal Temporal Logic (STL) formulas** over the concept traces
  (e.g. `G(normal_beat → F[27,135] normal_beat)`), evaluated at `t = 0`.
- **Rule selection is global**: one distribution over the `R` rules per task
  and sequence.
- The task probability is `Σ_r selection_r · sigmoid(scale · robustness_r)`.

Three generations of rule decoders exist (Section 6): fixed rules, a learned
bank of one-clause templates (SNF), and rules of any structure decoded from
learned embeddings (Section 7).

## 2. Quick start

```bash
conda activate cmr_ts                     # or: pip install -e ".[data,tracking,tests]"
python -m examples.high_level.12_cmr_ts_training               # predator-prey, SNF rules
python -m examples.high_level.13_mit_bih_cmr_ts_training       # MIT-BIH (downloads records)
python -m examples.high_level.14_cmr_ts_interpretability       # all interpretability metrics
python -m examples.high_level.15_cmr_ts_policy_rules           # rules of any structure
python -m pytest tests -q --ignore=tests/nn/modules/mid/inference
```

On the local Mac setup the environment runs under Rosetta; run scripts with
`PYTHONPATH=. conda run --no-capture-output -n cmr_ts python -m ...`.

New optional dependencies (`pyproject.toml`): `wfdb` in the `data` extra
(MIT-BIH), and a `tracking` extra with `matplotlib` and `wandb`.

## 3. Data

### Temporal concept datasets

`torch_concepts/data/base/temporal_dataset.py` adds
`TemporalConceptDataset` and `TemporalConceptDatasetWithRules` (a dataset with
an STL rulebook). Batches from their `collate` look like

```python
batch["inputs"]["x"]            # (B, T, F) input features
batch["temporal_concepts"]      # (B, T, C) true concept traces
batch["robustness"]             # (B, tasks) robustness of each task's rule; label = robustness >= 0
```

A rulebook entry is a dict:

```python
{"name": ..., "task": ..., "kind": "always_implies_eventually",
 "antecedent": {"concept": "a", "threshold": 0.5},
 "consequent": {"concept": "b", "threshold": 0.5}, "interval": [start, end]}
```

with kinds `always_implies_eventually` (`G(A → F[a,b] B)`),
`eventually_and_eventually` (`F(A ∧ F[a,b] B)`) and `always_not` (`G ¬A`).
`mit_bih.evaluate_rule` gives their exact robustness.

### Predator-prey (synthetic)

`torch_concepts/data/datasets/predator_prey.py`: Lotka-Volterra trajectories
(2 input features), 4 continuous concepts (`bounty`, `depletion`,
`predator_bloom`, `system_crash`) and 3 tasks, one per template:

| Task | Rule |
|---|---|
| `prey_recovery` | `G(depletion → F[a,b] bounty)` |
| `predator_crash` | `F(predator_bloom ∧ F[a,b] system_crash)` |
| `system_stability` | `G ¬system_crash` |

The examples use 200 sequences of `T = 40` steps (120/40/40 split).
`prey_recovery` is almost always positive (degenerate: about 92% majority
class), so its scores are not informative. The labels use slightly different
window semantics than our decoders, so the rulebook is not an exact reference.

### MIT-BIH Arrhythmia

`torch_concepts/data/datasets/mit_bih.py`: 4 s windows of one ECG channel,
downsampled 4× (90 Hz, `T = 360`), downloaded from PhysioNet with `wfdb`.

- **Concepts (binary, per step):** `normal_beat` and `ventricular_beat`
  (0.1 s pulses at annotated beats), `tachycardia` (≥ 100 bpm) and
  `bradycardia` (< 60 bpm), the latter two from a running median of RR intervals
  over the whole record. Paced records are excluded (AAMI convention).
- **Tasks:**

| Task | Rule |
|---|---|
| `ventricular_arrhythmia` | `F(ventricular_beat ∧ F[0.2 s, 2.0 s] ventricular_beat)` |
| `sustained_normal_rhythm` | `G(normal_beat → F[0.3 s, 1.5 s] normal_beat)` |
| `rhythm_stability` | `G ¬bradycardia` |

- **Splits:** a patient-wise record split, with the record lists in example 13
  (`TRAIN_RECORDS`, `TEST_RECORDS`). The examples use 2048 training windows,
  512 validation windows and 512–1024 test windows.
- **Pitfall:** beat concepts are rare per step, so plain per-step BCE learns
  "never". Use `--pos-weight` (Section 9).

## 4. Signal temporal logic semantics

All decoders share one discrete-time, bounded semantics (the same as the
dataset labels):

- atom `c > θ`: `ρ(t) = c_t − θ`; `c < θ`: `θ − c_t`;
- `∧` / `∨`: min / max of the children over their **common** steps;
- `F[a,b] φ`: `ρ(t) = max ρ_φ(t+a … t+b)` for every `t` whose window fits;
  `G` uses min;
- `F[a,∞] φ` / `G[a,∞] φ`: the window runs to the end of `φ`'s signal;
- the robustness of a rule is its signal at `t = 0`, and the rule is satisfied
  if `ρ ≥ 0`.

A consequence used by the simplifier: a subformula's signal has
`T − horizon(φ)` steps, and only unbounded windows read its tail.

**Smooth semantics.** For training, min/max are replaced by softmax-weighted
means (`operators.smooth_max`, inverse temperature `β`, default 10). The
result stays between the hard min and max, and every input gets a gradient.
`β = None` gives the exact semantics.

## 5. The model

`torch_concepts/nn/modules/high/models/cmrts.py`

- **`SequenceEncoder`**: `gru`, `lstm`, `transformer` or `mlp`; preserves time
  (`(B,T,F) → (B,T,L)`). GRU/LSTM can be bidirectional
  (`encoder_bidirectional=True`), which we use for whole-window
  classification.
- **`ConceptMemoryReasonerTS`**:
  - the concept head gives per-step concepts (sigmoid for binary, raw for
    continuous);
  - pooling (`mean`/`max`/`last`) then the rule selector gives
    `(B, tasks, R)`;
  - the rule decoder gives the tasks.
  - The rule decoder is configured with **exactly one** of `rule_specs`
    (fixed), `snf_config` (learned templates) or `rule_decoder` (any module,
    e.g. `PolicyRuleDecoder`).
  - `selection="soft"` mixes the rules. `"straight_through"` uses a hard
    Gumbel-softmax sample in training and the argmax in eval, so one rule
    explains each sample.
  - Returns `CMRTemporalOutput` (concepts, tasks, robustness, satisfaction,
    selection, `rule_draws` for the policy decoder).
- **`SequenceBlackBox`**: the same encoder with a direct task head, with no
  concepts. It is the reference for concept completeness.
- **`discrete_rules(model, concepts="argmax"|"sample", selection=...)`**:
  inside this context manager a model with an SNF bank computes exactly with
  one discrete rulebook. It is used for the "argmax" and "sample" evaluation
  modes.

## 6. Rule decoders

| Decoder | Rule language | What is learned | Where |
|---|---|---|---|
| `STLRuleDecoder` | the 3 templates, fixed | nothing (selection only) | `models/cmrts.py` |
| `SNFRuleDecoder` | one clause from the 3 templates | concepts, thresholds, interval, template | `rules/snf.py` |
| `PolicyRuleDecoder` | any formula of a grammar (∧, ∨, F, G, atoms) | one embedding per rule, decoded to a formula | `rules/reinforce.py` |

### SNF rule bank (`SNFConfig`, `SNFRuleDecoder`)

- **Rule form:** each rule is one clause over two predicates `A = c_a > θ_a`
  and `B = c_b > θ_b`.
- **Concepts:** chosen by softmax weights over concepts.
- **Interval:** `[start, end]` is learned through soft time gates (softness
  `time_temperature`, in steps).
- **Template:** chosen among `SNFConfig.templates`. With more than one
  template, the rule learns which one it is.
- **Discretization:** `discrete="straight_through"` uses hard Gumbel samples
  of concepts and templates in training, so the trained model is the discrete
  one.
- **Export:** `export_rules()` and `discrete_specs()` give rulebook dicts, and
  `format_rule` prints them.

Its limitation, and the reason for Section 7: it can only express what the
three templates can.

## 7. Rules of any structure

Package `torch_concepts/nn/modules/high/rules/`. The idea: represent each rule
by a point `z ∈ ℝᵈ`, decode `z` to a formula with a grammar-constrained
network, execute the formula exactly, and move `z` towards formulas with lower
task loss. Because "which formula" is a discrete choice, the update uses a
policy gradient (REINFORCE) instead of backpropagation through the formula.

```
formula.py      syntax tree + grammar (what can be written)
interpreter.py  robustness of any formula on (B,T,C) traces (exact or smooth)
sampler.py      random valid formulas (pretraining data, initialisation)
embedding.py    z = PCA of the robustness on reference traces (semantic embedding)
policy.py       GRU decoder p(formula | z), grammar-masked; pretraining
reinforce.py    rule memory of embeddings + REINFORCE loss
simplify.py     simplification and pruning (Section 8)
```

### 7.1 Formulas and grammar (`formula.py`)

- **Nodes** (frozen dataclasses, hashable): `Atom(concept, threshold, above)`,
  `And`, `Or`, `Eventually(child, start, end)`, `Always(...)`, with
  `end=None` meaning `∞`.
  - Positive normal form: negation only as the direction of an atom.
  - `Constant(value, horizon)` (true/false) only appears in simplified
    formulas.
- **Measures:** `horizon`, `depth`, `size`, `atoms`, and
  `format_formula(f, names)`, e.g. `G[0,inf] (a < 0.50 or F[1,3] b > 0.50)`.
- **`Grammar`:**
  - vocabulary: operators, time offsets from a `time_grid` (plus `∞` if
    `unbounded`), and atoms for every concept × threshold × direction;
  - formulas are written as prefix tokens;
  - `Grammar.for_traces(C, T, n_offsets)` builds a roughly geometric time
    grid up to `T − 1`.
- **`GrammarState`:**
  - keeps a stack of slots `("formula", depth, budget)`, `("start", ...)`
    and `("end", ..., start)`;
  - `allowed()` masks every token that could not be completed into a valid
    formula (depth limit, horizon budget, `start < end`), so **every sampled
    sequence is a valid formula that fits the traces**;
  - `encode` / `decode` convert between formulas and token indices, and masks
    are cached per slot.

### 7.2 Interpreter (`interpreter.py`)

`robustness(formulas, concepts (B,T,C), beta=None) → (B, F)`

- Implements Section 4 for any formula. Shared subtrees are evaluated once.
- Bounded windows use `unfold`.
- Unbounded windows use a reversed cumulative max (exact) or float64 suffix
  sums (smooth).
- Tested against the dataset evaluator and a brute-force recursive
  definition.

### 7.3 Sampler (`sampler.py`)

`FormulaSampler(grammar, leaf_probability)`:

- writes an atom at depth `d` with probability `p^(1/d)`, otherwise a uniform
  allowed operator;
- `sample_many(n, unique=True)`.

### 7.4 Semantic embedding (`embedding.py`)

`SemanticEmbedding(reference_traces, dim)` describes a formula by its
**robustness on N reference traces** (in the spirit of stl2vec):

- **Projection:** the vector is centred and projected on the top `dim`
  principal components (fitted with `fit(formulas)` on random formulas),
  scaled to unit variance.
- **Semantic by construction:** formulas that behave alike are close, whatever
  their syntax (`A ∧ B` and `B ∧ A` coincide).
- **Similarity:** `similarity(a, b)` is the cosine of the centred robustness
  vectors.
- **Reference traces:** `random_traces(n, T, C, "binary"|"continuous")` gives
  data-free reference traces. Example 15 uses true concept traces of the
  training set instead, so "behaving alike" is measured on the data.

### 7.5 Policy (`policy.py`)

`FormulaPolicy(grammar, embedding_dim, hidden_size=128, token_size=64)`:

- **Architecture:** a `GRUCell` whose initial state and every input see `z`.
  At each step the logits of disallowed tokens are masked.
- **Methods:**
  - `sample(z)` returns formulas, `log p(φ|z)` and the summed per-step
    entropy;
  - `greedy(z)` gives the most likely token at each step;
  - `log_prob(z, formulas)` scores given formulas (teacher forcing).
- **`pretrain_policy(policy, embedding, formulas, canonicalize=True)`:**
  teacher forcing on random formulas, with Gaussian noise (0.1) on `z`, so the
  neighbourhood of each embedding also decodes sensibly. With `canonicalize`,
  targets are the canonical form of each formula (Section 8), so equivalent
  spellings with identical embeddings do not compete as targets.
- **`reconstruction_quality`:** greedy decoding of held-out formulas, reported
  as
  - `exact`: the identical formula;
  - `canonical`: equivalent up to the exact rewrites;
  - `similarity`: the semantic similarity.

### 7.6 Rule memory and REINFORCE (`reinforce.py`)

**`PolicyRuleDecoder`** holds `rule_embeddings` of shape `(tasks, R, d)`,
initialised at the embeddings of random formulas.

- **Training mode:** each rule draws `K = n_samples` formulas from the policy.
  - Every formula is evaluated with smooth semantics, so the concepts and the
    selector still get ordinary gradients through the task loss.
  - The returned task probability is the mean over draws, and `RuleDraws`
    carries the per-draw probabilities, `log p`, entropy and simplified sizes.
- **Eval mode:** each rule is the policy's greedy formula, a fixed and
  readable rulebook.
- **Policy:** by default it is frozen (`train_policy=False`); only the
  embeddings move. Training it too collapsed early in toy runs.
- **`export_rules()`** returns the raw formula and its simplified text.

**`reinforce_loss(losses (B,tasks,K), selection (B,tasks,R), draws, entropy_weight, size_weight)`:**

1. **Credit per rule:** a rule's loss for draw `k` is the per-sample task loss
   weighted by how much each sample selects that rule (detached selection).
2. **Size cost:** `+ size_weight · size(simplify(φ))`, so between equally good
   draws the shorter rule wins.
3. **Leave-one-out baseline:** the mean of the other `K − 1` draws of the same
   rule (unbiased). Advantages are normalised by their standard deviation.
4. **Surrogate:** `mean(advantage · log p) − entropy_weight · mean(entropy)`.
   Minimising it raises the probability of better-than-baseline draws; the
   gradient flows to `z` (and to the policy if it is trainable).

`per_draw_task_loss(draws, targets)` gives the per-draw BCE.

## 8. Simplification

`simplify.py`. Learned formulas contain dead parts (e.g.
`depletion < 0.25 and depletion > 0.50`).

- **`simplify(f, "exact")`** keeps the robustness of every trace:
  - flatten, sort and dedupe `∧`/`∨` chains;
  - merge atoms on the same concept and direction (`c > .25 ∧ c > .5` becomes
    `c > .5`);
  - absorption, including dominated atoms (`c < .5 ∨ (c < .25 ∧ y)` becomes
    `c < .5`);
  - nested windows (`F[a,b] F[c,d] x` becomes `F[a+c, b+d] x`; the same with
    `∞`);
  - `F[0,0] x` becomes `x`;
  - shared windows (`G[I]x ∧ G[I]y` becomes `G[I](x ∧ y)`; for unbounded
    windows only with equal child horizons).
- **`simplify(f, "boolean")`** (default) keeps the satisfaction of every
  trace, and also:
  - turns contradictions into `false` (`c > a ∧ c < b` with `a > b`) and
    tautologies into `true` (`c > a ∨ c < b` with `a ≤ b`);
  - looks through windows that start now: `G[0,·]` in a conjunction and
    `F[0,·]` in a disjunction;
  - propagates the constants.
- **Horizon guard:** rewrites that change a subformula's horizon are only
  applied where no ancestor has an unbounded window (Section 4). Below such
  windows a `Constant` keeps the horizon of what it replaced. A test caught
  the bug this prevents: under `G[0,∞]`, `true ∧ B` → `B` would check `B` on
  more steps.
- **`prune(f, traces, tolerance=0)`:** greedily replaces subformulas by
  `true`/`false`/a child as long as satisfaction on the given traces does not
  change (or changes on at most `tolerance` of them). The result is equivalent
  **on those traces**, not in general.
- **`canonical(f, grammar)`:** the exact simplification, but only if the
  grammar can encode it (merged windows can leave the time grid). It is the
  pretraining target.
- **`simplified_size(f)`** is cached and used by the size penalty.

Why the simplifier is symbolic, not neural: it has to guarantee that the rule
a reader sees means what the model computes. A neural simplifier would need
exactly this checker anyway. The neural side instead shapes what the policy
writes (size penalty, canonical targets).

## 9. Training

`models/cmrts_learner.py`, `TemporalCMRLearner` (Lightning):

- **Loss:** task BCE + `concept_weight` × concept loss (BCE for binary, MSE for
  continuous concepts) + `policy_weight` × REINFORCE loss (only with
  `PolicyRuleDecoder`).
- **`concept_source`:**
  - `"predicted"`: joint training;
  - `"ground_truth"`: independent training, where rules learn from true
    concept traces and the concept head from its own loss.

  Validation and test always use predicted concepts.
- **`concept_pos_weight`:** up-weights the positive steps of rare binary
  concepts; `concept_pos_weight(loader)` computes `(1−p)/p`, capped at 50.
- **Policy terms:** `entropy_weight` (0.01) and `size_weight` (0; example 15
  uses 0.01).
- **Logging:**
  - `{stage}/loss`, `task_loss`, `concept_loss`;
  - per task: acc, F1, AUROC and majority-class accuracy;
  - with the policy decoder also `policy_loss`, `rule_entropy` and
    `rule_size`.
  - `learner.test_metrics` holds the test numbers.

## 10. Interpretability metrics and interventions

**Metrics:** `models/cmrts_evaluation.py`

- **`concept_completeness`:** CMR vs. `SequenceBlackBox`, as the ratio and in
  the normalised form of Yeh et al. (2020).
- **`rule_language_completeness`:** decodes tasks from **true** concepts, so
  only the rule language and the learned rules limit the score. The reference
  is the dataset rulebook or a perfect score.
- **`rule_fidelity`:** do the exported discrete rules compute what the soft
  model computes? Reported as agreement, for the soft selection and for the
  top rule.
- **`concept_scores`:** per-step AUROC/F1 plus event-level precision, recall
  and F1 (`event_scores`, runs of active steps with a tolerance). Continuous
  concepts get MSE and R².
- **`rule_compactness`:** concept and template entropy, duplicate rules,
  selection entropy, rules used.

**Interventions:** `models/cmrts_interventions.py`, through the library's
`intervention` on `model.concept_head`.

- **Concept interventions:**
  - `intervene_on_concepts` corrects whole traces, concepts per step (any
    library policy), or `(time, concept)` cells (`TimeMaskedIntervention`);
  - `concept_intervention_curve` plots the score against the number of
    corrected concepts;
  - `time_intervention_curve` plots it against the fraction of corrected
    steps (random or most uncertain first);
  - `single_concept_effects` gives the gain from correcting one concept.
- **Rule interventions:** `force_rule`, `remove_rule`, `edit_rule` (replace a
  learned SNF rule with an expert rule) and `rule_intervention_scores`
  (`gain > 0` means a single rule beats the learned mixture).

**`models/cmrts_report.py`:** `interpretability_report(model, loader, rule_mode)`
runs everything, in one of three rule modes:

- `"soft"`: the trained model as is;
- `"argmax"`: the single discrete rulebook a reader sees;
- `"sample"`: rulebooks drawn from the fuzzy concept and selection
  distributions, averaged, with standard deviations.

`average_reports` and `flatten_report` are helpers for collecting results.

**Caveat:** the argmax/sample modes, rule fidelity, compactness and rule
editing assume an SNF bank. With `PolicyRuleDecoder` only the soft mode and
the concept metrics apply so far.

## 11. Monitoring and plots

`torch_concepts/nn/modules/callbacks.py` and `rules/plotting.py` (Agg
canvas, safe inside training loops).

**`TemporalCMRMonitor(every_n_epochs)`** logs these scalars:

- `rules/robustness_scale`;
- per SNF rule: start, end and mean selection.

It also produces these figures:

| Figure key | Shows |
|---|---|
| `plots/concept_traces` | input signal, predicted vs. true concepts and task probabilities for fixed validation sequences |
| `plots/concept_traces_rare` | the same for one minority-label sequence per task (e.g. a window *with* an arrhythmia) |
| `plots/rule_bank` | SNF bank: concept weights and intervals per rule; opacity = selection |
| `plots/rule_history` | how each rule's interval moved over training (end of fit) |
| `plots/intervention_curves_{mode}` | from `TemporalInterpretabilityReport`: task score vs. corrected concepts / time steps |

**Where figures go:**

- to W&B (`log_image`) or TensorBoard when that logger is used;
- otherwise as PNG files under `<log_dir>/plots/`.

**`TemporalInterpretabilityReport(rule_modes=...)`** runs the report after
`trainer.test`. It logs `interp/{mode}/...` scalars, and its result is in
`callback.report`.

## 12. Examples

| Example | What it does | Output |
|---|---|---|
| `12_cmr_ts_training.py` | predator-prey, SNF rules, monitor; `--wandb`, `--offline`, `--plot-every` | CSV/W&B logs, figures |
| `13_mit_bih_cmr_ts_training.py` | MIT-BIH, SNF rules; window counts as flags | same |
| `14_cmr_ts_interpretability.py` | SNF CMR + black box, full report in soft/argmax/sample modes. Flags: `--dataset`, `--discrete soft\|straight_through`, `--concept-source`, `--all-templates`, `--bidirectional`, `--latent-size`, `--pos-weight`, `--seed`, `--run-name`, `--log-dir` | `report.json` in the run's log dir |
| `15_cmr_ts_policy_rules.py` | rules of any structure: grammar, embedding on true training traces, policy pretraining, REINFORCE CMR. Prints raw → simplified → pruned rules. Flags: `--max-depth`, `--time-offsets`, `--n-formulas`, `--n-reference`, `--embedding-dim`, `--pretrain-epochs`, `--n-samples`, `--entropy-weight`, `--size-weight` (0.01), `--raw-targets`, `--concept-source` (default `ground_truth`), plus the dataset/logging flags of example 14 | `policy_report.json` (config, pretraining quality, test metrics, rules and sizes) |

Example 15 defaults:

- **Grammar:** depth ≤ 4, 8 time offsets; thresholds `(0.5,)` for binary and
  `(0.25, 0.5, 0.75)` for continuous concepts.
- **Pretraining:** 4000 formulas over 30 epochs, `d = 16`.
- **Training:** `K = 8` draws, 2 rules per task, 30 epochs.

## 13. Cluster runs

`cluster/` (ETH Euler `module load` lines; adjust elsewhere). See
`cluster/README.md`.

```bash
bash cluster/setup_env.sh                 # venv + install + MIT-BIH download (once)
sbatch cluster/check_gpu.sbatch           # smoke test
sbatch cluster/sweep.sbatch               # example 14: 48 tasks
sbatch cluster/policy_sweep.sbatch        # example 15: 36 tasks
python cluster/collect.py "$SCRATCH/cmr_runs" [--csv out.csv]
```

- **`sweep.sbatch`:** dataset × {soft, straight_through} ×
  {predicted, ground_truth} × {one, all templates} × 3 seeds.
- **`policy_sweep.sbatch`:** dataset × pretraining targets {canonical, raw} ×
  size penalty {0, 0.01, 0.03} × 3 seeds.
- **Settings:** `PP_EPOCHS` (60), `MIT_EPOCHS` (30), `WANDB=1`, and the paths
  in `cluster/env.sh` (`CMR_ENV`, `CMR_DATA`, `CMR_LOGS`).
- **`collect.py`:** averages `report.json` and `policy_report.json` over seeds
  (grouping run names without `_s<seed>`) and prints one table per kind.

## 14. Tests

```bash
python -m pytest tests -q --ignore=tests/nn/modules/mid/inference   # pyro/pgmpy not installed locally
python -m pytest tests/nn/modules/high/rules -q                     # rule package only
```

| Test file | Covers |
|---|---|
| `tests/data/datasets/test_mit_bih.py` | concepts, labels, rule evaluation |
| `tests/nn/modules/high/models/test_cmrts_*.py` | model, learner, discrete rules, evaluation, interventions, report |
| `tests/nn/modules/high/rules/test_snf*.py`, `test_operators.py` | SNF bank, templates, smooth operators |
| `test_formula.py` | grammar masks, encode/decode round trip, horizon/depth limits |
| `test_interpreter.py` | matches `evaluate_rule` and a brute-force definition; smooth → exact |
| `test_policy.py` | embedding semantics, log-prob consistency, pretraining, REINFORCE sign/credit/size penalty, a hidden rule is learned, Lightning integration |
| `test_simplify.py` | exact mode keeps robustness and boolean mode keeps satisfaction on 300 random formulas; idempotence; each rewrite; horizon guard; pruning; canonical forms |

State at the last update: 2182 passed, 16 skipped.

## 15. Results so far

All single runs unless stated, so treat them as indications; the cluster
sweeps are meant to give means over seeds.

**Fixed and SNF rules (examples 12–14):**

- Predator-prey with SNF rules reaches AUROC ≈ 0.95 (`predator_crash`) and
  ≈ 0.98 (`system_stability`).
- On MIT-BIH, the discrete readings of the SNF model are not uniformly worse
  than the soft model:
  - in one run argmax beat soft (0.656 vs. 0.593);
  - in another, soft (0.596) beat argmax (0.529) and sample (0.505).

  This is why straight-through training was added.

**Rules of any structure (example 15, predator-prey, 30 epochs, seed 7):**

| Setup | Reconstruction (canonical / similarity) | Total simplified size, 6 rules | AUROC `predator_crash` / `system_stability` |
|---|---|---|---|
| raw targets, no size penalty | 0.16 / 0.907 | 10 | 0.975 / 0.986 |
| canonical targets, no penalty | 0.14 / 0.914 | 25 | 0.990 / 1.000 |
| canonical, `size_weight 0.01` | 0.14 / 0.914 | 15 | 0.977 / 0.993 |

- With the same targets, the size penalty shortens the rules (25 → 15 nodes)
  at a small AUROC cost.
- Canonical targets lower the pretraining NLL (5.5 → 4.0) but do not improve
  reconstruction: most remaining ambiguity is semantic near-equivalence that
  no rewrite catches.
- Run-to-run variation is as large as these effects.

**Toy recovery (hidden rule `G(a → F[1,5] b)`, T = 40):**

- With one rule, 2 of 3 seeds reach 0.94 accuracy with `G(a < 0.5 ∨ b > 0.5)`,
  i.e. the rule without its time window.
- Two rules mixed 50/50 plateau around 0.70–0.76.

## 16. Limitations and next steps

**Limitations:**

- Exact reconstruction after pretraining is low (≈ 0.1–0.25). The policy
  writes formulas that behave alike, but often not the same formula.
- Plain REINFORCE gives every token of a draw the same credit and is noisy.
  The toy runs miss time windows.
- MIT-BIH with the policy decoder is only smoke-tested locally. Fitting the
  embedding and pretraining at `T = 360` takes minutes; run it on the cluster.
- The interpretability report's discrete modes and rule edits do not support
  `PolicyRuleDecoder` yet.
- `prey_recovery` labels are degenerate.

**Next steps:**

- **Variance reduction:** a risk-seeking reward (train on the best draws), or
  REBAR/RELAX control variates using the smooth robustness as a surrogate.
- **Clinician constraints** on rules, checked on formulas (e.g. allowed
  concepts and intervals), possibly through masks in the grammar.
- **Baselines:** symbolic regression / genetic programming (e.g. via
  SymTorch/PySR).
- **Report support:** extend the interpretability report to policy rules
  (fidelity of greedy vs. sampled formulas, rule interventions).

## 17. File map

```
torch_concepts/data/base/temporal_dataset.py        temporal datasets + collate
torch_concepts/data/datasets/predator_prey.py       synthetic data, 4 concepts, 3 tasks
torch_concepts/data/datasets/mit_bih.py             ECG windows, beat/rate concepts, rulebook, evaluate_rule
torch_concepts/nn/modules/high/models/cmrts.py      encoder, ConceptMemoryReasonerTS, STLRuleDecoder, SequenceBlackBox, discrete_rules
torch_concepts/nn/modules/high/models/cmrts_learner.py      TemporalCMRLearner, concept_pos_weight
torch_concepts/nn/modules/high/models/cmrts_evaluation.py   completeness, fidelity, concept scores, compactness
torch_concepts/nn/modules/high/models/cmrts_interventions.py concept and rule interventions, curves
torch_concepts/nn/modules/high/models/cmrts_report.py       interpretability_report
torch_concepts/nn/modules/callbacks.py              TemporalCMRMonitor, TemporalInterpretabilityReport (+ LossWeightWarmup)
torch_concepts/nn/modules/high/rules/operators.py   smooth min/max
torch_concepts/nn/modules/high/rules/snf.py         SNF rule bank, templates, format_rule
torch_concepts/nn/modules/high/rules/plotting.py    figures
torch_concepts/nn/modules/high/rules/formula.py     STL syntax tree, Grammar, GrammarState
torch_concepts/nn/modules/high/rules/interpreter.py robustness of any formula
torch_concepts/nn/modules/high/rules/sampler.py     FormulaSampler
torch_concepts/nn/modules/high/rules/embedding.py   SemanticEmbedding, random_traces
torch_concepts/nn/modules/high/rules/policy.py      FormulaPolicy, pretrain_policy, reconstruction_quality
torch_concepts/nn/modules/high/rules/reinforce.py   PolicyRuleDecoder, reinforce_loss, per_draw_task_loss
torch_concepts/nn/modules/high/rules/simplify.py    simplify, prune, canonical, simplified_size
examples/high_level/12–15_*.py                      examples (Section 12)
cluster/                                            Slurm scripts and result collection
```

Public names are exported from `torch_concepts.nn` and
`torch_concepts.nn.modules.high.rules`.

## Changelog

| Date | Commit | Change |
|---|---|---|
| 2026-11-17 | `515cf63` | Temporal CMR, temporal datasets (predator-prey, MIT-BIH), fixed STL rule decoder |
| 2026-11-25 | `55d2c5d` | Learned SNF rules, MIT-BIH label fixes, training monitor and figures |
| 2026-11-25 | `8526e42` | Interpretability metrics, interventions, report |
| 2026-11-25 | `859d448` | Multiple rule templates, straight-through training, concept positive weighting |
| 2026-11-25 | `6b21add` | Slurm sweep scripts |
| 2026-12-03 | `c845c92` | Rules of any structure: grammar, interpreter, sampler, semantic embedding, policy, REINFORCE |
| 2026-12-03 | `fe0313d` | Simplifier (exact/boolean) and data-driven pruning |
| 2026-12-03 | `067c03b` | Rule size penalty, canonical pretraining targets, contradictions through windows |
| 2026-12-03 | `ceb5105` | Policy sweep (`cluster/policy_sweep.sbatch`), `policy_report.json`, this README |
