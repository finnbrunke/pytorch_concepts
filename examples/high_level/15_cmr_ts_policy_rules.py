"""Temporal CMR whose rules are embeddings decoded to STL formulas of any structure.

1. A grammar fixes the formula language (concepts, thresholds, time grid, depth).
2. Random formulas are embedded by their robustness on true concept traces
   of the training set (a semantic embedding).
3. A decoder (policy) is pretrained to write each formula from its embedding.
4. The CMR keeps ``n_rules`` embeddings per task; in training it draws
   formulas from the policy and REINFORCE moves the embeddings towards
   formulas with lower task loss. In eval mode each rule is the policy's
   greedy formula.

Run from the repository root:

    python -m examples.high_level.15_cmr_ts_policy_rules
    python -m examples.high_level.15_cmr_ts_policy_rules --dataset mit_bih
"""

import argparse
import importlib
import time

import torch
from pytorch_lightning import Trainer

from torch_concepts import seed_everything
from torch_concepts.nn import (
    ConceptMemoryReasonerTS,
    FormulaPolicy,
    FormulaSampler,
    Grammar,
    PolicyRuleDecoder,
    SemanticEmbedding,
    TemporalCMRLearner,
    concept_pos_weight,
    format_formula,
    format_rule,
    pretrain_policy,
)
from torch_concepts.nn.modules.high.rules import prune, reconstruction_quality, size

_shared = importlib.import_module("examples.high_level.12_cmr_ts_training")
_data = importlib.import_module("examples.high_level.14_cmr_ts_interpretability")


def reference_traces(loader, n: int) -> torch.Tensor:
    traces = []
    for batch in loader:
        traces.append(TemporalCMRLearner.unpack(batch)[1])
        if sum(len(t) for t in traces) >= n:
            break
    return torch.cat(traces)[:n]


def build_rule_decoder(args, annotations, task_names, length, train_loader):
    binary = all(annotations.concept(name).type == "binary" for name in annotations.labels)
    grammar = Grammar.for_traces(
        len(annotations.labels), length, n_offsets=args.time_offsets,
        thresholds=(0.5,) if binary else (0.25, 0.5, 0.75), max_depth=args.max_depth,
    )
    sampler = FormulaSampler(grammar, leaf_probability=0.3,
                             generator=torch.Generator().manual_seed(args.seed))
    formulas = sampler.sample_many(args.n_formulas)
    print(f"grammar: {grammar.vocab_size} tokens, time grid {grammar.time_grid}, "
          f"depth <= {grammar.max_depth}; {len(formulas)} pretraining formulas")

    start = time.time()
    embedding = SemanticEmbedding(reference_traces(train_loader, args.n_reference),
                                  dim=args.embedding_dim)
    embedding.fit(formulas[: max(args.embedding_dim, len(formulas) // 4)])
    policy = FormulaPolicy(grammar, args.embedding_dim)
    history = pretrain_policy(policy, embedding, formulas, epochs=args.pretrain_epochs,
                              canonicalize=not args.raw_targets)
    held_out = sampler.sample_many(200)
    quality = reconstruction_quality(policy, embedding, held_out)
    print(f"policy pretraining: NLL {history[0]:.2f} -> {history[-1]:.2f}; held-out "
          f"reconstruction exact {quality['exact']:.2f}, canonical {quality['canonical']:.2f}, "
          f"similarity {quality['similarity']:.3f} ({time.time() - start:.0f}s)")

    return PolicyRuleDecoder(
        annotations, task_names, args.n_rules, policy, embedding=embedding,
        sampler=sampler, n_samples=args.n_samples,
    )


def print_rules(model, rulebook, traces) -> None:
    """Greedy rules: as decoded, simplified (same satisfaction on every trace),
    and pruned on the training traces (same satisfaction on those traces)."""
    names = model.annotations.labels
    print("\nlearned rules (greedy decoding; raw -> simplified -> pruned on train traces):")
    for rule in model.rule_decoder.export_rules():
        pruned = prune(rule["formula"], traces)
        print(f"  {rule['task']} / rule {rule['rule']}")
        print(f"    raw        [{size(rule['formula']):>2}] {rule['raw_text']}")
        print(f"    simplified [{size(rule['simplified']):>2}] {rule['text']}")
        print(f"    pruned     [{size(pruned):>2}] {format_formula(pruned, names)}")
    if rulebook:
        print("\nreference rules:")
        for rule in rulebook:
            print(f"  {rule['task']:<24} {format_rule(rule)}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("predator_prey", "mit_bih"), default="predator_prey")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-rules", type=int, default=2)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--time-offsets", type=int, default=8, help="size of the interval grid")
    parser.add_argument("--n-formulas", type=int, default=4000, help="pretraining formulas")
    parser.add_argument("--n-reference", type=int, default=256, help="traces of the embedding")
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--n-samples", type=int, default=8, help="formulas drawn per rule")
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--size-weight", type=float, default=0.01,
                        help="REINFORCE cost per node of a simplified rule")
    parser.add_argument("--raw-targets", action="store_true",
                        help="pretrain on formulas as sampled, not in canonical form")
    parser.add_argument("--concept-source", choices=("predicted", "ground_truth"),
                        default="ground_truth")
    parser.add_argument("--latent-size", type=int, default=32)
    parser.add_argument("--pos-weight", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-dir", default="lightning_logs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--data-root", default="data/mitdb")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="cmr-ts")
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    data = _data.predator_prey_data if args.dataset == "predator_prey" else _data.mit_bih_data
    annotations, task_names, input_size, length, loaders, rulebook = data(args)

    model = ConceptMemoryReasonerTS(
        input_size=input_size, annotations=annotations, task_names=task_names,
        n_rules=args.n_rules, latent_size=args.latent_size, encoder_kind="gru",
        encoder_bidirectional=True,
        rule_decoder=build_rule_decoder(args, annotations, task_names, length, loaders[0]),
    )
    learner = TemporalCMRLearner(
        model, concept_source=args.concept_source, entropy_weight=args.entropy_weight,
        size_weight=args.size_weight,
        concept_pos_weight=concept_pos_weight(loaders[0]) if args.pos_weight else None,
    )
    name = f"{args.dataset}_policy_cmr"
    trainer = Trainer(
        max_epochs=args.epochs,
        logger=_shared.make_logger(args, f"{args.run_name}_{name}" if args.run_name else name),
        enable_checkpointing=False,
        enable_model_summary=False,
    )
    trainer.fit(learner, loaders[0], loaders[1])
    trainer.test(learner, loaders[2], verbose=False)
    print_rules(model, rulebook, reference_traces(loaders[0], args.n_reference))
    print("\ntest metrics (majority-class accuracy in brackets):")
    for task, values in learner.test_metrics.items():
        auroc = f"{values['auroc']:.3f}" if "auroc" in values else "  n/a"
        print(f"  {task:<24} acc={values['acc']:.3f} [{values['majority_acc']:.3f}]  "
              f"f1={values['f1']:.3f}  auroc={auroc}")


if __name__ == "__main__":
    main()
