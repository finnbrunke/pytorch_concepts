"""A rule memory of embeddings, decoded to STL formulas and trained with REINFORCE.

Each task has ``n_rules`` rule embeddings ``z`` in ``R^dim``. A
:class:`FormulaPolicy` writes a formula from each ``z``; the formula is
evaluated on the concept traces with the (soft) interpreter. Two gradients
train the model:

* the task loss flows through the robustness of the written formulas into
  the concepts, the rule selector and the robustness scale, as before;
* the choice of formula is discrete, so the rule embeddings (and, if not
  frozen, the policy) are trained with the score-function estimator
  (REINFORCE): in training, ``n_samples`` formulas are drawn per rule, and
  :func:`reinforce_loss` raises the probability of the draws whose loss is
  below the average of the other draws, and lowers the others.

In eval mode every rule is the policy's greedy formula, so the model computes
with one fixed, readable rulebook.
"""

import math
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .....annotations import Annotations
from .....tensor import AnnotatedTensor
from .embedding import SemanticEmbedding
from .formula import Formula, format_formula
from .interpreter import robustness
from .policy import FormulaPolicy
from .sampler import FormulaSampler
from .simplify import simplified_size, simplify


@dataclass
class RuleDraws:
    """The formulas drawn in one training forward pass.

    ``task_probabilities[b, t, k]`` is the task prediction when every rule of
    task ``t`` uses its ``k``-th draw.
    """

    task_probabilities: torch.Tensor  # (batch, tasks, K)
    log_prob: torch.Tensor  # (tasks, n_rules, K)
    entropy: torch.Tensor  # (tasks, n_rules, K)
    formulas: List[Formula]  # tasks * n_rules * K, in that order
    sizes: Optional[torch.Tensor] = None  # (tasks, n_rules, K) simplified sizes


def reinforce_loss(
    losses: torch.Tensor,
    selection: torch.Tensor,
    draws: RuleDraws,
    entropy_weight: float = 0.01,
    normalize: bool = True,
    size_weight: float = 0.0,
) -> torch.Tensor:
    """REINFORCE surrogate whose gradient trains the rule embeddings.

    Args:
        losses: ``(batch, tasks, K)`` per-sample task loss of each draw.
        selection: ``(batch, tasks, n_rules)`` rule selection. A rule's loss
            for a draw is the mean loss of the samples weighted by how much
            they select it, so each rule is credited for its own samples.
        draws: The draws of the forward pass that produced ``losses``.
        entropy_weight: Weight of the entropy bonus (keeps exploring).
        normalize: Divide the advantages by their standard deviation.
        size_weight: Cost per node of a draw's simplified formula
            (``draws.sizes``), added to its loss so that, between draws
            that fit equally well, the shorter rule wins.

    The baseline of each draw is the mean loss of the other ``K - 1`` draws
    of the same rule (leave-one-out), which keeps the estimator unbiased.
    """
    draws_k = losses.shape[-1]
    if draws_k < 2:
        raise ValueError("REINFORCE with a leave-one-out baseline needs at least 2 draws.")
    weights = selection.detach()
    rule_loss = torch.einsum("btr,btk->trk", weights, losses.detach())
    rule_loss = rule_loss / weights.sum(0)[..., None].clamp_min(1e-8)
    if size_weight:
        if draws.sizes is None:
            raise ValueError("size_weight needs the sizes of the draws.")
        rule_loss = rule_loss + size_weight * draws.sizes.to(rule_loss)
    baseline = (rule_loss.sum(-1, keepdim=True) - rule_loss) / (draws_k - 1)
    advantage = rule_loss - baseline
    if normalize:
        advantage = advantage / (advantage.std() + 1e-8)
    # minimising advantage * log p lowers the probability of worse-than-baseline draws
    return (advantage * draws.log_prob).mean() - entropy_weight * draws.entropy.mean()


class PolicyRuleDecoder(nn.Module):
    """Rule memory of embeddings decoded by a :class:`FormulaPolicy`.

    A drop-in rule decoder for :class:`ConceptMemoryReasonerTS`
    (``rule_decoder=...``). The forward pass returns tasks, robustness and
    satisfaction like the other decoders, plus the :class:`RuleDraws` of a
    training pass (``None`` in eval mode).

    Args:
        annotations: Concept annotations (column order of the traces).
        task_names: Tasks.
        n_rules: Rules per task.
        policy: Decoder from embeddings to formulas, usually pretrained
            with :func:`pretrain_policy`.
        embedding: Initialises each rule at the embedding of a random formula
            (from ``sampler``); without it the rules start at ``N(0, 1)``.
        sampler: Formulas used for the initialisation.
        n_samples: Formulas drawn per rule in training (``K``).
        smoothness: Inverse temperature of the interpreter's smooth min/max;
            ``None`` evaluates exactly (no gradient to the concepts).
        robustness_scale: Initial slope of ``sigmoid(scale * robustness)``.
        learn_robustness_scale: Whether the slope is trained.
        train_policy: Fine-tune the policy with REINFORCE as well, instead of
            only the rule embeddings.
    """

    def __init__(
        self,
        annotations: Annotations,
        task_names: List[str],
        n_rules: int,
        policy: FormulaPolicy,
        embedding: Optional[SemanticEmbedding] = None,
        sampler: Optional[FormulaSampler] = None,
        n_samples: int = 8,
        smoothness: Optional[float] = 10.0,
        robustness_scale: float = 5.0,
        learn_robustness_scale: bool = True,
        train_policy: bool = False,
    ):
        super().__init__()
        if n_rules <= 0 or n_samples < 2:
            raise ValueError("n_rules must be positive and n_samples at least 2.")
        if policy.grammar.n_concepts != len(annotations.labels):
            raise ValueError("The policy's grammar and the annotations disagree on the concepts.")
        self.annotations = annotations
        self.task_names = list(task_names)
        self.n_rules = n_rules
        self.n_samples = n_samples
        self.smoothness = smoothness
        self.policy = policy
        self.policy.requires_grad_(train_policy)
        shape = (len(self.task_names), n_rules, policy.embedding_dim)
        if embedding is not None:
            sampler = sampler or FormulaSampler(policy.grammar)
            initial = embedding(sampler.sample_many(shape[0] * shape[1])).reshape(shape)
        else:
            initial = torch.randn(shape)
        self.rule_embeddings = nn.Parameter(initial.clone())
        log_scale = torch.tensor(math.log(robustness_scale))
        if learn_robustness_scale:
            self.log_robustness_scale = nn.Parameter(log_scale)
        else:
            self.register_buffer("log_robustness_scale", log_scale)
        self._task_annotations = Annotations(
            labels=self.task_names,
            cardinalities=[1] * len(self.task_names),
            types=["binary"] * len(self.task_names),
        )

    @property
    def robustness_scale(self) -> torch.Tensor:
        return self.log_robustness_scale.exp()

    def rulebook(self) -> List[Formula]:
        """The greedy formula of every rule, task-major."""
        with torch.no_grad():
            flat = self.rule_embeddings.reshape(-1, self.policy.embedding_dim)
            return self.policy.greedy(flat).formulas

    def export_rules(self) -> List[dict]:
        """Greedy rules: ``formula`` as computed, ``text`` of its boolean simplification."""
        names = self.annotations.labels
        rules = []
        for index, formula in enumerate(self.rulebook()):
            task, rule = divmod(index, self.n_rules)
            simplified = simplify(formula, "boolean")
            rules.append({
                "task": self.task_names[task],
                "rule": rule,
                "formula": formula,
                "simplified": simplified,
                "text": format_formula(simplified, names),
                "raw_text": format_formula(formula, names),
            })
        return rules

    def forward(self, concepts: AnnotatedTensor, selection: torch.Tensor):
        values = concepts.tensor if isinstance(concepts, AnnotatedTensor) else concepts
        tasks, rules = len(self.task_names), self.n_rules
        if selection.shape != (values.shape[0], tasks, rules):
            raise ValueError(f"selection must have shape {(values.shape[0], tasks, rules)}, "
                             f"got {tuple(selection.shape)}.")
        flat = self.rule_embeddings.reshape(-1, self.policy.embedding_dim)
        scale = self.robustness_scale
        if not self.training:
            formulas = self.policy.greedy(flat.detach()).formulas
            rho = robustness(formulas, values, self.smoothness).reshape(-1, tasks, rules)
            satisfaction = torch.sigmoid(scale * rho)
            probabilities = (selection * satisfaction).sum(-1)
            return AnnotatedTensor(probabilities, self._task_annotations), rho, satisfaction, None

        draws_k = self.n_samples
        sample = self.policy.sample(flat.repeat_interleave(draws_k, dim=0))
        rho = robustness(sample.formulas, values, self.smoothness)
        rho = rho.reshape(-1, tasks, rules, draws_k)
        satisfaction = torch.sigmoid(scale * rho)
        per_draw = (selection[..., None] * satisfaction).sum(-2)  # (batch, tasks, K)
        draws = RuleDraws(
            task_probabilities=per_draw,
            log_prob=sample.log_prob.reshape(tasks, rules, draws_k),
            entropy=sample.entropy.reshape(tasks, rules, draws_k),
            formulas=sample.formulas,
            sizes=torch.tensor([float(simplified_size(f)) for f in sample.formulas],
                               device=values.device).reshape(tasks, rules, draws_k),
        )
        probabilities = per_draw.mean(-1)
        return AnnotatedTensor(probabilities, self._task_annotations), rho, satisfaction, draws


def per_draw_task_loss(draws: RuleDraws, targets: torch.Tensor) -> torch.Tensor:
    """``(batch, tasks, K)`` binary cross-entropy of every draw."""
    probabilities = draws.task_probabilities.clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(
        probabilities, targets[..., None].expand_as(probabilities), reduction="none"
    )
