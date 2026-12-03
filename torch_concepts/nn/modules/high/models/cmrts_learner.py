"""Lightning training wrapper for :class:`ConceptMemoryReasonerTS`."""

from typing import Dict, List, Optional, Tuple, Union

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_auroc,
    binary_f1_score,
)

from ..rules.reinforce import per_draw_task_loss, reinforce_loss
from .cmrts import CMRTemporalOutput, ConceptMemoryReasonerTS, SequenceBlackBox


class TemporalCMRLearner(pl.LightningModule):
    """Train a temporal CMR on batches from a temporal concept dataset.

    Expects batches with ``batch["inputs"]["x"]`` ``(batch, time, features)``,
    ``batch["temporal_concepts"]`` ``(batch, time, concepts)`` and
    ``batch["robustness"]`` ``(batch, tasks)``; a task is positive when its
    robustness is non-negative.

    Loss: task BCE + ``concept_weight`` × concept loss, where binary concepts
    use BCE and continuous concepts MSE. ``concept_pos_weight`` (one value
    per concept, e.g. from :func:`concept_pos_weight`) up-weights the positive
    steps of rare binary concepts, which per-step BCE otherwise learns to
    predict as always absent. A :class:`SequenceBlackBox` has no
    concepts and trains on the task loss only.

    ``concept_source`` selects what the rule decoder sees during training:
    ``"predicted"`` (joint training) or ``"ground_truth"`` (independent
    training: rules are learned from true concept traces, while the concept
    head is trained by its own loss). Validation and test always decode from
    predicted concepts.

    Logged per stage (``train``/``val``/``test``), per epoch:
    ``{stage}/loss``, ``{stage}/task_loss``, ``{stage}/concept_loss``, and per
    task ``{stage}/{metric}/{task}`` for accuracy, F1 and AUROC, plus
    ``{stage}/{metric}_macro``. ``{stage}/majority_acc/{task}`` is the
    accuracy of always predicting the most common label, for reference.

    With a :class:`PolicyRuleDecoder`, training draws several formulas per
    rule: the task loss is averaged over the draws, and
    :func:`reinforce_loss` (weighted by ``policy_weight``, with entropy bonus
    ``entropy_weight`` and cost ``size_weight`` per node of a simplified
    rule) trains the rule embeddings. It also logs ``train/policy_loss``,
    ``train/rule_entropy`` and ``train/rule_size``.
    """

    def __init__(
        self,
        model: Union[ConceptMemoryReasonerTS, SequenceBlackBox],
        learning_rate: float = 3e-3,
        concept_weight: float = 1.0,
        concept_source: str = "predicted",
        concept_pos_weight: Optional[torch.Tensor] = None,
        policy_weight: float = 1.0,
        entropy_weight: float = 0.01,
        size_weight: float = 0.0,
    ):
        super().__init__()
        if isinstance(model, ConceptMemoryReasonerTS) and model.rule_decoder is None:
            raise ValueError("The model needs rule_specs or snf_config to predict tasks.")
        if concept_source not in {"predicted", "ground_truth"}:
            raise ValueError("concept_source must be 'predicted' or 'ground_truth'.")
        if concept_source == "ground_truth" and model.annotations is None:
            raise ValueError("concept_source='ground_truth' needs a model with concepts.")
        self.model = model
        self.learning_rate = learning_rate
        self.concept_weight = concept_weight
        self.concept_source = concept_source
        self.policy_weight = policy_weight
        self.entropy_weight = entropy_weight
        self.size_weight = size_weight
        labels = model.annotations.labels if model.annotations is not None else []
        types = [model.annotations.concept(name).type for name in labels]
        if concept_pos_weight is not None:
            concept_pos_weight = torch.as_tensor(concept_pos_weight, dtype=torch.float)
            if concept_pos_weight.shape != (len(labels),):
                raise ValueError(f"concept_pos_weight must have shape ({len(labels)},).")
        self.register_buffer("concept_pos_weight", concept_pos_weight, persistent=False)
        self.register_buffer(
            "_binary_concepts",
            torch.tensor([kind == "binary" for kind in types], dtype=torch.bool),
            persistent=False,
        )
        self._epoch_outputs: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    @property
    def task_names(self) -> List[str]:
        return self.model.task_names

    def forward(self, inputs: torch.Tensor, concept_values=None) -> CMRTemporalOutput:
        return self.model(inputs, concept_values=concept_values)

    @staticmethod
    def unpack(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(inputs, temporal concepts, binary task targets)`` from a batch."""
        concepts = batch["temporal_concepts"]
        concepts = getattr(concepts, "tensor", concepts)
        return (
            batch["inputs"]["x"].float(),
            concepts.float(),
            (batch["robustness"] >= 0).float(),
        )

    def concept_loss(self, predicted: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        binary = self._binary_concepts
        losses = []
        if binary.any():
            target = true[..., binary]
            weight = None
            if self.concept_pos_weight is not None:
                weight = 1.0 + (self.concept_pos_weight[binary] - 1.0) * target
            losses.append(
                F.binary_cross_entropy(
                    predicted[..., binary].clamp(1e-6, 1 - 1e-6), target, weight=weight
                )
            )
        if (~binary).any():
            losses.append(F.mse_loss(predicted[..., ~binary], true[..., ~binary]))
        return torch.stack(losses).mean()

    def _step(self, batch, stage: str) -> torch.Tensor:
        inputs, concepts, targets = self.unpack(batch)
        independent = stage == "train" and self.concept_source == "ground_truth"
        output = self(inputs, concept_values=concepts if independent else None)
        probabilities = output.tasks.tensor
        size = inputs.shape[0]
        options = dict(on_step=False, on_epoch=True, batch_size=size)
        if output.rule_draws is None:
            task_loss = F.binary_cross_entropy(probabilities.clamp(1e-6, 1 - 1e-6), targets)
            policy_loss = task_loss.new_zeros(())
        else:
            per_draw = per_draw_task_loss(output.rule_draws, targets)
            task_loss = per_draw.mean()
            policy_loss = reinforce_loss(
                per_draw, output.rule_selection, output.rule_draws, self.entropy_weight,
                size_weight=self.size_weight,
            )
            self.log(f"{stage}/policy_loss", policy_loss, **options)
            self.log(f"{stage}/rule_entropy", output.rule_draws.entropy.mean(), **options)
            self.log(f"{stage}/rule_size", output.rule_draws.sizes.mean(), **options)
        if output.concepts is None:
            concept_loss = task_loss.new_zeros(())
        else:
            concept_loss = self.concept_loss(output.concepts.tensor, concepts)
        loss = task_loss + self.concept_weight * concept_loss + self.policy_weight * policy_loss
        self.log(f"{stage}/loss", loss, prog_bar=stage != "test", **options)
        self.log(f"{stage}/task_loss", task_loss, **options)
        self.log(f"{stage}/concept_loss", concept_loss, **options)
        self._epoch_outputs.setdefault(stage, []).append(
            (probabilities.detach().cpu(), targets.detach().cpu())
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    @staticmethod
    def task_metrics(
        probabilities: torch.Tensor, targets: torch.Tensor, task_names: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """Per-task accuracy, F1, AUROC and majority-class accuracy."""
        metrics: Dict[str, Dict[str, float]] = {}
        labels = targets.long()
        for index, task in enumerate(task_names):
            p, y = probabilities[:, index], labels[:, index]
            positive_rate = y.float().mean().item()
            metrics[task] = {
                "acc": binary_accuracy(p, y).item(),
                "f1": binary_f1_score(p, y).item(),
                "majority_acc": max(positive_rate, 1.0 - positive_rate),
                "positive_rate": positive_rate,
            }
            # AUROC is undefined when only one class is present.
            if 0.0 < positive_rate < 1.0:
                metrics[task]["auroc"] = binary_auroc(p, y).item()
        return metrics

    def _log_epoch_metrics(self, stage: str) -> Optional[Dict[str, Dict[str, float]]]:
        outputs = self._epoch_outputs.pop(stage, [])
        if not outputs or (self.trainer is not None and self.trainer.sanity_checking):
            return None
        probabilities = torch.cat([p for p, _ in outputs])
        targets = torch.cat([t for _, t in outputs])
        metrics = self.task_metrics(probabilities, targets, self.task_names)
        logged = {}
        for task, values in metrics.items():
            for name, value in values.items():
                if name != "positive_rate":
                    logged[f"{stage}/{name}/{task}"] = value
        for name in ("acc", "f1", "auroc"):
            values = [m[name] for m in metrics.values() if name in m]
            if values:
                logged[f"{stage}/{name}_macro"] = sum(values) / len(values)
        self.log_dict(logged)
        return metrics

    def on_train_epoch_end(self):
        self._log_epoch_metrics("train")

    def on_validation_epoch_end(self):
        self._log_epoch_metrics("val")

    def on_test_epoch_end(self):
        self.test_metrics = self._log_epoch_metrics("test")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


@torch.no_grad()
def concept_pos_weight(dataloader, max_weight: float = 50.0) -> torch.Tensor:
    """``(1 - p) / p`` per concept from the training traces, capped at ``max_weight``.

    ``p`` is the fraction of time steps where the concept is present. Use it
    as ``TemporalCMRLearner(concept_pos_weight=...)``; only binary concepts
    are weighted.
    """
    total = positives = None
    for batch in dataloader:
        concepts = TemporalCMRLearner.unpack(batch)[1]
        flat = (concepts >= 0.5).float().reshape(-1, concepts.shape[-1])
        positives = flat.sum(0) if positives is None else positives + flat.sum(0)
        total = flat.shape[0] if total is None else total + flat.shape[0]
    rate = positives / total
    return ((1 - rate) / rate.clamp_min(1e-6)).clamp(1.0, max_weight)
