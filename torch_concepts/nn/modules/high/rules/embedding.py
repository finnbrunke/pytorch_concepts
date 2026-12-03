"""Semantic embeddings of STL formulas (in the spirit of stl2vec).

A formula is described by its robustness on a fixed bank of reference traces:
two formulas that behave alike on those traces get nearby vectors, whatever
their syntax (``A and B`` and ``B and A`` coincide). :class:`SemanticEmbedding`
centres these robustness vectors and projects them on their principal
components, fitted on a set of (random) formulas, to get ``dim`` numbers per
formula.

The reference traces define what "behaving alike" means. Traces from the
data (e.g. true concept traces of the training set) make the embedding
describe how formulas behave on that data; :func:`random_traces` gives
data-free ones.
"""

from typing import Optional, Sequence

import torch
from torch import nn

from .formula import Formula
from .interpreter import robustness


def random_traces(
    n: int,
    length: int,
    n_concepts: int,
    kind: str = "binary",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """``(n, length, n_concepts)`` random concept traces.

    ``"binary"``: two-state Markov chains whose occupancy and switching rate
    are drawn per trace and concept, so the bank mixes rare and frequent,
    short and long events. ``"continuous"``: smoothed random walks in [0, 1].
    """
    generator = generator or torch.Generator().manual_seed(0)
    shape = (n, 1, n_concepts)
    if kind == "binary":
        occupancy = torch.rand(shape, generator=generator) * 0.6 + 0.02
        switching = 10 ** (-2.5 * torch.rand(shape, generator=generator))  # 1 .. 0.003
        turn_on = switching * occupancy
        turn_off = switching * (1 - occupancy)
        state = torch.rand(shape, generator=generator) < occupancy
        steps = []
        for _ in range(length):
            flip = torch.rand(shape, generator=generator)
            state = torch.where(state, flip >= turn_off, flip < turn_on)
            steps.append(state)
        return torch.cat(steps, dim=1).float()
    if kind == "continuous":
        noise = torch.randn((n, length, n_concepts), generator=generator)
        walk = noise.cumsum(dim=1) / length ** 0.5
        low, high = walk.amin(1, keepdim=True), walk.amax(1, keepdim=True)
        return (walk - low) / (high - low).clamp_min(1e-6)
    raise ValueError("kind must be 'binary' or 'continuous'.")


class SemanticEmbedding(nn.Module):
    """Map formulas to ``R^dim`` through their robustness on reference traces.

    Call :meth:`fit` once on a set of formulas (typically from a
    :class:`FormulaSampler`) before embedding. The embedding is fixed after
    that; it has no trainable parameters.

    Args:
        reference_traces: ``(N, T, concepts)`` traces all formulas are
            evaluated on.
        dim: Embedding size (number of principal components kept).
        chunk_size: Formulas evaluated at once.
    """

    def __init__(self, reference_traces: torch.Tensor, dim: int = 32, chunk_size: int = 64):
        super().__init__()
        if reference_traces.ndim != 3:
            raise ValueError("reference_traces must be shaped (N, time, concepts).")
        if not 0 < dim <= reference_traces.shape[0]:
            raise ValueError("dim must be in [1, number of reference traces].")
        self.dim = dim
        self.chunk_size = chunk_size
        n = reference_traces.shape[0]
        self.register_buffer("reference_traces", reference_traces.float())
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("components", torch.zeros(n, dim))
        self.register_buffer("scale", torch.ones(dim))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def raw(self, formulas: Sequence[Formula]) -> torch.Tensor:
        """``(F, N)`` exact robustness of each formula on each reference trace."""
        pieces = [
            robustness(formulas[i:i + self.chunk_size], self.reference_traces).T
            for i in range(0, len(formulas), self.chunk_size)
        ]
        return torch.cat(pieces) if pieces else self.reference_traces.new_zeros(0, len(self.mean))

    @torch.no_grad()
    def fit(self, formulas: Sequence[Formula]) -> "SemanticEmbedding":
        if len(formulas) < self.dim:
            raise ValueError("fit needs at least dim formulas.")
        values = self.raw(formulas)
        self.mean.copy_(values.mean(0))
        _, singular, vectors = torch.linalg.svd(values - self.mean, full_matrices=False)
        self.components.copy_(vectors[: self.dim].T)
        # unit variance per component over the fitted formulas
        self.scale.copy_((singular[: self.dim] / len(formulas) ** 0.5).clamp_min(1e-6))
        self.fitted.fill_(True)
        return self

    @torch.no_grad()
    def forward(self, formulas: Sequence[Formula]) -> torch.Tensor:
        """``(F, dim)`` embeddings."""
        if not bool(self.fitted):
            raise RuntimeError("Call fit() before embedding formulas.")
        return (self.raw(formulas) - self.mean) @ self.components / self.scale

    @torch.no_grad()
    def similarity(self, first: Sequence[Formula], second: Sequence[Formula]) -> torch.Tensor:
        """Pairwise semantic similarity in [-1, 1]: cosine of the centred
        robustness vectors (before projection), ``(len(first), len(second))``."""
        a = torch.nn.functional.normalize(self.raw(first) - self.mean, dim=-1)
        b = torch.nn.functional.normalize(self.raw(second) - self.mean, dim=-1)
        return a @ b.T
