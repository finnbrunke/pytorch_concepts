"""A decoder that writes STL formulas from embeddings, token by token.

:class:`FormulaPolicy` is a GRU conditioned on an embedding ``z``. At every
step the grammar masks the tokens that would make the formula invalid, so
every sequence it writes is a complete formula that fits the traces. It
gives the probability of each formula, ``log p(formula | z)``, which is what
REINFORCE needs (:mod:`.reinforce`).

:func:`pretrain_policy` teaches it to invert a :class:`SemanticEmbedding`:
given the embedding of a random formula, write that formula (teacher
forcing), by default in its canonical form (:func:`.simplify.canonical`), so
formulas with equal robustness, and hence equal embeddings, share one target.
Afterwards nearby embeddings decode to formulas that behave alike.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from .embedding import SemanticEmbedding
from .formula import Formula, Grammar
from .simplify import canonical


@dataclass
class PolicySample:
    """Formulas written by the policy, one per embedding."""

    formulas: List[Formula]
    log_prob: torch.Tensor  # (M,) log p(formula | z)
    entropy: torch.Tensor  # (M,) summed entropy of the per-step token distributions
    tokens: List[List[int]]


class FormulaPolicy(nn.Module):
    """``p(formula | z)`` as a grammar-masked autoregressive GRU.

    Args:
        grammar: The formula grammar (vocabulary and masks).
        embedding_dim: Size of the conditioning embedding ``z``.
        hidden_size: GRU state size.
        token_size: Size of the token embeddings.
    """

    def __init__(self, grammar: Grammar, embedding_dim: int, hidden_size: int = 128,
                 token_size: int = 64):
        super().__init__()
        self.grammar = grammar
        self.embedding_dim = embedding_dim
        self.max_length = grammar.max_length()
        self.begin = grammar.vocab_size  # index of the begin-of-sequence token
        self.token_embedding = nn.Embedding(grammar.vocab_size + 1, token_size)
        self.initial_state = nn.Linear(embedding_dim, hidden_size)
        self.cell = nn.GRUCell(token_size + embedding_dim, hidden_size)
        self.head = nn.Linear(hidden_size, grammar.vocab_size)
        self._masks: Dict[tuple, torch.Tensor] = {}

    def _mask(self, slot, device) -> torch.Tensor:
        key = (slot, device)
        if key not in self._masks:
            self._masks[key] = torch.tensor(self.grammar.allowed(slot), device=device)
        return self._masks[key]

    def _run(self, z: torch.Tensor, targets: Optional[Sequence[Sequence[int]]] = None,
             greedy: bool = False, generator: Optional[torch.Generator] = None) -> PolicySample:
        """Write (or, with ``targets``, score) one formula per row of ``z``."""
        if z.ndim != 2 or z.shape[-1] != self.embedding_dim:
            raise ValueError(f"z must be shaped (M, {self.embedding_dim}).")
        rows = z.shape[0]
        states = [self.grammar.start() for _ in range(rows)]
        hidden = torch.tanh(self.initial_state(z))
        previous = torch.full((rows,), self.begin, dtype=torch.long, device=z.device)
        log_prob = z.new_zeros(rows)
        entropy = z.new_zeros(rows)
        for step in range(self.max_length):
            active = [i for i, state in enumerate(states) if not state.done]
            if not active:
                break
            hidden = self.cell(torch.cat([self.token_embedding(previous), z], dim=-1), hidden)
            logits = self.head(hidden)
            index = torch.tensor(active, device=z.device)
            mask = torch.stack([self._mask(states[i].slot, z.device) for i in active])
            log_probs = logits[index].masked_fill(~mask, float("-inf")).log_softmax(-1)
            if targets is not None:
                chosen = torch.tensor([targets[i][step] for i in active], device=z.device)
            elif greedy:
                chosen = log_probs.argmax(-1)
            else:
                chosen = _draw(log_probs.exp(), generator)
            picked = log_probs.gather(-1, chosen[:, None]).squeeze(-1)
            if targets is not None and torch.isinf(picked).any():
                raise ValueError("A target token is not allowed by the grammar.")
            probs = log_probs.exp()
            step_entropy = -(probs * log_probs.masked_fill(~mask, 0.0)).sum(-1)
            log_prob = log_prob.index_add(0, index, picked)
            entropy = entropy.index_add(0, index, step_entropy)
            previous = previous.index_copy(0, index, chosen)
            for i, token in zip(active, chosen.tolist()):
                states[i].push(token)
        if not all(state.done for state in states):
            raise RuntimeError("Decoding exceeded the grammar's maximum length.")
        return PolicySample(
            formulas=[state.formula() for state in states],
            log_prob=log_prob,
            entropy=entropy,
            tokens=[[self.grammar.index(t) for t in state.tokens] for state in states],
        )

    def sample(self, z: torch.Tensor, generator: Optional[torch.Generator] = None) -> PolicySample:
        """Draw one formula per row of ``z``."""
        return self._run(z, generator=generator)

    def greedy(self, z: torch.Tensor) -> PolicySample:
        """The most likely token at every step, one formula per row of ``z``."""
        return self._run(z, greedy=True)

    def log_prob(self, z: torch.Tensor, formulas: Sequence[Formula]) -> torch.Tensor:
        """``(M,)`` log-probability of writing ``formulas[i]`` from ``z[i]``."""
        targets = [self.grammar.encode(formula) for formula in formulas]
        return self._run(z, targets=targets).log_prob


def _draw(probs: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    """One category per row; a generator draws on its own device."""
    if generator is not None and generator.device != probs.device:
        return torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(-1).to(probs.device)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def pretrain_policy(
    policy: FormulaPolicy,
    embedding: SemanticEmbedding,
    formulas: Sequence[Formula],
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 3e-3,
    noise: float = 0.1,
    generator: Optional[torch.Generator] = None,
    canonicalize: bool = True,
) -> List[float]:
    """Train ``policy`` to write each formula from its embedding.

    With ``canonicalize`` the policy learns to write the canonical form of
    each formula (same robustness, so the same embedding), as long as the
    grammar can write it. Without it, equivalent spellings of one formula
    are conflicting targets for the same embedding.

    Gaussian ``noise`` (in embedding units) on the inputs teaches the policy
    to decode the neighbourhood of each formula too, which is where
    REINFORCE moves the rule embeddings.

    Returns:
        The mean negative log-likelihood per epoch.
    """
    generator = generator or torch.Generator().manual_seed(0)
    device = next(policy.parameters()).device
    if canonicalize:
        formulas = [canonical(formula, policy.grammar) for formula in formulas]
    targets = embedding(list(formulas)).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    history = []
    policy.train()
    for _ in range(epochs):
        order = torch.randperm(len(formulas), generator=generator).tolist()
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            z = targets[batch]
            z = z + noise * torch.randn(z.shape, generator=generator).to(device)
            loss = -policy.log_prob(z, [formulas[i] for i in batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        history.append(total / len(order))
    return history


@torch.no_grad()
def reconstruction_quality(policy: FormulaPolicy, embedding: SemanticEmbedding,
                   formulas: Sequence[Formula]) -> Dict[str, float]:
    """How well greedy decoding inverts the embedding on ``formulas``.

    ``exact``: share decoded to the identical formula; ``canonical``: share
    whose decoding has the same canonical form (equal robustness by the
    rewrites of :mod:`.simplify`); ``similarity``: mean semantic similarity
    (:meth:`SemanticEmbedding.similarity`) between each formula and its
    decoding, which is 1 for equivalent formulas.
    """
    device = next(policy.parameters()).device
    decoded = policy.greedy(embedding(list(formulas)).to(device)).formulas
    similarity = embedding.similarity(formulas, decoded).diagonal()
    same = [canonical(a) == canonical(b) for a, b in zip(formulas, decoded)]
    return {
        "exact": sum(a == b for a, b in zip(formulas, decoded)) / len(formulas),
        "canonical": sum(same) / len(formulas),
        "similarity": similarity.mean().item(),
    }
