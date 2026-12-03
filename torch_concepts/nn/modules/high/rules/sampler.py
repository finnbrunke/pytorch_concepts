"""Random formulas from a :class:`Grammar`, for pretraining and as a prior."""

from typing import List, Optional

import torch

from .formula import Formula, Grammar


class FormulaSampler:
    """Draw grammar-valid formulas top-down.

    At each formula slot of depth ``d`` the sampler writes an atom with
    probability ``leaf_probability ** (1 / d)`` (always at the depth limit),
    otherwise an operator chosen uniformly among the allowed ones. Interval
    bounds and atoms are uniform among the allowed tokens. Larger
    ``leaf_probability`` gives smaller formulas.
    """

    def __init__(self, grammar: Grammar, leaf_probability: float = 0.3,
                 generator: Optional[torch.Generator] = None):
        if not 0 < leaf_probability < 1:
            raise ValueError("leaf_probability must be in (0, 1).")
        self.grammar = grammar
        self.leaf_probability = leaf_probability
        self.generator = generator or torch.Generator().manual_seed(0)
        kinds = [token.kind for token in grammar.tokens]
        self._atom = torch.tensor([k == "atom" for k in kinds])
        self._op = torch.tensor([k == "op" for k in kinds])

    def _choose(self, allowed: torch.Tensor) -> int:
        choices = allowed.nonzero().flatten()
        pick = torch.randint(len(choices), (1,), generator=self.generator)
        return int(choices[pick])

    def sample(self) -> Formula:
        state = self.grammar.start()
        while not state.done:
            allowed = torch.tensor(state.allowed())
            slot, level = state.stack[-1][0], state.stack[-1][1]
            if slot == "formula" and (allowed & self._op).any():
                leaf = torch.rand((), generator=self.generator) < self.leaf_probability ** (1 / level)
                allowed = allowed & (self._atom if leaf else self._op)
            state.push(self._choose(allowed))
        return state.formula()

    def sample_many(self, n: int, unique: bool = True, max_tries: Optional[int] = None) -> List[Formula]:
        """``n`` formulas, distinct if ``unique`` (as far as ``max_tries`` allows)."""
        if not unique:
            return [self.sample() for _ in range(n)]
        seen, out = set(), []
        tries = max_tries or 20 * n
        while len(out) < n and tries > 0:
            formula = self.sample()
            tries -= 1
            if formula not in seen:
                seen.add(formula)
                out.append(formula)
        return out
