"""Robustness of STL formulas on batches of concept traces, in PyTorch.

Semantics (bounded, discrete time). For a trace of length ``T``, every
subformula has a robustness signal ``rho(phi, t)`` over the steps where it is
defined, starting at ``t = 0``:

* atom ``c > theta``: ``c_t - theta`` (``c < theta``: ``theta - c_t``), ``T`` steps;
* ``and`` / ``or``: min / max of the children, over their common steps;
* ``F[a,b] phi``: ``max(rho(phi, t+a .. t+b))`` for every ``t`` whose window
  fits in ``phi``'s signal; ``G`` the same with min;
* ``F[a,inf] phi``: ``max(rho(phi, t+a .. end))``.

The robustness of a formula is its signal at ``t = 0``. These are the same
semantics as :class:`STLRuleDecoder` and the MIT-BIH labels, so for example
``G(A -> F[a,b] B)`` is ``Always(Or(not A, Eventually(B, a, b)), 0, None)``.

``beta=None`` gives exact min/max; a positive ``beta`` uses the smooth
operators of :mod:`.operators`, so every value receives a gradient.
Constants (``+inf`` / ``-inf``) are only evaluated exactly.
"""

from typing import Dict, Optional, Sequence

import torch

from .formula import Always, And, Atom, Constant, Eventually, Formula, Or
from .operators import smooth_max


def robustness(
    formulas: Sequence[Formula],
    concepts: torch.Tensor,
    beta: Optional[float] = None,
) -> torch.Tensor:
    """Robustness of each formula at ``t = 0``.

    Args:
        formulas: ``F`` formulas whose horizons fit in the traces.
        concepts: ``(batch, time, concepts)`` traces.
        beta: Inverse temperature of the smooth min/max, or ``None`` for exact.

    Returns:
        ``(batch, F)`` robustness values.
    """
    if concepts.ndim != 3:
        raise ValueError("concepts must be shaped (batch, time, concepts).")
    cache: Dict[Formula, torch.Tensor] = {}  # shared subtrees are evaluated once
    values = [_signal(formula, concepts, beta, cache)[:, 0] for formula in formulas]
    return torch.stack(values, dim=-1)


def _signal(formula, concepts, beta, cache) -> torch.Tensor:
    if formula in cache:
        return cache[formula]
    if isinstance(formula, Atom):
        if formula.concept >= concepts.shape[-1]:
            raise ValueError(f"Formula uses concept {formula.concept}, traces have "
                             f"{concepts.shape[-1]}.")
        values = concepts[..., formula.concept] - formula.threshold
        signal = values if formula.above else -values
    elif isinstance(formula, Constant):
        if beta is not None:
            raise ValueError("Constants are only evaluated exactly (beta=None).")
        value = float("inf") if formula.value else float("-inf")
        length = concepts.shape[1] - formula.horizon
        if length < 1:
            raise ValueError(f"Constant with horizon {formula.horizon} does not fit the traces.")
        signal = concepts.new_full((concepts.shape[0], length), value)
    elif isinstance(formula, (And, Or)):
        left = _signal(formula.left, concepts, beta, cache)
        right = _signal(formula.right, concepts, beta, cache)
        length = min(left.shape[-1], right.shape[-1])
        pair = torch.stack([left[..., :length], right[..., :length]], dim=-1)
        sign = -1.0 if isinstance(formula, And) else 1.0
        signal = sign * smooth_max(sign * pair, dim=-1, beta=beta)
    elif isinstance(formula, (Eventually, Always)):
        child = _signal(formula.child, concepts, beta, cache)
        sign = -1.0 if isinstance(formula, Always) else 1.0
        signal = sign * _window_max(sign * child, formula.start, formula.end, beta)
    else:
        raise TypeError(f"Not a formula node: {formula!r}")
    cache[formula] = signal
    return signal


def _window_max(values: torch.Tensor, start: int, end: Optional[int], beta) -> torch.Tensor:
    """``max(values[t + start : t + end + 1])`` for every ``t`` whose window fits."""
    length = values.shape[-1]
    if end is not None:
        if not 0 <= start <= end or end >= length:
            raise ValueError(f"Window [{start}, {end}] does not fit a signal of "
                             f"length {length}.")
        windows = values.unfold(-1, end + 1, 1)[..., start:]
        return smooth_max(windows, dim=-1, beta=beta)
    if not 0 <= start < length:
        raise ValueError(f"Window [{start}, inf] does not fit a signal of length {length}.")
    suffix = values[..., start:]
    if beta is None:
        return suffix.flip(-1).cummax(-1).values.flip(-1)
    # Softmax-weighted mean over every suffix, as smooth_max but for all t at
    # once: running sums of exp(beta * (v - max)) and of v * exp(...). Float64
    # keeps late suffixes far below the global max from underflowing.
    wide = suffix.double()
    weights = (beta * (wide - wide.amax(dim=-1, keepdim=True).detach())).exp()
    numerator = weights.mul(wide).flip(-1).cumsum(-1).flip(-1)
    denominator = weights.flip(-1).cumsum(-1).flip(-1)
    return (numerator / denominator.clamp_min(1e-300)).to(values.dtype)
