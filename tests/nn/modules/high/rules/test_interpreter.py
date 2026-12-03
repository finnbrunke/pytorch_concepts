import numpy as np
import pytest
import torch

from torch_concepts.data.datasets.mit_bih import evaluate_rule
from torch_concepts.nn.modules.high.rules import (
    Always,
    And,
    Atom,
    Eventually,
    FormulaSampler,
    Grammar,
    Or,
    random_traces,
    robustness,
)

A, B = Atom(0, 0.5), Atom(1, 0.5)
NOT_A = Atom(0, 0.5, above=False)
LABELS = ["a", "b"]

# The three rule templates, as formulas and as rulebook entries.
TEMPLATES = [
    (
        Always(Or(NOT_A, Eventually(B, 2, 7)), 0, None),
        dict(kind="always_implies_eventually", interval=[2, 7],
             antecedent=dict(concept="a", threshold=0.5),
             consequent=dict(concept="b", threshold=0.5)),
    ),
    (
        Eventually(And(A, Eventually(B, 3, 9)), 0, None),
        dict(kind="eventually_and_eventually", interval=[3, 9],
             first=dict(concept="a", threshold=0.5),
             second=dict(concept="b", threshold=0.5)),
    ),
    (
        Always(NOT_A, 0, None),
        dict(kind="always_not", predicate=dict(concept="a", threshold=0.5)),
    ),
]


@pytest.fixture
def traces():
    x = random_traces(32, 30, 2, generator=torch.Generator().manual_seed(0))
    return x + 0.1 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1))


def brute_force(formula, x, t=0):
    """Direct recursive definition at time t; None when undefined."""
    if isinstance(formula, Atom):
        value = x[t, formula.concept] - formula.threshold
        return value if formula.above else -value
    if isinstance(formula, (And, Or)):
        pick = min if isinstance(formula, And) else max
        return pick(brute_force(formula.left, x, t), brute_force(formula.right, x, t))
    pick = max if isinstance(formula, Eventually) else min
    length = len(x) - _horizon(formula.child)
    end = length - 1 if formula.end is None else t + formula.end
    return pick(brute_force(formula.child, x, s) for s in range(t + formula.start, end + 1))


def _horizon(formula):
    from torch_concepts.nn.modules.high.rules import horizon
    return horizon(formula)


def test_matches_the_dataset_rule_evaluator(traces):
    formulas = [formula for formula, _ in TEMPLATES]
    ours = robustness(formulas, traces)
    reference = torch.tensor([
        [evaluate_rule(trace.numpy(), spec, LABELS) for _, spec in TEMPLATES]
        for trace in traces
    ])
    assert torch.allclose(ours, reference, atol=1e-6)


def test_matches_the_definition_on_random_formulas(traces):
    g = Grammar(n_concepts=2, max_horizon=29, time_grid=(0, 1, 4, 9), max_depth=4)
    formulas = FormulaSampler(g, leaf_probability=0.2).sample_many(60)
    ours = robustness(formulas, traces[:4])
    for i, trace in enumerate(traces[:4].double()):
        for j, formula in enumerate(formulas):
            assert ours[i, j].item() == pytest.approx(float(brute_force(formula, trace)), abs=1e-5)


def test_smooth_converges_to_exact_and_has_gradients(traces):
    formulas = [formula for formula, _ in TEMPLATES]
    exact = robustness(formulas, traces)
    assert torch.allclose(robustness(formulas, traces, beta=500.0), exact, atol=5e-3)
    x = traces.clone().requires_grad_()
    robustness(formulas, x, beta=10.0).sum().backward()
    assert x.grad.abs().sum() > 0


def test_smooth_unbounded_window_matches_smooth_max():
    from torch_concepts.nn.modules.high.rules.operators import smooth_max

    x = torch.randn(3, 12, 1) * 5  # large spread: exercises the stable suffix sums
    rho = robustness([Eventually(Atom(0, 0.0), 2, None)], x, beta=10.0)[:, 0]
    assert torch.allclose(rho, smooth_max(x[:, 2:, 0], beta=10.0), atol=1e-5)


def test_shared_subtrees_and_errors(traces):
    shared = Eventually(B, 1, 3)
    rho = robustness([And(A, shared), Or(A, shared)], traces)
    assert rho.shape == (32, 2)
    with pytest.raises(ValueError, match="does not fit"):
        robustness([Eventually(A, 0, 40)], traces)
    with pytest.raises(ValueError, match="concept 5"):
        robustness([Atom(5, 0.5)], traces)
    with pytest.raises(ValueError, match="batch, time, concepts"):
        robustness([A], traces[0])
