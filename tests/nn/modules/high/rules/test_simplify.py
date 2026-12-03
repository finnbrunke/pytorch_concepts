import pytest
import torch

from torch_concepts.nn.modules.high.rules import (
    Always,
    And,
    Atom,
    Constant,
    canonical,
    Eventually,
    FormulaSampler,
    Grammar,
    Or,
    format_formula,
    prune,
    random_traces,
    robustness,
    simplify,
    size,
)

T = 30
A, B = Atom(0, 0.5), Atom(1, 0.5)
NOT_A = Atom(0, 0.5, above=False)


@pytest.fixture(scope="module")
def traces():
    x = random_traces(64, T, 2, kind="continuous", generator=torch.Generator().manual_seed(0))
    return x + 0.05 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1))


@pytest.fixture(scope="module")
def formulas():
    # few concepts and thresholds, so random formulas repeat atoms often
    grammar = Grammar(n_concepts=2, max_horizon=T - 1, time_grid=(0, 1, 3, 7),
                      thresholds=(0.25, 0.5, 0.75), max_depth=5)
    return FormulaSampler(grammar, leaf_probability=0.25,
                          generator=torch.Generator().manual_seed(0)).sample_many(300)


def test_exact_mode_keeps_robustness(traces, formulas):
    simplified = [simplify(f, "exact") for f in formulas]
    assert all(size(s) <= size(f) for s, f in zip(simplified, formulas))
    assert sum(size(s) < size(f) for s, f in zip(simplified, formulas)) > 30
    assert torch.allclose(robustness(simplified, traces), robustness(formulas, traces))


def test_boolean_mode_keeps_satisfaction(traces, formulas):
    simplified = [simplify(f, "boolean") for f in formulas]
    assert all(size(s) <= size(f) for s, f in zip(simplified, formulas))
    assert torch.equal(robustness(simplified, traces) >= 0, robustness(formulas, traces) >= 0)


def test_simplify_is_idempotent(formulas):
    for formula in formulas[:100]:
        once = simplify(formula)
        assert simplify(once) == once


@pytest.mark.parametrize("formula, expected", [
    (And(B, A), "c0 > 0.50 and c1 > 0.50"),  # sorted
    (And(A, A), "c0 > 0.50"),
    (And(A, Atom(0, 0.25)), "c0 > 0.50"),
    (Or(A, Atom(0, 0.25)), "c0 > 0.25"),
    (And(A, Or(A, B)), "c0 > 0.50"),
    (Or(NOT_A, And(Atom(0, 0.25, above=False), B)), "c0 < 0.50"),
    (And(A, Or(Atom(0, 0.25), B)), "c0 > 0.50"),
    (Or(A, And(Atom(0, 0.25), B)), "c0 > 0.50 or (c0 > 0.25 and c1 > 0.50)"),  # not implied
    (Eventually(Eventually(A, 1, 3), 2, 4), "F[3,7] c0 > 0.50"),
    (Always(A, 0, 0), "c0 > 0.50"),
    (And(A, Always(Atom(0, 0.25, above=False), 1, 2)), "c0 > 0.50 and G[1,2] c0 < 0.25"),
    (And(Always(A, 1, 3), Always(B, 1, 3)), "G[1,3] (c0 > 0.50 and c1 > 0.50)"),
])
def test_exact_rewrites(formula, expected):
    assert format_formula(simplify(formula, "exact")) == expected


@pytest.mark.parametrize("formula, expected", [
    (And(Atom(0, 0.25, above=False), Atom(0, 0.5)), "false"),
    (Or(Atom(0, 0.75, above=False), Atom(0, 0.25)), "true"),
    (Or(NOT_A, A), "true"),  # robustness |c - 0.5| >= 0
    (And(A, Always(Atom(0, 0.25, above=False), 0, 1)), "false"),  # G[0,1] includes now
    (Or(A, Eventually(Atom(0, 0.75, above=False), 0, 3)), "true"),
    (Always(Or(B, And(Atom(0, 0.25, above=False), A)), 0, None), "G[0,inf] c1 > 0.50"),
    (Eventually(And(B, Or(Atom(0, 0.75, above=False), Atom(0, 0.25))), 0, 5), "F[0,5] c1 > 0.50"),
])
def test_boolean_rewrites(formula, expected):
    assert format_formula(simplify(formula, "boolean")) == expected
    assert simplify(formula, "exact") != simplify(formula, "boolean")


def test_horizon_changes_are_guarded_under_unbounded_windows(traces):
    # Dropping the tautology would let G[0,inf] read B on all 30 steps instead of 25.
    tautology = Eventually(Or(NOT_A, A), 0, 5)
    formula = Always(And(tautology, B), 0, None)
    simplified = simplify(formula)
    assert simplified == Always(And(Constant(True, 5), B), 0, None)
    assert torch.equal(robustness([simplified], traces) >= 0, robustness([formula], traces) >= 0)
    # at the root the same rewrite is safe
    assert simplify(And(tautology, B)) == B


def test_unbounded_shared_windows_need_equal_horizons():
    different = And(Always(A, 0, None), Always(Eventually(B, 0, 3), 0, None))
    assert simplify(different, "exact") == different
    same = And(Always(A, 0, None), Always(B, 0, None))
    assert simplify(same, "exact") == Always(And(A, B), 0, None)


def test_constants_are_only_evaluated_exactly(traces):
    rho = robustness([Constant(True), Constant(False)], traces)
    assert (rho[:, 0] == float("inf")).all() and (rho[:, 1] == float("-inf")).all()
    assert robustness([Always(Constant(True, 4), 0, None)], traces).isinf().all()
    with pytest.raises(ValueError, match="exactly"):
        robustness([Constant(True)], traces, beta=10.0)
    with pytest.raises(ValueError, match="outside the grammar"):
        Grammar(n_concepts=2, max_horizon=5, time_grid=(0, 1)).encode(Constant(True))


def test_prune_removes_parts_the_data_does_not_need(traces):
    # labels depend on B only; the A part never changes the outcome on these traces
    formula = Or(Eventually(B, 0, 3), And(Always(A, 0, None), Atom(0, 0.01, above=False)))
    pruned = prune(formula, traces)
    assert pruned == Eventually(B, 0, 3)
    assert torch.equal(robustness([pruned], traces) >= 0, robustness([formula], traces) >= 0)


def test_prune_tolerance_trades_agreement_for_size(traces, formulas):
    formula = max(formulas, key=size)
    exact = prune(formula, traces)
    loose = prune(formula, traces, tolerance=0.2)
    assert size(loose) <= size(exact) <= size(formula)
    target = robustness([formula], traces)[:, 0] >= 0
    agreement = ((robustness([loose], traces)[:, 0] >= 0) == target).float().mean()
    assert agreement >= 0.8


def test_simplify_rejects_unknown_modes():
    with pytest.raises(ValueError, match="mode"):
        simplify(A, "fast")


def test_canonical_form_stays_in_the_grammar():
    grammar = Grammar(n_concepts=2, max_horizon=T - 1, time_grid=(0, 1, 3, 7))
    assert canonical(And(B, A), grammar) == And(A, B)
    nested = Eventually(Eventually(A, 1, 3), 0, 3)  # merges to F[1,6], off the grid
    assert canonical(nested) == Eventually(A, 1, 6)
    assert canonical(nested, grammar) == nested
    # equal robustness, so equal embeddings: one target for the policy
    assert canonical(Or(B, Or(A, B))) == canonical(Or(A, B))
