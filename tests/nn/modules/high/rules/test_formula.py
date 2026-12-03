import pytest
import torch

from torch_concepts.nn.modules.high.rules import (
    Always,
    And,
    Atom,
    Eventually,
    FormulaSampler,
    Grammar,
    Or,
    depth,
    format_formula,
    horizon,
    size,
)

A, B = Atom(0, 0.5), Atom(1, 0.5)
NOT_A = Atom(0, 0.5, above=False)


def grammar(**options):
    return Grammar(n_concepts=2, max_horizon=9, time_grid=(0, 1, 3, 6), **options)


def test_measures():
    formula = Always(Or(NOT_A, Eventually(B, 1, 3)), 0, None)
    assert horizon(formula) == 3
    assert depth(formula) == 4
    assert size(formula) == 5
    assert horizon(Eventually(Eventually(A, 2, None), 1, 6)) == 8


def test_format():
    formula = Always(Or(NOT_A, Eventually(B, 1, 3)), 0, None)
    assert format_formula(formula, ["a", "b"]) == "G[0,inf] (a < 0.50 or F[1,3] b > 0.50)"
    assert format_formula(Or(And(A, B), NOT_A)) == "(c0 > 0.50 and c1 > 0.50) or c0 < 0.50"


def test_encode_decode_roundtrip():
    g = grammar()
    for formula in FormulaSampler(g).sample_many(200):
        assert g.decode(g.encode(formula)) == formula


def test_encode_rejects_formulas_outside_the_grammar():
    g = grammar()
    with pytest.raises(ValueError, match="outside the grammar"):
        g.encode(Atom(0, 0.7))  # threshold not in the grammar
    with pytest.raises(ValueError, match="outside the grammar"):
        g.encode(Eventually(A, 0, 2))  # 2 not on the time grid
    with pytest.raises(ValueError, match="violates"):
        g.encode(Eventually(Eventually(A, 3, 6), 3, 6))  # horizon 12 > 9


def test_sampled_formulas_respect_depth_and_horizon():
    g = grammar(max_depth=3)
    for formula in FormulaSampler(g, leaf_probability=0.1).sample_many(300):
        assert depth(formula) <= 3
        assert horizon(formula) <= g.max_horizon
        for node in _nodes(formula):
            if isinstance(node, (Eventually, Always)) and node.end is not None:
                assert node.start < node.end


def test_masks_only_allow_completions():
    g = grammar(max_depth=2)
    state = g.start()
    state.push(g.tokens.index(next(t for t in g.tokens if t.value == "eventually")))
    allowed = [t for t, ok in zip(g.tokens, state.allowed()) if ok]
    assert allowed and all(t.kind == "time" and t.value is not None for t in allowed)
    # at the depth limit only atoms are allowed
    state.push(g.tokens.index(next(t for t in g.tokens if t.value == 3)))
    state.push(g.tokens.index(next(t for t in g.tokens if t.value == 6)))
    allowed = [t for t, ok in zip(g.tokens, state.allowed()) if ok]
    assert all(t.kind == "atom" for t in allowed)


def test_bounded_grammar_has_no_open_intervals():
    g = grammar(unbounded=False)
    assert all(t.value is not None for t in g.tokens if t.kind == "time")
    # longest at depth 4: and(and(F[a,b] atom, F[a,b] atom), same) = 1 + 2 * (1 + 2 * 4)
    assert g.max_length() == 19


def test_for_traces_grid():
    g = Grammar.for_traces(3, 40, n_offsets=6)
    assert g.time_grid[0] == 0 and g.time_grid[-1] == 39
    assert g.max_horizon == 39


def test_sampler_is_reproducible():
    g = grammar()
    first = FormulaSampler(g, generator=torch.Generator().manual_seed(3)).sample_many(20)
    second = FormulaSampler(g, generator=torch.Generator().manual_seed(3)).sample_many(20)
    assert first == second
    assert len(set(first)) == 20


def _nodes(formula):
    yield formula
    for child in ("left", "right", "child"):
        if hasattr(formula, child):
            yield from _nodes(getattr(formula, child))
