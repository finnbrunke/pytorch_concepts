"""Simplification of STL formulas: provable rewrites and pruning on data.

:func:`simplify` applies rewrites bottom-up until nothing changes. Every
rewrite is sound for the semantics of :mod:`.interpreter`:

* ``mode="exact"`` keeps the robustness of every trace:
  flattening and sorting ``and`` / ``or`` chains, removing duplicates,
  merging atoms on the same concept and direction (``c > 0.25 and c > 0.5``
  is ``c > 0.5``), absorption (``x and (x or y)`` is ``x``, and
  ``c < 0.5 or (c < 0.25 and y)`` is ``c < 0.5``), nested windows
  of the same operator (``F[a,b] F[c,d] x`` is ``F[a+c,b+d] x``),
  ``F[0,0] x`` is ``x``, and shared windows
  (``G[I] x and G[I] y`` is ``G[I] (x and y)``).
* ``mode="boolean"`` keeps whether each trace satisfies the formula
  (robustness ``>= 0``) and also removes contradictions and tautologies on a
  concept (``c < 0.25 and c > 0.5`` is ``false``, ``c < 0.75 or c > 0.25`` is
  ``true``), propagating the :class:`Constant`.

A subformula's signal has ``T - horizon`` steps, and windows that run to the
end of the trace read all of them. A rewrite that changes a subformula's
horizon is therefore only applied when no ancestor has an unbounded window;
below such a window a :class:`Constant` keeps the horizon of what it replaced.

:func:`prune` goes further on data: it removes parts of a formula as long as
the satisfaction of the given traces does not change. Its result is
equivalent on those traces, not in general.
"""

from functools import lru_cache
from typing import Iterator, List, Optional

import torch

from .formula import (
    BINARY,
    TEMPORAL,
    Always,
    And,
    Atom,
    Constant,
    Eventually,
    Formula,
    Or,
    format_formula,
    horizon,
    size,
)
from .interpreter import robustness

MODES = ("exact", "boolean")


def simplify(formula: Formula, mode: str = "boolean") -> Formula:
    """A smaller formula with the same robustness (``"exact"``) or satisfaction (``"boolean"``)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
    boolean = mode == "boolean"
    previous = None
    while formula != previous:
        previous, formula = formula, _simplify(formula, boolean, free=True)
    return formula


@lru_cache(maxsize=65536)
def simplified_size(formula: Formula) -> int:
    """Nodes of the boolean simplification: the size of the rule as it is read."""
    return size(simplify(formula, "boolean"))


def canonical(formula: Formula, grammar=None) -> Formula:
    """The exact simplification, a canonical form for formulas with equal robustness.

    With a ``grammar``, formulas whose simplification it cannot write (for
    example merged windows off the time grid) are returned unchanged.
    """
    simplified = simplify(formula, "exact")
    if grammar is not None:
        try:
            grammar.encode(simplified)
        except ValueError:
            return formula
    return simplified


def prune(
    formula: Formula,
    traces: torch.Tensor,
    tolerance: float = 0.0,
) -> Formula:
    """Greedily remove parts of ``formula`` that do not change its satisfaction on ``traces``.

    Each step tries to replace a subformula by ``true``, ``false`` or one of
    its children, simplifies the result, and keeps the smallest candidate
    whose satisfaction agrees with the original on at least
    ``1 - tolerance`` of the ``(batch, time, concepts)`` traces.
    """
    target = robustness([formula], traces)[:, 0] >= 0
    current = simplify(formula, "boolean")
    while True:
        candidates = {simplify(c, "boolean") for c in _reductions(current)}
        candidates = sorted((c for c in candidates if size(c) < size(current)), key=_order)
        if not candidates:
            return current
        satisfied = robustness(candidates, traces) >= 0
        agreement = (satisfied == target[:, None]).float().mean(0)
        accepted = [c for c, a in zip(candidates, agreement) if a >= 1 - tolerance]
        if not accepted:
            return current
        current = accepted[0]  # candidates are sorted, so this is the smallest


# --- rewrites ----------------------------------------------------------------

def _simplify(node: Formula, boolean: bool, free: bool) -> Formula:
    """One bottom-up pass. ``free``: no ancestor has an unbounded window."""
    if isinstance(node, (Atom, Constant)):
        return node
    if isinstance(node, TEMPORAL):
        child = _simplify(node.child, boolean, free and node.end is not None)
        kept = type(node)(child, node.start, node.end)
        new = _temporal(type(node), child, node.start, node.end, boolean)
    else:
        left = _simplify(node.left, boolean, free)
        right = _simplify(node.right, boolean, free)
        kept = type(node)(left, right)
        new = _chain(type(node), [left, right], boolean)
    if isinstance(new, Constant):
        # a constant keeps the signal length unless no ancestor can see it
        return Constant(new.value, 0 if free else horizon(kept))
    return new if free or horizon(new) == horizon(kept) else kept


def _temporal(kind, child, start, end, boolean) -> Formula:
    if boolean and isinstance(child, Constant):
        return child  # windows are never empty
    if start == 0 and end == 0:
        return child
    if isinstance(child, kind):  # F[a,b] F[c,d] x = F[a+c, b+d] x
        merged_end = None if end is None or child.end is None else end + child.end
        return kind(child.child, start + child.start, merged_end)
    return kind(child, start, end)


def _chain(kind, children: List[Formula], boolean: bool) -> Formula:
    conjunction = kind is And
    terms = _flatten(kind, children)

    if boolean:
        constants = [t.value for t in terms if isinstance(t, Constant)]
        if (not conjunction) in constants:  # false in and / true in or
            return Constant(not conjunction)
        terms = [t for t in terms if not isinstance(t, Constant)]
        if not terms:
            return Constant(conjunction)

    terms = _merge_atoms(terms, conjunction)
    if boolean:
        constant = _contradiction_or_tautology(terms, conjunction)
        if constant is not None:
            return constant

    terms = _absorb(terms, conjunction)
    terms = _share_windows(terms, conjunction)
    return _build(kind, sorted(set(terms), key=_order))


def _flatten(kind, children) -> List[Formula]:
    out = []
    for child in children:
        out += _flatten(kind, [child.left, child.right]) if isinstance(child, kind) else [child]
    return out


def _merge_atoms(terms, conjunction) -> List[Formula]:
    """One atom per (concept, direction): the tighter for ``and``, the looser for ``or``."""
    best = {}
    rest = []
    for term in terms:
        if not isinstance(term, Atom):
            rest.append(term)
            continue
        key = (term.concept, term.above)
        if key in best:
            # "c > a and c > b" is "c > max(a, b)"; "c < a and c < b" is "c < min(a, b)"
            tighter = max if term.above == conjunction else min
            threshold = tighter(best[key].threshold, term.threshold)
            best[key] = Atom(term.concept, threshold, term.above)
        else:
            best[key] = term
    return list(best.values()) + rest


def _absorb(terms, conjunction) -> List[Formula]:
    """Drop terms that never decide the chain, keeping the robustness.

    ``x and (x or y)`` is ``x``, and more generally in an ``or`` a conjunction
    containing an atom that is pointwise below another term is dropped:
    ``c < 0.5 or (c < 0.25 and y)`` is ``c < 0.5``. ``and`` is the mirror image.
    """
    dual = Or if conjunction else And

    def decides(term, other):
        if other == term or not isinstance(term, dual):
            return False
        parts = _flatten(dual, [term])
        if other in parts:
            return True
        return isinstance(other, Atom) and any(
            isinstance(part, Atom) and _dominates(other, part, conjunction) for part in parts
        )

    return [t for t in terms if not any(decides(t, other) for other in terms)]


def _dominates(atom: Atom, part: Atom, conjunction: bool) -> bool:
    """``atom <= part`` everywhere (in an ``and``) or ``atom >= part`` (in an ``or``)."""
    if (atom.concept, atom.above) != (part.concept, part.above):
        return False
    # c > a has robustness c - a (falls as a grows); c < a has a - c (grows with a)
    if atom.above == conjunction:
        return atom.threshold >= part.threshold
    return atom.threshold <= part.threshold


def _contradiction_or_tautology(terms, conjunction) -> Optional[Constant]:
    """``c > a and c < b`` with ``a > b`` is never satisfied; ``c > a or c < b`` with ``a <= b`` always.

    Atoms under a window starting at 0 also speak about the current step:
    ``G[0,b] x`` implies ``x`` (in an ``and``) and ``x`` implies ``F[0,b] x``
    (in an ``or``), so ``c > 0.5 and G[0,1] c < 0.25`` is ``false`` as well.
    """
    window = Always if conjunction else Eventually
    now = [t for t in terms if isinstance(t, Atom)]
    now += [t.child for t in terms
            if isinstance(t, window) and t.start == 0 and isinstance(t.child, Atom)]
    above = {}
    below = {}
    for atom in now:
        side = above if atom.above else below
        side.setdefault(atom.concept, []).append(atom.threshold)
    for concept in above.keys() & below.keys():
        if conjunction and max(above[concept]) > min(below[concept]):
            return Constant(False)
        if not conjunction and min(above[concept]) <= max(below[concept]):
            return Constant(True)
    return None


def _share_windows(terms, conjunction) -> List[Formula]:
    """``G[I] x and G[I] y`` is ``G[I] (x and y)``; ``F[I] x or F[I] y`` is ``F[I] (x or y)``.

    For an unbounded window the children must have the same horizon, since
    the window reads each child until the end of its own signal.
    """
    kind, inner = (Always, And) if conjunction else (Eventually, Or)
    groups = {}
    rest = []
    for term in terms:
        if isinstance(term, kind):
            key = (term.start, term.end, None if term.end is not None else horizon(term.child))
            groups.setdefault(key, []).append(term.child)
        else:
            rest.append(term)
    for (start, end, _), children in groups.items():
        rest.append(kind(_build(inner, sorted(set(children), key=_order)), start, end))
    return rest


def _build(kind, terms) -> Formula:
    formula = terms[0]
    for term in terms[1:]:
        formula = kind(formula, term)
    return formula


def _order(formula: Formula):
    return size(formula), format_formula(formula)


# --- pruning candidates ------------------------------------------------------

def _reductions(node: Formula) -> Iterator[Formula]:
    """Every formula with one subformula replaced by a constant or one of its children."""
    if isinstance(node, Constant):
        return
    yield Constant(True)
    yield Constant(False)
    if isinstance(node, BINARY):
        yield node.left
        yield node.right
        for left in _reductions(node.left):
            yield type(node)(left, node.right)
        for right in _reductions(node.right):
            yield type(node)(node.left, right)
    elif isinstance(node, TEMPORAL):
        yield node.child
        for child in _reductions(node.child):
            yield type(node)(child, node.start, node.end)
