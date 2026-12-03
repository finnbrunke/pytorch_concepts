"""STL formulas as typed syntax trees, and a grammar that writes them as tokens.

Formulas are in positive normal form: negation only appears on atoms, as the
comparison direction (``c > theta`` or ``c < theta``). The nodes are

* :class:`Atom`: ``concept > threshold`` or ``concept < threshold``,
* :class:`And` / :class:`Or`,
* :class:`Eventually` / :class:`Always` over ``[start, end]`` time steps, with
  ``end=None`` meaning "until the end of the trace",
* :class:`Constant` (``true`` / ``false``), which the grammar never writes; it
  only appears in simplified formulas (see :mod:`.simplify`).

A formula is evaluated at time 0 (see :mod:`.interpreter`), so the usual
"globally" of a rule is ``Always(..., 0, None)``.

:class:`Grammar` fixes the vocabulary (concepts, thresholds, interval grid)
and writes formulas in prefix order. Its :class:`GrammarState` says at every
step which tokens are allowed, so any sequence produced under the masks is a
complete, valid formula whose temporal windows fit in the trace.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union


@dataclass(frozen=True)
class Atom:
    concept: int
    threshold: float
    above: bool = True  # concept > threshold; False: concept < threshold


@dataclass(frozen=True)
class And:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Or:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Eventually:
    child: "Formula"
    start: int
    end: Optional[int]  # None: until the end of the trace


@dataclass(frozen=True)
class Always:
    child: "Formula"
    start: int
    end: Optional[int]


@dataclass(frozen=True)
class Constant:
    """``true`` / ``false`` (robustness ``+inf`` / ``-inf``).

    ``horizon`` keeps the signal length of the subformula it replaced, which
    matters below windows that run to the end of the trace.
    """

    value: bool
    horizon: int = 0


Formula = Union[Atom, And, Or, Eventually, Always, Constant]
TEMPORAL = (Eventually, Always)
BINARY = (And, Or)


def horizon(formula: Formula) -> int:
    """Time steps after ``t`` the formula looks at to be defined at ``t``.

    A formula can be evaluated at time 0 of a trace of length ``T`` when
    ``horizon(formula) <= T - 1``. An unbounded window needs at least one
    step, so it contributes its ``start``.
    """
    if isinstance(formula, Atom):
        return 0
    if isinstance(formula, Constant):
        return formula.horizon
    if isinstance(formula, BINARY):
        return max(horizon(formula.left), horizon(formula.right))
    reach = formula.start if formula.end is None else formula.end
    return reach + horizon(formula.child)


def depth(formula: Formula) -> int:
    if isinstance(formula, (Atom, Constant)):
        return 1
    if isinstance(formula, BINARY):
        return 1 + max(depth(formula.left), depth(formula.right))
    return 1 + depth(formula.child)


def size(formula: Formula) -> int:
    """Number of nodes."""
    if isinstance(formula, (Atom, Constant)):
        return 1
    if isinstance(formula, BINARY):
        return 1 + size(formula.left) + size(formula.right)
    return 1 + size(formula.child)


def atoms(formula: Formula) -> List[Atom]:
    if isinstance(formula, Atom):
        return [formula]
    if isinstance(formula, Constant):
        return []
    if isinstance(formula, BINARY):
        return atoms(formula.left) + atoms(formula.right)
    return atoms(formula.child)


def format_formula(formula: Formula, concept_names: Optional[Sequence[str]] = None) -> str:
    """Readable form, e.g. ``G[0,inf](v < 0.50 or F[2,5] v > 0.50)``."""

    def name(index):
        return concept_names[index] if concept_names is not None else f"c{index}"

    def walk(node):
        if isinstance(node, Atom):
            return f"{name(node.concept)} {'>' if node.above else '<'} {node.threshold:.2f}"
        if isinstance(node, Constant):
            return "true" if node.value else "false"
        if isinstance(node, BINARY):
            word = "and" if isinstance(node, And) else "or"
            return f"({walk(node.left)} {word} {walk(node.right)})"
        letter = "F" if isinstance(node, Eventually) else "G"
        end = "inf" if node.end is None else node.end
        return f"{letter}[{node.start},{end}] {walk(node.child)}"

    text = walk(formula)
    return text[1:-1] if isinstance(formula, BINARY) else text  # no parentheses at the root


# --- grammar and tokens ------------------------------------------------------

OPERATORS = ("and", "or", "eventually", "always")
_NODE = {"and": And, "or": Or, "eventually": Eventually, "always": Always}


@dataclass(frozen=True)
class Token:
    kind: str  # "op", "time" or "atom"
    value: object  # operator name, time offset (None = end of trace), or Atom


@dataclass(frozen=True)
class Grammar:
    """Vocabulary and constraints for formulas over ``len(concepts)`` concepts.

    Args:
        n_concepts: Number of concepts (columns of the concept traces).
        max_horizon: Largest horizon a formula may have, usually ``T - 1``.
        time_grid: Offsets an interval bound may take (time steps). Every
            value must be at most ``max_horizon``.
        thresholds: Thresholds an atom may use.
        max_depth: Largest formula depth (an atom has depth 1).
        operators: Operators the formulas may use.
        unbounded: Whether an interval may run to the end of the trace.
    """

    n_concepts: int
    max_horizon: int
    time_grid: Tuple[int, ...]
    thresholds: Tuple[float, ...] = (0.5,)
    max_depth: int = 4
    operators: Tuple[str, ...] = OPERATORS
    unbounded: bool = True
    tokens: Tuple[Token, ...] = field(init=False, repr=False, compare=False)
    _indices: dict = field(init=False, repr=False, compare=False)
    _masks: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        grid = tuple(sorted(set(int(t) for t in self.time_grid)))
        if self.n_concepts <= 0 or self.max_horizon < 0:
            raise ValueError("n_concepts must be positive and max_horizon non-negative.")
        if not grid or grid[0] < 0 or grid[-1] > self.max_horizon:
            raise ValueError("time_grid values must lie in [0, max_horizon].")
        if not self.thresholds:
            raise ValueError("thresholds must not be empty.")
        if self.max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        if not set(self.operators) <= set(OPERATORS):
            raise ValueError(f"operators must be a subset of {OPERATORS}.")
        object.__setattr__(self, "time_grid", grid)
        object.__setattr__(self, "thresholds", tuple(float(t) for t in self.thresholds))
        object.__setattr__(self, "operators", tuple(self.operators))
        tokens = [Token("op", name) for name in self.operators]
        tokens += [Token("time", t) for t in grid]
        if self.unbounded:
            tokens.append(Token("time", None))
        tokens += [
            Token("atom", Atom(c, threshold, above))
            for c in range(self.n_concepts)
            for threshold in self.thresholds
            for above in (True, False)
        ]
        object.__setattr__(self, "tokens", tuple(tokens))
        object.__setattr__(self, "_indices", {token: i for i, token in enumerate(tokens)})
        object.__setattr__(self, "_masks", {})

    @classmethod
    def for_traces(
        cls,
        n_concepts: int,
        length: int,
        n_offsets: int = 8,
        **options,
    ) -> "Grammar":
        """A grammar for traces of ``length`` steps with a roughly geometric time grid."""
        last = length - 1
        grid = {0}
        for i in range(1, n_offsets):
            grid.add(max(1, round(last * (2.0 ** (i - n_offsets + 1)))))
        return cls(n_concepts, last, tuple(sorted(grid)), **options)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def index(self, token: Token) -> int:
        return self._indices[token]

    def allowed(self, slot) -> List[bool]:
        """Allowed tokens for a :class:`GrammarState` slot (cached per slot)."""
        mask = self._masks.get(slot)
        if mask is None:
            mask = self._masks[slot] = self._allowed(slot)
        return mask

    def _allowed(self, slot) -> List[bool]:
        kind, level, budget = slot[0], slot[1], slot[2]
        mask = []
        for token in self.tokens:
            if kind == "formula":
                if token.kind == "atom":
                    mask.append(True)
                elif token.kind == "op":
                    # an operator needs room for children one level deeper
                    deeper = level + 1 <= self.max_depth
                    temporal = token.value in ("eventually", "always")
                    mask.append(deeper and (not temporal or self._has_window(budget)))
                else:
                    mask.append(False)
            elif kind == "start":
                ok = token.kind == "time" and token.value is not None
                mask.append(ok and self._has_end(token.value, budget))
            else:  # end
                start = slot[3]
                if token.kind != "time":
                    mask.append(False)
                elif token.value is None:
                    mask.append(self.unbounded and start <= budget)
                else:
                    mask.append(start < token.value <= budget)
        return mask

    def _has_end(self, start: int, budget: int) -> bool:
        if start > budget:
            return False
        return self.unbounded or any(start < t <= budget for t in self.time_grid)

    def _has_window(self, budget: int) -> bool:
        return any(self._has_end(t, budget) for t in self.time_grid)

    def max_length(self) -> int:
        """Longest token sequence the grammar allows."""
        longest = 1
        for _ in range(1, self.max_depth):
            longest = max(1 + 2 * longest, 3 + longest)
        return longest

    def start(self) -> "GrammarState":
        return GrammarState(self, [("formula", 1, self.max_horizon)], [])

    def encode(self, formula: Formula) -> List[int]:
        """Prefix token indices of ``formula`` (checked against the grammar)."""
        out: List[int] = []

        def walk(node):
            if isinstance(node, Constant):
                raise KeyError(node)
            if isinstance(node, Atom):
                out.append(self.index(Token("atom", node)))
            elif isinstance(node, BINARY):
                out.append(self.index(Token("op", "and" if isinstance(node, And) else "or")))
                walk(node.left)
                walk(node.right)
            else:
                name = "eventually" if isinstance(node, Eventually) else "always"
                out.append(self.index(Token("op", name)))
                out.append(self.index(Token("time", node.start)))
                out.append(self.index(Token("time", node.end)))
                walk(node.child)

        try:
            walk(formula)
        except KeyError as exc:
            raise ValueError(f"Formula uses a token outside the grammar: {exc}") from None
        state = self.start()
        for index in out:
            if not state.allowed()[index]:
                raise ValueError("Formula violates the grammar (depth, horizon or interval).")
            state.push(index)
        return out

    def decode(self, indices: Sequence[int]) -> Formula:
        """The formula of a complete prefix token sequence."""
        state = self.start()
        for index in indices:
            if state.done:
                raise ValueError("Tokens continue after the formula is complete.")
            if not state.allowed()[index]:
                raise ValueError(f"Token {self.tokens[index]} is not allowed here.")
            state.push(index)
        if not state.done:
            raise ValueError("Token sequence ends before the formula is complete.")
        return state.formula()


class GrammarState:
    """Incremental prefix decoding: allowed tokens, then :meth:`push` one.

    The stack holds the slots still to fill:
    ``("formula", depth, budget)``, ``("start", depth, budget)`` and
    ``("end", depth, budget, start)``, where ``budget`` is the horizon still
    available to that subformula.
    """

    def __init__(self, grammar: Grammar, stack, tokens):
        self.grammar = grammar
        self.stack = stack
        self.tokens = tokens

    @property
    def done(self) -> bool:
        return not self.stack

    @property
    def slot(self):
        """The slot the next token fills, or ``None`` when the formula is complete."""
        return self.stack[-1] if self.stack else None

    def allowed(self) -> List[bool]:
        """One flag per vocabulary token."""
        if self.done:
            return [False] * self.grammar.vocab_size
        return self.grammar.allowed(self.slot)

    def push(self, index: int) -> None:
        token = self.grammar.tokens[index]
        slot = self.stack.pop()
        kind, level, budget = slot[0], slot[1], slot[2]
        self.tokens.append(token)
        if kind == "formula" and token.kind == "op":
            if token.value in ("and", "or"):
                self.stack += [("formula", level + 1, budget)] * 2
            else:
                self.stack.append(("start", level, budget))
        elif kind == "start":
            self.stack.append(("end", level, budget, token.value))
        elif kind == "end":
            start = slot[3]
            reach = start if token.value is None else token.value
            self.stack.append(("formula", level + 1, budget - reach))

    def formula(self) -> Formula:
        """The formula of a completed sequence."""
        if not self.done:
            raise ValueError("The formula is not complete.")
        tokens = iter(self.tokens)

        def build():
            token = next(tokens)
            if token.kind == "atom":
                return token.value
            node = _NODE[token.value]
            if node in BINARY:
                return node(build(), build())
            start, end = next(tokens).value, next(tokens).value
            return node(build(), start, end)

        return build()
