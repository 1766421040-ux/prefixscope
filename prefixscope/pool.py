"""Conservative bounds on a serial pool with full allocations and duplicate tails.

Only the same page width may be used for allocation and prefix lookup. The
physical pool has capacity C after excluding any non-allocatable null block.
See docs/pool.md for proof, assumptions, and cases with *strict* inequalities.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction

from .trace import Row, Tape, integer
from .engine import Curve, ranks, required_hits


def slot_tape(fine: Tape, *, private_end: bool) -> Tape:
    """Pad every prompt to a page and force the padded page to be unreadable.

    When private_end=True, the final occupied page never participates in any
    equality, including aligned ends. Otherwise only partial pages are private.
    The tape is an abstract queue input, not a rewriting of the raw tokens.
    """
    previous = 0
    page = fine.block
    out = []
    for row in fine.rows:
        if not row.tokens:
            raise ValueError("physical pool requires nonempty requests")
        slots = (row.tokens + page - 1) // page
        visible = slots - 1 if private_end else row.tokens // page
        common = min(row.common, visible, previous)
        out.append(Row(row.order, slots * page, common))
        previous = visible
    return Tape(page, tuple(out))


def slot_ranks(tape: Tape, page: int, *, lower: bool):
    integer(page, "page", 1)
    if tape.block % page:
        raise ValueError("page must divide logged block")
    fine = tape.resolve(page, 0 if lower else tape.block // page - 1)
    return ranks(slot_tape(fine, private_end=lower), reserve_last=True)


@dataclass(frozen=True)
class PoolBounds:
    page: int
    input_tokens: int
    minimum_slots: int
    lower: Curve
    upper: Curve

    def decision(self, capacity: int, goal: str | Fraction | float) -> dict:
        """An unresolved target need not admit both actual outcomes."""
        integer(capacity, "capacity", 1)
        if capacity < self.minimum_slots:
            raise ValueError(f"a single prompt needs {self.minimum_slots} usable slots")
        need = required_hits(goal, self.input_tokens, self.page)
        lo, hi = self.lower.at(capacity), self.upper.at(capacity)
        if lo > hi:
            raise AssertionError("inverted slot bounds")
        return dict(capacity_usable_slots=capacity, minimum_feasible_slots=self.minimum_slots,
                    target=str(goal), required_hits_pages=need,
                    status="guaranteed" if lo >= need else "impossible" if hi < need else "unresolved",
                    hits_pages=[lo, hi], hit_tokens=[lo*self.page, hi*self.page],
                    input_fraction=[v*self.page/self.input_tokens for v in (lo, hi)])


def pool_bounds(tape: Tape, page: int) -> PoolBounds:
    integer(page, "page", 1)
    largest = max((row.tokens+page-1)//page for row in tape.rows)
    left = Curve.build(slot_ranks(tape, page, lower=True))
    right = Curve.build(slot_ranks(tape, page, lower=False))
    return PoolBounds(page, tape.tokens, largest, left, right)
