# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Position-space IR for KV transfer.

The connector pairs bytes by *position in the request*, never by a block id
of whatever paging the cache happens to use. One side's block list is
of whatever paging the cache happens to use. One side's block list is
described by a `PositionMap`: an affine map from list index to position.
a different `PositionMap`, not a different code path:

    full list, no prefix hit   origin=0,  stride=1
    partial prefix cache hit   origin=h,  stride=1
    sliding window             origin=n-w, stride=1
    decode context parallel    origin=c*d+r, stride=d
    SSM state slot             units=1
    heterogeneous block size   the two sides differ in `units`
    pipeline parallel          same map; a stage holds a subset of layers

Pairing walks positions and asks each side where that position lives. Neither
step sees a sub-block id, a `block_size_ratio`, or a spec class.

This module imports nothing from NIXL and nothing from vLLM. It is pure
arithmetic so it can be tested without an engine and reused by other
connectors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd

# Positions past which two block sizes are not considered pairable. Block
# sizes run from 16 to a few thousand, so real pairs repeat well inside
# this; far beyond it the descriptor set stops being something that can be
# enumerated up front at all.
_MAX_ALIGNMENT_PERIOD = 1 << 16

__all__ = [
    "DescIndex",
    "PairedSpan",
    "PositionMap",
    "alignment_period",
    "desc_ids",
    "enumerate_alignments",
    "pair_positions",
    "paired_slots",
    "split_runs",
    "unwritten_spans",
]


@dataclass(frozen=True, slots=True)
class PositionMap:
    """Where one side's block list sits in a request's position space.

    A *position* is one unit of the component's own sequence axis: a token for
    attention, a state for a recurrent cache. A *slot* is one entry of the
    block-id list, holding `units` consecutive positions.

    Slot `i` holds `units` positions starting at::

        position(i, offset) = origin + i * stride * units + offset

    Attributes:
        origin: The request position slot 0 starts at. Non-zero after a
            prefix cache hit, for a sliding window, or for a DCP rank's
            first block. A position, not a block: two sides whose blocks
            hold different numbers of positions need not align on a block
            boundary.
        stride: Request blocks between consecutive slots. 1 unless the blocks
            are shared out across ranks (DCP), where it is the DCP size.
        units: Positions in one slot. Tokens per block for attention; 1 for a
            cache whose slot is a whole state.
        count: Number of slots, i.e. `len(block_ids)`.

    """

    origin: int
    stride: int
    units: int
    count: int

    def __post_init__(self) -> None:
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.units < 1:
            raise ValueError(f"units must be >= 1, got {self.units}")
        if self.count < 0:
            raise ValueError(f"count must be >= 0, got {self.count}")
        if self.origin < 0:
            raise ValueError(f"origin must be >= 0, got {self.origin}")

    @classmethod
    def for_slots(
        cls,
        *,
        units: int,
        dcp_sharded: bool,
        count: int,
        first_block: int = 0,
        dcp_size: int = 1,
        dcp_rank: int = 0,
    ) -> PositionMap:
        """Build the map for one component's block list.

        `units` and `dcp_sharded` are the spec's own declarations
        (`KVCacheSpec.num_states` and `KVCacheSpec.dcp_sharded`); this never
        asks what kind of cache it is. `first_block` is the request block slot
        0 holds: the prefix-cache hit, or the first in-window block under a
        sliding window.
        """
        sharded = dcp_sharded and dcp_size > 1
        return cls(
            origin=(dcp_rank + first_block * dcp_size) * units
            if sharded
            else first_block * units,
            stride=dcp_size if sharded else 1,
            units=units,
            count=count,
        )

    @property
    def start(self) -> int:
        """First position this side holds."""
        return self.origin

    @property
    def stop(self) -> int:
        """One past the last position this side holds.

        With `stride > 1` the covered positions are not contiguous; this is the
        end of the span they sit in, not their count.
        """
        if not self.count:
            return self.start
        return self.origin + ((self.count - 1) * self.stride + 1) * self.units

    def locate(self, position: int) -> tuple[int, int] | None:
        """The slot and offset holding `position`, or None if this side has it
        not.

        A side misses a position when it is before `origin`, past the last
        slot, or — under DCP — held by a different rank.
        """
        ahead = position - self.origin
        if ahead < 0:
            return None
        block, offset = divmod(ahead, self.units)
        slot, remainder = divmod(block, self.stride)
        if remainder or slot >= self.count:
            return None
        return slot, offset

    def slot_span(self, slot: int) -> range:
        """The positions held by one slot."""
        first = self.origin + slot * self.stride * self.units
        return range(first, first + self.units)

    def covered(self, span: range) -> list[range]:
        """The sub-ranges of `span` this side holds, in order.

        With `stride == 1` this is at most one range. Under DCP it is one per
        slot the span touches.
        """
        if not span or not self.count:
            return []
        out: list[range] = []
        first_slot = max(0, (span.start - self.origin) // (self.units * self.stride))
        for slot in range(first_slot, self.count):
            held = self.slot_span(slot)
            if held.start >= span.stop:
                break
            lo, hi = max(held.start, span.start), min(held.stop, span.stop)
            if lo < hi:
                if out and out[-1].stop == lo:
                    out[-1] = range(out[-1].start, hi)
                else:
                    out.append(range(lo, hi))
        return out


@dataclass(frozen=True, slots=True)
class PairedSpan:
    """One run of positions both sides hold, at a constant offset in each.

    `local_slot` and `remote_slot` index into each side's block-id list. The
    run is contiguous within one slot on *both* sides, so it lowers to a single
    descriptor pair.
    """

    local_slot: int
    local_offset: int
    remote_slot: int
    remote_offset: int
    length: int

    @property
    def alignment(self) -> tuple[int, int, int]:
        """The shape a descriptor needs: both offsets and the length.

        Transfers are prepared once at handshake, so the set of distinct
        alignments across all requests must be small and knowable in advance.
        """
        return (self.local_offset, self.remote_offset, self.length)


def pair_positions(
    local: PositionMap,
    remote: PositionMap,
    span: range,
) -> list[PairedSpan]:
    """Pair the positions of `span` that both sides hold.

    Walks slot boundaries, not individual positions: the cost is proportional
    to the number of blocks touched, not to the number of tokens. The two sides
    need not agree on `units`, `origin` or `stride`.

    Positions only one side holds are skipped. The caller decides what to do
    with them (see `unwritten_spans`).
    """
    if not span or not local.count or not remote.count:
        return []

    spans: list[PairedSpan] = []
    position = span.start
    stop = span.stop
    while position < stop:
        here = local.locate(position)
        if here is None:
            nxt = _next_held(local, position, stop)
            if nxt is None:
                break
            position = nxt
            continue
        there = remote.locate(position)
        if there is None:
            nxt = _next_held(remote, position, stop)
            if nxt is None:
                break
            position = nxt
            continue

        local_slot, local_offset = here
        remote_slot, remote_offset = there
        # The run ends at whichever side's slot ends first, or at the span end.
        length = min(
            local.units - local_offset,
            remote.units - remote_offset,
            stop - position,
        )
        spans.append(
            PairedSpan(
                local_slot=local_slot,
                local_offset=local_offset,
                remote_slot=remote_slot,
                remote_offset=remote_offset,
                length=length,
            )
        )
        position += length
    return spans


def _next_held(side: PositionMap, position: int, stop: int) -> int | None:
    """The first position at or after `position`, below `stop`, that `side`
    holds. None when it holds none of them."""
    if not side.count:
        return None
    ahead = position - side.origin
    if ahead < 0:
        candidate = side.start
    else:
        # Round up to the start of the next slot this side holds, unless
        # `position` already sits inside one.
        slot, within = divmod(ahead, side.stride * side.units)
        if within >= side.units:
            slot += 1
        if slot >= side.count:
            return None
        candidate = max(position, side.slot_span(slot).start)
    return candidate if candidate < stop else None


def paired_slots(
    spans: Sequence[PairedSpan],
) -> tuple[list[int], list[int]]:
    """The slots each side touches, paired and in transfer order.

    Collapses spans back to the per-side block-list indices the descriptor
    path addresses. A slot pair appears once however many spans fall in it.
    """
    local: list[int] = []
    remote: list[int] = []
    seen: set[tuple[int, int]] = set()
    for span in spans:
        key = (span.local_slot, span.remote_slot)
        if key in seen:
            continue
        seen.add(key)
        local.append(span.local_slot)
        remote.append(span.remote_slot)
    return local, remote


def unwritten_spans(
    local: PositionMap,
    span: range,
    paired: Sequence[PairedSpan],
) -> list[range]:
    """Positions of `span` this side owns that no pair covers.

    These are the bytes a transfer leaves stale: the receiver allocated a slot
    for them but the peer had nothing to send. They must be zeroed, or decode
    reads another request's KV. Positions this side does not own are not its
    problem and are never returned.
    """
    owned = local.covered(span)
    if not owned:
        return []
    written = sorted(
        (
            (start := local.slot_span(p.local_slot).start + p.local_offset),
            start + p.length,
        )
        for p in paired
    )
    out: list[range] = []
    for hole in owned:
        cursor = hole.start
        for run_start, run_stop in written:
            if run_stop <= cursor or run_start >= hole.stop:
                continue
            if run_start > cursor:
                out.append(range(cursor, run_start))
            cursor = max(cursor, run_stop)
        if cursor < hole.stop:
            out.append(range(cursor, hole.stop))
    return out


@dataclass(frozen=True, slots=True)
class DescIndex:
    """Where each alignment's descriptors start, fixed at handshake.

    One strided descriptor row per alignment covers *every* slot of a region,
    so a request's descriptor ids are one add away from its block ids:

        desc_id = start_of(alignment) + block_id

    `block_id` is the block the scheduler allocated. Any finer structure the
    component's view has is already folded into the alignment's base address,
    so nothing below the block reaches the request path.
    """

    alignments: tuple[tuple[int, int, int], ...]
    local_starts: tuple[int, ...]
    remote_starts: tuple[int, ...]

    def __post_init__(self) -> None:
        if not (
            len(self.alignments) == len(self.local_starts) == len(self.remote_starts)
        ):
            raise ValueError("every alignment needs a start on each side")

    @property
    def position(self) -> dict[tuple[int, int, int], int]:
        return {a: i for i, a in enumerate(self.alignments)}


def desc_ids(
    spans: Sequence[PairedSpan],
    index: DescIndex,
    local_block_ids: Sequence[int],
    remote_block_ids: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Descriptor ids moving `spans`, one pair per span.

    Raises when a span needs an alignment the handshake did not prepare: the
    geometry was enumerated wrongly, and posting a transfer anyway would read
    or write the wrong bytes.
    """
    at = index.position
    local: list[int] = []
    remote: list[int] = []
    for span in spans:
        slot = at.get(span.alignment)
        if slot is None:
            raise ValueError(
                f"alignment {span.alignment} was not prepared at handshake; "
                f"known: {sorted(at)}"
            )
        local.append(index.local_starts[slot] + local_block_ids[span.local_slot])
        remote.append(index.remote_starts[slot] + remote_block_ids[span.remote_slot])
    return local, remote


def split_runs(
    spans: Sequence[PairedSpan],
    local_run: int,
    remote_run: int,
) -> list[PairedSpan]:
    """Cut spans so none leaves the innermost sequence axis on either side.

    Pairing works in positions and produces runs contiguous within a block. A
    block's positions may be spread over several axes of a component's view
    (`SequenceAxes`), and only the innermost may be crossed freely, so each
    run is cut again here on the way to descriptors.
    """
    out: list[PairedSpan] = []
    for span in spans:
        taken = 0
        while taken < span.length:
            local_offset = span.local_offset + taken
            remote_offset = span.remote_offset + taken
            run = min(
                span.length - taken,
                local_run - local_offset % local_run,
                remote_run - remote_offset % remote_run,
            )
            out.append(
                PairedSpan(
                    local_slot=span.local_slot,
                    local_offset=local_offset,
                    remote_slot=span.remote_slot,
                    remote_offset=remote_offset,
                    length=run,
                )
            )
            taken += run
    return out


def enumerate_alignments(
    local_positions: int, local_run: int, remote_positions: int, remote_run: int
) -> list[tuple[int, int, int]]:
    """Every `(local_offset, remote_offset, length)` a transfer can produce.

    Descriptor lists are prepared once at handshake, so this must be knowable
    before any request arrives. The alignments repeat with the period of the
    two slot sizes, so walking one period finds them all however long a
    request is.
    """
    # Alignments repeat every lcm(a, b) positions. The two sides need not
    # divide one another -- 12 positions against 8 repeats every 24 -- but a
    # pathological pair would make the handshake enumerate for a very long
    # time, so refuse one rather than hang.
    period = alignment_period(local_positions, remote_positions)
    if period > _MAX_ALIGNMENT_PERIOD:
        raise ValueError(
            f"blocks of {local_positions} and {remote_positions} positions "
            f"only repeat every {period}, past the {_MAX_ALIGNMENT_PERIOD} "
            "this connector will enumerate; the two engines are not usefully "
            "pairable"
        )
    spans = pair_positions(
        PositionMap(0, 1, local_positions, period // local_positions),
        PositionMap(0, 1, remote_positions, period // remote_positions),
        range(period),
    )
    return sorted({s.alignment for s in split_runs(spans, local_run, remote_run)})


def alignment_period(local_units: int, remote_units: int) -> int:
    """How many positions before the pairing alignments repeat.

    Descriptor lists are prepared once at handshake, so the distinct
    `PairedSpan.alignment` values must be enumerable then. They repeat with
    this period, so the count is bounded by it regardless of request length.
    """
    return local_units * remote_units // gcd(local_units, remote_units)
