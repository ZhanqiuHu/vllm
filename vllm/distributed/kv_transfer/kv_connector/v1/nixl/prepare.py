# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Everything a pair of engines fixes before the first request.

Given what each side registered and which components matched, this decides
every byte range the two can exchange and lays out descriptors for them. A
request afterwards does no geometry: it names a cache group, a run shape and
a block, and gets indices.

The work is finite because pairing repeats. Two engines whose blocks hold
`a` and `b` positions produce the same run shapes every `lcm(a, b)`
positions, so walking one period finds them all however long a request is.

Runs that sit next to each other on *both* sides become one descriptor: the
components of a layer laid back to back in a block, and the shards a rank
holds side by side. Merging is why a request costs a handful of descriptors
per block rather than one per component per shard, and it is the reason the
lookup key is the cache group rather than the component -- two components
that merged no longer have separate descriptors to point at.

Nothing here knows what a component holds. It reads positions, shard counts
and addresses, all declared, and would serve a cache type written tomorrow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.placement import (
    ComponentPlacement,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.sharding import (
    plan_shard_exchange,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.transfer_ir import (
    enumerate_alignments,
)

__all__ = ["PreparedExchange", "RunShape", "prepare_exchange", "request_indices"]

# How a run sits in a block on each side at once: where it starts here, where
# it starts on the peer, and how many positions it covers.
RunShape = tuple[int, int, int]

# What a request looks up.
ExchangeKey = tuple[int, RunShape]


@dataclass(frozen=True, slots=True)
class _Run:
    """One contiguous exchange, before descriptors exist."""

    local_addr: int
    peer_addr: int
    nbytes: int
    local_stride: int
    peer_stride: int
    local_blocks: int
    peer_blocks: int
    peer_device: int
    # Whether our side of this run lives in host memory. NIXL registers one
    # descriptor list per memory type, so a mixed engine's runs are split.
    local_host: bool = False

    def follows(self, other: _Run) -> bool:
        """Whether this run continues `other` on both sides at once."""
        return (
            other.local_addr + other.nbytes == self.local_addr
            and other.peer_addr + other.nbytes == self.peer_addr
            and (
                other.local_stride,
                other.peer_stride,
                other.local_blocks,
                other.peer_blocks,
            )
            == (
                self.local_stride,
                self.peer_stride,
                self.local_blocks,
                self.peer_blocks,
            )
        )

    def extend(self, other: _Run) -> _Run:
        return _Run(
            self.local_addr,
            self.peer_addr,
            self.nbytes + other.nbytes,
            self.local_stride,
            self.peer_stride,
            self.local_blocks,
            self.peer_blocks,
            self.peer_device,
            self.local_host,
        )


def _within(placement: ComponentPlacement, addr: int, nbytes: int) -> bool:
    """Whether a run stays inside the memory this component owns."""
    first = placement.base_addr
    last = first + max(0, placement.num_blocks - 1) * placement.block_stride
    return first <= addr and addr + nbytes <= last + placement.block_stride


def _coalesce(runs: Sequence[_Run]) -> list[_Run]:
    """Merge runs that are adjacent on both sides into single descriptors."""
    merged: list[_Run] = []
    for run in sorted(runs, key=lambda r: (r.local_addr, r.peer_addr)):
        if merged and run.follows(merged[-1]):
            merged[-1] = merged[-1].extend(run)
        else:
            merged.append(run)
    return merged


@dataclass(slots=True)
class PreparedExchange:
    """Descriptors laid out for one peer, indexed by that peer's TP rank."""

    local_descs: np.ndarray
    # Per local descriptor row, whether it names host memory.
    local_host: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.bool_))
    peer_descs: dict[int, np.ndarray] = field(default_factory=dict)
    starts: dict[int, dict[ExchangeKey, tuple[np.ndarray, np.ndarray]]] = field(
        default_factory=dict
    )
    # Groups whose blocks move whole, padding included, because both sides
    # lay them out identically. A request asks for one run per block of
    # these rather than one per paired position span.
    whole_groups: set[int] = field(default_factory=set)

    def lookup(
        self, peer_tensor_parallel_rank: int, key: ExchangeKey
    ) -> tuple[np.ndarray, np.ndarray] | None:
        return self.starts.get(peer_tensor_parallel_rank, {}).get(key)


def prepare_exchange(
    *,
    local_placements: Mapping[tuple[str, str], ComponentPlacement],
    peer_placements: Mapping[tuple[str, str], ComponentPlacement],
    matched: Sequence[tuple[str, str]],
    group_of_layer: Mapping[str, int],
    local_tensor_parallel_size: int,
    local_tensor_parallel_rank: int,
    peer_tensor_parallel_size: int,
    device_id: int,
    receiving: bool = True,
    peer_decode_context_parallel_size: int = 1,
    local_decode_context_parallel_rank: int = 0,
    local_decode_context_parallel_size: int = 1,
) -> PreparedExchange:
    """Lay out every descriptor this worker can need with one peer."""
    # (peer rank, group, run shape) -> the runs that move together.
    collected: dict[tuple[int, int, RunShape], list[_Run]] = {}

    # Rows both sides lay out identically move whole, padding included. The
    # decision is per row, not per component: several components share one,
    # and moving each separately would leave the bytes between them stale.
    whole_rows: dict[tuple[int, int, int], bool] = {}
    for component in matched:
        here, there = local_placements[component], peer_placements[component]
        # Per group as well as per row: layers of different cache groups may
        # be overlaid on one row, and one of them being split must not stop
        # another from moving whole.
        key = (here.row_base_addr, there.row_base_addr, group_of_layer[component[0]])
        agree = bool(here.row_bytes) and here.identical_to(there)
        whole_rows[key] = whole_rows.get(key, True) and agree

    emitted_whole: set[tuple[int, int, int, int]] = set()
    whole_groups: set[int] = set()
    for component in matched:
        here = local_placements[component]
        there = peer_placements[component]
        group = group_of_layer[component[0]]
        shapes = enumerate_alignments(
            here.positions, here.sequence.run, there.positions, there.sequence.run
        )
        exchanges = plan_shard_exchange(
            local_shards_per_rank=here.shards,
            local_tensor_parallel_size=local_tensor_parallel_size,
            local_tensor_parallel_rank=local_tensor_parallel_rank,
            peer_shards_per_rank=there.shards,
            peer_tensor_parallel_size=peer_tensor_parallel_size,
            receiving=receiving,
            peer_decode_context_parallel_size=peer_decode_context_parallel_size,
            local_decode_context_parallel_rank=local_decode_context_parallel_rank,
            local_decode_context_parallel_size=local_decode_context_parallel_size,
        )
        # A row only moves whole when this rank exchanges all of it with a
        # single peer rank. A component split across peers is moved shard by
        # shard, because the bytes between shards belong to the other peer.
        moves_whole = (
            whole_rows.get((here.row_base_addr, there.row_base_addr, group))
            and len(exchanges) == 1
            and exchanges[0].local_shard.count == here.shards
        )
        for exchange in exchanges:
            if moves_whole:
                # Both sides lay the row out alike, so it moves entire --
                # padding included. One run per sub-array, emitted once for
                # the row however many components share it.
                whole_groups.add(group)
                shape = (0, 0, here.sequence.positions)
                # Layers of different cache groups may be overlaid on one
                # row; each group still needs its own descriptors.
                seen = (
                    here.row_base_addr,
                    there.row_base_addr,
                    exchange.peer_tensor_parallel_rank,
                    group,
                )
                if seen in emitted_whole:
                    continue
                emitted_whole.add(seen)
                bucket = collected.setdefault(
                    (exchange.peer_tensor_parallel_rank, group, shape), []
                )
                for row in range(here.rows):
                    bucket.append(
                        _Run(
                            local_addr=here.row_base_addr + row * here.row_stride,
                            peer_addr=there.row_base_addr + row * there.row_stride,
                            nbytes=here.row_bytes,
                            local_stride=here.block_stride,
                            peer_stride=there.block_stride,
                            local_blocks=here.num_blocks,
                            peer_blocks=there.num_blocks,
                            peer_device=there.device_id,
                            local_host=here.mem_type == "DRAM",
                        )
                    )
                continue
            for shape in shapes:
                local_start, peer_start, length = shape
                bucket = collected.setdefault(
                    (exchange.peer_tensor_parallel_rank, group, shape), []
                )
                # One run per shard; adjacent shards merge below.
                for offset in range(exchange.local_shard.count):
                    local_addr = here.address(
                        0, local_start, exchange.local_shard.start + offset
                    )
                    peer_addr = there.address(
                        0, peer_start, exchange.peer_shard.start + offset
                    )
                    nbytes = length * here.content_bytes
                    # A descriptor that leaves the component's own memory
                    # would read or write another request's KV. Refuse to
                    # prepare it rather than discover it at transfer time.
                    if not _within(here, local_addr, nbytes):
                        raise ValueError(
                            f"{component[0]}/{component[1]}: a run of {nbytes} "
                            f"bytes at {local_addr:#x} leaves this component's "
                            f"{here.num_blocks} blocks from {here.base_addr:#x}"
                        )
                    if not _within(there, peer_addr, nbytes):
                        raise ValueError(
                            f"{component[0]}/{component[1]}: a run of {nbytes} "
                            f"bytes at {peer_addr:#x} leaves the peer's "
                            f"{there.num_blocks} blocks from {there.base_addr:#x}"
                        )
                    bucket.append(
                        _Run(
                            local_addr=local_addr,
                            peer_addr=peer_addr,
                            nbytes=nbytes,
                            local_stride=here.block_stride,
                            peer_stride=there.block_stride,
                            # Separate index spaces: each side's row must
                            # span its own blocks, or a block id past the
                            # shorter one spills into the next row.
                            local_blocks=here.num_blocks,
                            peer_blocks=there.num_blocks,
                            peer_device=there.device_id,
                            local_host=here.mem_type == "DRAM",
                        )
                    )

    local_rows: list[list[int]] = []
    local_host: list[bool] = []
    peer_rows: dict[int, list[list[int]]] = {}
    starts: dict[int, dict[ExchangeKey, tuple[np.ndarray, np.ndarray]]] = {}

    for (peer_rank, group, shape), runs in collected.items():
        merged = _coalesce(runs)
        peer_bucket = peer_rows.setdefault(peer_rank, [])
        local_first: list[int] = []
        peer_first: list[int] = []
        for run in merged:
            local_first.append(sum(row[4] for row in local_rows))
            peer_first.append(sum(row[4] for row in peer_bucket))
            local_rows.append(
                [
                    run.local_addr,
                    run.nbytes,
                    # Host memory has no device ordinal of its own.
                    0 if run.local_host else device_id,
                    run.local_stride,
                    run.local_blocks,
                ]
            )
            local_host.append(run.local_host)
            peer_bucket.append(
                [
                    run.peer_addr,
                    run.nbytes,
                    run.peer_device,
                    run.peer_stride,
                    run.peer_blocks,
                ]
            )
        starts.setdefault(peer_rank, {})[group, shape] = (
            np.array(local_first, dtype=np.int32),
            np.array(peer_first, dtype=np.int32),
        )

    def rows_to_descs(rows: list[list[int]]) -> np.ndarray:
        return (
            np.array(rows, dtype=np.uint64)
            if rows
            else np.empty((0, 5), dtype=np.uint64)
        )

    return PreparedExchange(
        local_descs=rows_to_descs(local_rows),
        local_host=np.array(local_host, dtype=np.bool_),
        peer_descs={rank: rows_to_descs(rows) for rank, rows in peer_rows.items()},
        starts=starts,
        whole_groups=whole_groups,
    )


def request_indices(
    prepared: PreparedExchange,
    peer_tensor_parallel_rank: int,
    runs: Sequence[tuple[int, RunShape, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Descriptor indices for a request's paired runs with one peer rank.

    Each run names the cache group, the shape of the run, and the block each
    side holds it in. One broadcast add per run; no geometry.
    """
    local: list[np.ndarray] = []
    peer: list[np.ndarray] = []
    for group, shape, local_block, peer_block in runs:
        found = prepared.lookup(peer_tensor_parallel_rank, (group, shape))
        if found is None:
            raise ValueError(
                f"cache group {group}: no descriptors were prepared for "
                f"{shape[2]} positions at {shape[0]} here / {shape[1]} on peer "
                f"rank {peer_tensor_parallel_rank}; the engines disagree on "
                "geometry"
            )
        local.append(found[0] + np.int32(local_block))
        peer.append(found[1] + np.int32(peer_block))
    if not local:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    return np.concatenate(local), np.concatenate(peer)
