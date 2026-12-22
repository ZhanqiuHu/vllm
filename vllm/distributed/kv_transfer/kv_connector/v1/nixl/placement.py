# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where a component's bytes are.

A transfer needs exactly one thing from memory: for a component, a block, a
position and a shard, the byte address. How the engine allocated its caches
-- pools, shared tensors, which layers sit in which array -- is a
registration detail and does not reach this path.

A component's sequence axis may be spread over more than one axis of its
view. That is not a special case and it has no name here: `SequenceAxes` is a
mixed-radix index, and a position decomposes across it. A cache whose block
is one flat run of positions declares one axis; a cache whose block is split
declares two; a cache holding a single whole state declares an axis of
extent one. The connector walks strides and never asks why there are two.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import prod

import torch

from vllm.v1.kv_cache_interface import ComponentMeta

# A component's identity across engines: the layer it belongs to and its
# name within that layer's page ("k", "v", "conv", "", ...).
ComponentKey = tuple[str, str]

__all__ = [
    "ComponentPlacement",
    "SequenceAxes",
    "SerializedPlacement",
    "deserialize_placements",
    "serialize_placements",
]


@dataclass(frozen=True, slots=True)
class SequenceAxes:
    """How a position indexes into one block's bytes.

    `axes` is `(extent, stride)` per axis, outermost first. The innermost
    axis is the only one a run may cross freely, so it bounds every
    descriptor.
    """

    axes: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.axes:
            raise ValueError("a component needs at least one sequence axis")
        if any(extent < 1 or stride < 0 for extent, stride in self.axes):
            raise ValueError(f"malformed sequence axes: {self.axes}")

    @property
    def positions(self) -> int:
        """Positions one block holds."""
        return prod(extent for extent, _ in self.axes)

    @property
    def run(self) -> int:
        """Positions addressable without leaving the innermost axis."""
        return self.axes[-1][0]

    @property
    def step(self) -> int:
        """Bytes between consecutive positions inside a run."""
        return self.axes[-1][1]

    def offset(self, position: int) -> int:
        """Byte offset of a position within its block."""
        if not 0 <= position < self.positions:
            raise ValueError(f"position {position} outside block of {self.positions}")
        offset = 0
        for extent, stride in reversed(self.axes):
            position, within = divmod(position, extent)
            offset += within * stride
        return offset


@dataclass(frozen=True, slots=True)
class ComponentPlacement:
    """One component's bytes across every block this engine allocated."""

    meta: ComponentMeta
    sequence: SequenceAxes
    base_addr: int
    block_stride: int
    num_blocks: int
    device_id: int
    mem_type: str
    # The sub-array this component sits in: where it starts and how many
    # bytes it spans. Components of a layer share one, and a block the two
    # sides lay out identically moves whole across it, padding included.
    row_base_addr: int = 0
    row_bytes: int = 0
    row_stride: int = 0

    def __post_init__(self) -> None:
        if self.num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {self.num_blocks}")

    @property
    def positions(self) -> int:
        return self.sequence.positions

    @property
    def shards(self) -> int:
        return self.meta.shards

    @property
    def shard_stride(self) -> int:
        return self.meta.meta_tensor.stride(self.meta.tp_shard_dim)

    @property
    def content_bytes(self) -> int:
        """Bytes of one position of one shard: the unit of meaning."""
        return self.meta.meta_tensor.nbytes // (self.shards * self.meta.positions)

    @property
    def run(self) -> int:
        """Positions one descriptor can cover.

        A descriptor names `length * content_bytes` contiguous bytes, so a
        run may only cross the innermost sequence axis when consecutive
        positions actually abut. They do not in a token-major layout, where
        the next position sits a whole row of heads away, nor wherever a
        page pads between positions: there each position is its own
        descriptor.
        """
        return self.sequence.run if self.sequence.step == self.content_bytes else 1

    @property
    def rows(self) -> int:
        """Sub-arrays a block is split into."""
        return self.sequence.positions // self.sequence.run

    def identical_to(self, other: ComponentPlacement) -> bool:
        """Whether the two sides hold this component byte for byte alike.

        Only then may its block move whole: the bytes no component claims
        are padding, and they only land correctly if both sides pad the
        same way.
        """
        return (
            self.meta.meta_tensor.shape == other.meta.meta_tensor.shape
            and self.meta.meta_tensor.stride() == other.meta.meta_tensor.stride()
            and self.sequence.axes == other.sequence.axes
            and self.base_addr - self.row_base_addr
            == other.base_addr - other.row_base_addr
            and self.row_bytes == other.row_bytes
            and self.block_stride == other.block_stride
        )

    def address(self, block: int, position: int, shard: int = 0) -> int:
        return (
            self.base_addr
            + block * self.block_stride
            + self.sequence.offset(position)
            + shard * self.shard_stride
        )


@dataclass(frozen=True, slots=True)
class SerializedPlacement:
    """A placement as it crosses the handshake.

    A live view cannot be sent, so the geometry travels as plain numbers and
    is rebuilt on arrival. This is the only form of a placement that is ever
    serialized: locally a component keeps its real tensor.
    """

    layer: str
    component: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    tp_shard_dim: int
    sequence_axes: tuple[tuple[int, int], ...]
    base_addr: int
    block_stride: int
    num_blocks: int
    device_id: int
    mem_type: str
    row_base_addr: int = 0
    row_bytes: int = 0
    row_stride: int = 0


def serialize_placements(
    placements: Mapping[tuple[str, str], ComponentPlacement],
) -> list[SerializedPlacement]:
    return [
        SerializedPlacement(
            layer=layer,
            component=component,
            shape=tuple(placement.meta.meta_tensor.shape),
            strides=tuple(placement.meta.meta_tensor.stride()),
            tp_shard_dim=placement.meta.tp_shard_dim,
            sequence_axes=placement.sequence.axes,
            base_addr=placement.base_addr,
            block_stride=placement.block_stride,
            num_blocks=placement.num_blocks,
            device_id=placement.device_id,
            mem_type=placement.mem_type,
            row_base_addr=placement.row_base_addr,
            row_bytes=placement.row_bytes,
            row_stride=placement.row_stride,
        )
        for (layer, component), placement in placements.items()
    ]


def deserialize_placements(
    serialized: Iterable[SerializedPlacement],
) -> dict[tuple[str, str], ComponentPlacement]:
    """Rebuild a peer's placements, with views on the meta device.

    The tensors carry geometry only: they have no storage and can never be
    read from or written to by mistake.
    """
    empty = torch.empty(0, dtype=torch.int8, device="meta")
    return {
        (entry.layer, entry.component): ComponentPlacement(
            meta=ComponentMeta(
                name=entry.component,
                meta_tensor=empty.as_strided(entry.shape, entry.strides),
                tp_shard_dim=entry.tp_shard_dim,
            ),
            sequence=SequenceAxes(tuple(tuple(a) for a in entry.sequence_axes)),
            base_addr=entry.base_addr,
            block_stride=entry.block_stride,
            num_blocks=entry.num_blocks,
            device_id=entry.device_id,
            mem_type=entry.mem_type,
            row_base_addr=entry.row_base_addr,
            row_bytes=entry.row_bytes,
            row_stride=entry.row_stride,
        )
        for entry in serialized
    }


def match_placements(
    local: Mapping[ComponentKey, ComponentPlacement],
    peer: Mapping[ComponentKey, ComponentPlacement],
    *,
    only: set[str] | None = None,
) -> list[ComponentKey]:
    """The components both engines hold, refusing any that disagree.

    Two engines may differ in block size, TP size and packing and still hold
    the same thing; they may not differ in what a position *is*. A mismatch
    is refused here, at handshake, before a descriptor exists -- the
    alternative is a transfer that succeeds and writes the wrong bytes.

    `only` restricts the match to one pipeline stage's layers.
    """
    matched: list[ComponentKey] = []
    for key, here in local.items():
        there = peer.get(key)
        if there is None or (only is not None and key[0] not in only):
            continue
        if here.meta.dtype != there.meta.dtype:
            raise ValueError(
                f"{key[0]}/{key[1]}: dtype {here.meta.dtype} here, "
                f"{there.meta.dtype} on the peer"
            )
        if here.meta.tp_shard_dim != there.meta.tp_shard_dim:
            raise ValueError(
                f"{key[0]}/{key[1]}: TP shards axis {here.meta.tp_shard_dim} "
                f"here, {there.meta.tp_shard_dim} on the peer"
            )
        if here.content_bytes != there.content_bytes:
            raise ValueError(
                f"{key[0]}/{key[1]}: {here.content_bytes} bytes per position "
                f"per shard here, {there.content_bytes} on the peer"
            )
        matched.append(key)
    return matched
