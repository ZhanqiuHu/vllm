# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What one engine registered, and how two engines match.

Stages 1 and 2 of a transfer. Stage 1 runs once per registration and turns
the engine's KV caches into a `TransferLayout`: the groups, their components,
and the memory they live in. Stage 2 runs once per peer and decides whether
two layouts can move bytes to each other at all.

A layout holds no request, no peer and no rank. It answers "what do I hold",
never "what am I sending". Everything downstream -- shard pairing, descriptor
preparation, per-request addressing -- reads it and never re-derives it.

Matching is by `(layer, component)` name. There is deliberately no link table
and no notion of corresponding group indices: two engines may cut the same
layers into different cache groups, and group ids are used only to index
block tables *after* a match succeeds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vllm.config.utils import hash_factors
from vllm.v1.kv_cache_interface import ComponentMeta

__all__ = [
    "ComponentKey",
    "TransferGroup",
    "TransferLayout",
    "match_components",
]

# A component's identity across engines: the layer it belongs to and its name
# within that layer's page ("k", "v", "conv", "", ...).
ComponentKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class TransferGroup:
    """One block table's worth of layers, and how its blocks are shared out.

    `positions` and `dcp_sharded` are the group spec's own declarations
    (`num_states`, `dcp_sharded`). They are read once here so that no later
    stage has to ask what kind of cache this is.
    """

    group_id: int
    positions: int
    dcp_sharded: bool
    layers: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.positions < 1:
            raise ValueError(
                f"group {self.group_id} declares {self.positions} positions per "
                "block; a block must hold at least one"
            )


@dataclass(frozen=True, slots=True)
class TransferLayout:
    """Everything one engine registered, at one registration generation.

    Rebuilt whenever the caches are registered again (sleep/wake, checkpoint
    restore), which bumps `generation` and invalidates every peer's cached
    copy.
    """

    generation: int
    groups: tuple[TransferGroup, ...]
    components: Mapping[ComponentKey, ComponentMeta]
    group_of_layer: Mapping[str, int]

    @property
    def fingerprint(self) -> str:
        """Hash of what the bytes *mean*, and nothing else.

        Deliberately excludes every extent that parallelism or block size
        scales -- the component's shape carries H (TP) and N (block size), so
        hashing it would refuse heterogeneous TP and heterogeneous block
        size, both of which must keep working. Addresses are excluded for the
        same reason they are excluded from any identity: they say where the
        bytes are, not what they are.
        """
        return hash_factors(
            {
                "components": sorted(
                    (
                        layer,
                        name,
                        str(meta.dtype),
                        meta.tp_shard_dim,
                        # bytes of one position of one shard: the unit of
                        # meaning, invariant under TP and block size.
                        meta.meta_tensor.nbytes // (meta.shards * meta.positions),
                    )
                    for (layer, name), meta in self.components.items()
                ),
                # Not `positions`: it is the group's block size, which the
                # two sides are allowed to differ on.
                "groups": sorted((g.group_id, g.dcp_sharded) for g in self.groups),
            }
        )

    def group_for(self, key: ComponentKey) -> TransferGroup:
        return self.groups[self.group_of_layer[key[0]]]


def match_components(
    local: TransferLayout,
    remote: TransferLayout,
    *,
    partial: bool = False,
) -> list[ComponentKey]:
    """The components both engines hold, as the keys that name them.

    `partial` allows the peer to hold only some of our layers, which is what
    a pipeline-parallel stage does; otherwise a missing layer is an error.
    Components the peer holds and we do not are always skipped: it may be a
    stage of a longer pipeline.

    Raises rather than returning a partial match when two engines disagree
    about what a component *is*. This runs at handshake, before a single
    descriptor exists, because the alternative is a transfer that succeeds
    and writes the wrong bytes.
    """
    matched: list[ComponentKey] = []
    missing: list[ComponentKey] = []
    for key, meta in local.components.items():
        theirs = remote.components.get(key)
        if theirs is None:
            missing.append(key)
            continue
        if meta.dtype != theirs.dtype:
            raise ValueError(
                f"{key[0]}/{key[1]}: dtype {meta.dtype} here, {theirs.dtype} on "
                "the peer; the two do not hold the same thing"
            )
        if meta.tp_shard_dim != theirs.tp_shard_dim:
            raise ValueError(
                f"{key[0]}/{key[1]}: TP shards axis {meta.tp_shard_dim} here, "
                f"{theirs.tp_shard_dim} on the peer"
            )
        ours_per_unit = meta.meta_tensor.nbytes // (meta.shards * meta.positions)
        theirs_per_unit = theirs.meta_tensor.nbytes // (
            theirs.shards * theirs.positions
        )
        if ours_per_unit != theirs_per_unit:
            raise ValueError(
                f"{key[0]}/{key[1]}: {ours_per_unit} bytes per position per shard "
                f"here, {theirs_per_unit} on the peer"
            )
        matched.append(key)
    if missing and not partial:
        raise ValueError(
            f"the peer does not hold {sorted(missing)[:4]}"
            f"{' and more' if len(missing) > 4 else ''}"
        )
    if not matched:
        raise ValueError("the two engines hold no component in common")
    return matched


def match_placements(
    local: Mapping[ComponentKey, object],
    peer: Mapping[ComponentKey, object],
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


def build_layout(
    generation: int,
    groups: Sequence[TransferGroup],
    components: Mapping[ComponentKey, ComponentMeta],
) -> TransferLayout:
    """Assemble a layout and check it is self-consistent.

    Every component must belong to a declared group, and a component's
    positions must divide its group's: a group of 64 token positions may hold
    a component holding 64 positions per block, or 16, but not 48.
    """
    group_of_layer = {
        layer: group.group_id for group in groups for layer in group.layers
    }
    for layer, name in components:
        if layer not in group_of_layer:
            raise ValueError(f"component {layer}/{name} belongs to no transfer group")
    for (layer, name), meta in components.items():
        positions = groups[group_of_layer[layer]].positions
        if positions % meta.positions:
            raise ValueError(
                f"component {layer}/{name} holds {meta.positions} positions per "
                f"block, which does not divide its group's {positions}"
            )
    return TransferLayout(
        generation=generation,
        groups=tuple(groups),
        components=dict(components),
        group_of_layer=group_of_layer,
    )
