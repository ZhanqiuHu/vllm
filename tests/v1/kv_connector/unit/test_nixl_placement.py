# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where a component's bytes are, and which slice of it each rank exchanges.

These pin the two pieces the connector uses instead of asking what kind of
cache it is serving: a position's address, and a shard's counterpart on a
peer. Both must behave identically for attention, a recurrent state, a
linear-attention cache and a type nobody has written yet, so every case here
differs only in declared numbers.
"""

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.placement import (
    ComponentPlacement,
    SequenceAxes,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.sharding import (
    Shard,
    plan_shard_exchange,
)
from vllm.v1.kv_cache_interface import ComponentMeta


def block_view(heads: int, positions: int, content: int) -> torch.Tensor:
    """A `[1, H, N, C]` byte view of one block, densely packed."""
    return torch.empty(0, dtype=torch.int8, device="meta").as_strided(
        (1, heads, positions, content),
        (heads * positions * content, positions * content, content, 1),
    )


class TestSequenceAddressing:
    def test_one_axis_is_a_flat_block(self):
        axes = SequenceAxes(((64, 256),))
        assert axes.positions == 64
        assert axes.run == 64
        assert axes.offset(37) == 37 * 256

    def test_two_axes_address_a_split_block(self):
        """A block spread over sub-arrays that are not adjacent."""
        axes = SequenceAxes(((4, 8192), (16, 256)))
        assert axes.positions == 64
        assert axes.run == 16
        assert axes.offset(37) == 2 * 8192 + 5 * 256

    def test_single_state_is_one_position(self):
        """A recurrent cache holds one whole state per block."""
        axes = SequenceAxes(((1, 0),))
        assert (axes.positions, axes.run, axes.offset(0)) == (1, 1, 0)

    def test_depth_is_not_capped(self):
        """Nothing in the design limits a cache to the two levels attention
        happens to need."""
        axes = SequenceAxes(((2, 100_000), (4, 8192), (16, 256)))
        assert axes.positions == 128
        assert axes.offset(37) == 2 * 8192 + 5 * 256

    def test_position_outside_the_block_is_refused(self):
        with pytest.raises(ValueError, match="outside block"):
            SequenceAxes(((64, 256),)).offset(64)

    def test_empty_axes_are_refused(self):
        with pytest.raises(ValueError, match="at least one"):
            SequenceAxes(())


class TestPlacementMatchesBlockArithmetic:
    """A placement must address exactly where the registration put the bytes.

    Registration lays out `sub_arrays` sub-arrays per block, stride apart;
    the placement folds that into its sequence axes. If the two disagree a
    transfer lands in another request's blocks.
    """

    @pytest.mark.parametrize("sub_arrays", [1, 2, 4])
    @pytest.mark.parametrize("block", [0, 1, 5])
    def test_address_matches_registration_layout(self, sub_arrays, block):
        per_sub, content, heads = 16, 128, 8
        sub_stride = heads * per_sub * content
        view = block_view(heads, per_sub, content)
        placement = ComponentPlacement(
            meta=ComponentMeta("k", view),
            sequence=SequenceAxes(
                (((sub_arrays, sub_stride),) if sub_arrays > 1 else ())
                + ((per_sub, view.stride(2)),)
            ),
            base_addr=4096,
            block_stride=sub_stride * sub_arrays,
            num_blocks=8,
            device_id=0,
            mem_type="VRAM",
        )
        assert placement.positions == sub_arrays * per_sub
        for position in range(placement.positions):
            sub, within = divmod(position, per_sub)
            expected = (
                4096
                + block * sub_stride * sub_arrays
                + sub * sub_stride
                + within * content
            )
            assert placement.address(block, position) == expected

    def test_shard_offset_follows_the_declared_axis(self):
        view = block_view(8, 16, 128)
        placement = ComponentPlacement(
            meta=ComponentMeta("k", view),
            sequence=SequenceAxes(((16, view.stride(2)),)),
            base_addr=0,
            block_stride=view.nbytes,
            num_blocks=4,
            device_id=0,
            mem_type="VRAM",
        )
        assert placement.shards == 8
        assert placement.content_bytes == 128
        assert placement.address(0, 0, shard=3) == 3 * view.stride(1)


class TestShardExchange:
    """Same code for every cache type; only the declared counts differ."""

    def plan(self, local, lsize, lrank, peer, psize):
        return [
            (e.peer_tensor_parallel_rank, e.local_shard, e.peer_shard)
            for e in plan_shard_exchange(
                local_shards_per_rank=local,
                local_tensor_parallel_size=lsize,
                local_tensor_parallel_rank=lrank,
                peer_shards_per_rank=peer,
                peer_tensor_parallel_size=psize,
            )
        ]

    def test_equal_sizes_move_the_component_whole(self):
        assert self.plan(8, 1, 0, 8, 1) == [(0, Shard(0, 8), Shard(0, 8))]

    def test_wider_consumer_takes_its_half_of_one_peer(self):
        """D TP2 rank 1 reads the upper heads from P TP1."""
        assert self.plan(4, 2, 1, 8, 1) == [(0, Shard(0, 4), Shard(4, 4))]

    def test_narrower_consumer_reads_from_every_peer_rank(self):
        assert self.plan(8, 1, 0, 4, 2) == [
            (0, Shard(0, 4), Shard(0, 4)),
            (1, Shard(4, 4), Shard(0, 4)),
        ]

    def test_replicated_state_pairs_one_to_one(self):
        """A cache every rank holds whole: one shard, no splitting."""
        assert self.plan(1, 2, 1, 1, 2) == [(1, Shard(0, 1), Shard(0, 1))]

    def test_replicated_state_against_a_narrower_peer(self):
        assert self.plan(1, 2, 1, 1, 1) == [(0, Shard(0, 1), Shard(0, 1))]

    def test_indivisible_split_is_refused_at_planning(self):
        """Unsupported combinations fail before any byte moves."""
        with pytest.raises(ValueError, match="replicate"):
            self.plan(3, 2, 0, 2, 2)

    def test_every_local_shard_is_exchanged_exactly_once(self):
        """No shard may be dropped: a gap is KV that never arrives."""
        for lsize, lrank, local, peer, psize in [
            (2, 0, 4, 8, 1),
            (2, 1, 4, 8, 1),
            (1, 0, 8, 4, 2),
            (4, 2, 2, 4, 2),
        ]:
            covered = sorted(
                position
                for _, shard, _ in self.plan(local, lsize, lrank, peer, psize)
                for position in range(shard.start, shard.start + shard.count)
            )
            assert covered == list(range(local))


def test_a_run_stops_where_positions_stop_abutting():
    """A descriptor names contiguous bytes, so a run cannot cross a gap.

    In a token-major page the next position of a head sits a whole row of
    heads away. Treating the head's positions as one run would name those
    other heads' bytes, so each position is its own descriptor.
    """
    import torch

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.placement import (
        ComponentPlacement,
        SequenceAxes,
    )
    from vllm.v1.kv_cache_interface import ComponentMeta

    heads, positions, content = 4, 8, 16

    def placement(view, axes):
        return ComponentPlacement(
            meta=ComponentMeta("", view),
            sequence=SequenceAxes(axes),
            base_addr=0,
            block_stride=heads * positions * content,
            num_blocks=4,
            device_id=0,
            mem_type="VRAM",
            row_base_addr=0,
            row_bytes=heads * positions * content,
            row_stride=heads * positions * content,
        )

    head_major = placement(
        torch.empty((1, heads, positions, content), dtype=torch.int8, device="meta"),
        ((positions, content),),
    )
    token_major = placement(
        torch.empty(
            (1, positions, heads, content), dtype=torch.int8, device="meta"
        ).permute(0, 2, 1, 3),
        ((positions, heads * content),),
    )

    # Both describe the same page; only one lays a head's positions end to end.
    assert head_major.content_bytes == token_major.content_bytes == content
    assert head_major.run == positions
    assert token_major.run == 1

    # Whichever way round, every position still resolves to its own bytes.
    for head in range(heads):
        for position in range(positions):
            assert head_major.address(0, position, head) == (
                head * positions * content + position * content
            )
            assert token_major.address(0, position, head) == (
                position * heads * content + head * content
            )
