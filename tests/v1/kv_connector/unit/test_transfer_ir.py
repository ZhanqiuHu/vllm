# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Position-space pairing for KV transfer.

The connector used to compute "which positions still need bytes" in three
places that disagreed, and to branch on the spec's class to do it. These tests
pin the replacement: every one of those cases is a `PositionMap`, and one
`pair_positions` call serves all of them.

The failure being guarded against is a transfer that succeeds and writes the
wrong bytes — pairing block *lists* by position in the list is only correct
when both lists start at the same request position, which is false after a
prefix cache hit, for a sliding window, and under DCP.
"""

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.transfer_ir import (
    PositionMap,
    alignment_period,
    enumerate_alignments,
    pair_positions,
    paired_slots,
    split_runs,
    unwritten_spans,
)


def paired_positions(
    local: PositionMap, remote: PositionMap, span: range
) -> list[tuple[int, int]]:
    """(local position, remote position) of every position the pairing moves.

    Both sides must name the same position, or the transfer writes a token's
    KV into another token's slot.
    """
    out = []
    for p in pair_positions(local, remote, span):
        local_base = local.slot_span(p.local_slot).start + p.local_offset
        remote_base = remote.slot_span(p.remote_slot).start + p.remote_offset
        out += [(local_base + i, remote_base + i) for i in range(p.length)]
    return out


class TestPositionMap:
    def test_locate_inverts_slot_span(self):
        """Every position a slot spans locates back to that slot."""
        m = PositionMap(origin=3 * 16, stride=2, units=16, count=4)
        for slot in range(m.count):
            for offset, position in enumerate(m.slot_span(slot)):
                assert m.locate(position) == (slot, offset)

    def test_locate_misses_positions_before_origin(self):
        """A prefix cache hit leaves the earlier positions with no slot."""
        m = PositionMap(origin=2 * 16, stride=1, units=16, count=3)
        assert m.locate(31) is None
        assert m.locate(32) == (0, 0)

    def test_locate_misses_other_dcp_ranks_blocks(self):
        """Under DCP a rank holds every stride-th block, not a contiguous run."""
        m = PositionMap(origin=1 * 16, stride=4, units=16, count=2)
        assert m.locate(16) == (0, 0)
        assert m.locate(32) is None
        assert m.locate(80) == (1, 0)

    def test_covered_merges_adjacent_slots(self):
        """Contiguous slots report one range, so callers do not see blocks."""
        m = PositionMap(origin=0, stride=1, units=16, count=4)
        assert m.covered(range(0, 64)) == [range(0, 64)]

    def test_covered_splits_under_dcp(self):
        """Strided slots cannot merge: the gaps belong to other ranks."""
        m = PositionMap(origin=0, stride=2, units=16, count=3)
        assert m.covered(range(0, 96)) == [
            range(0, 16),
            range(32, 48),
            range(64, 80),
        ]

    @pytest.mark.parametrize("field", ["stride", "units", "count", "origin"])
    def test_rejects_nonsense_at_construction(self, field):
        """An unsupported combination fails at setup, not mid-transfer."""
        kwargs = dict(origin=0, stride=1, units=16, count=1)
        kwargs[field] = -1
        with pytest.raises(ValueError):
            PositionMap(**kwargs)


class TestPairingCases:
    """One call site, one primitive, for every case the connector branched on."""

    def test_aligned_lists_pair_identically(self):
        """Baseline: both sides hold the whole request from position 0."""
        side = PositionMap(origin=0, stride=1, units=16, count=4)
        assert paired_positions(side, side, range(0, 64)) == [(p, p) for p in range(64)]

    def test_prefix_cache_hit_shifts_only_the_local_list(self):
        """D holds the uncomputed suffix; P holds the whole prompt.

        Indexing both lists from 0 would pair position 32 with P's block 2
        instead of block 0 — the bug this IR exists to remove.
        """
        local = PositionMap(origin=2 * 16, stride=1, units=16, count=2)
        remote = PositionMap(origin=0, stride=1, units=16, count=4)
        assert paired_positions(local, remote, range(32, 64)) == [
            (p, p) for p in range(32, 64)
        ]

    def test_sliding_window_pairs_the_window_not_the_prefix(self):
        """SWA keeps the in-window tail; the window is an origin, not a case."""
        local = PositionMap(origin=4 * 16, stride=1, units=16, count=2)
        remote = PositionMap(origin=4 * 16, stride=1, units=16, count=2)
        assert paired_positions(local, remote, range(64, 96)) == [
            (p, p) for p in range(64, 96)
        ]

    def test_dcp_rank_pairs_only_its_own_blocks(self):
        """A DCP rank holds every dcp_size-th block; the rest are peers'."""
        local = PositionMap(origin=1 * 16, stride=2, units=16, count=2)
        remote = PositionMap(origin=0, stride=1, units=16, count=4)
        moved = paired_positions(local, remote, range(0, 64))
        assert moved == [(p, p) for p in list(range(16, 32)) + list(range(48, 64))]

    def test_ssm_state_slot_is_one_unit(self):
        """A recurrent state is a whole slot: units=1, no token arithmetic."""
        local = PositionMap(origin=0, stride=1, units=1, count=1)
        remote = PositionMap(origin=0, stride=1, units=1, count=1)
        assert paired_positions(local, remote, range(0, 1)) == [(0, 0)]

    def test_heterogeneous_block_size_pairs_by_position(self):
        """P blocks 16 tokens, D blocks 64. No ratio, no kernel block id."""
        local = PositionMap(origin=0, stride=1, units=64, count=1)
        remote = PositionMap(origin=0, stride=1, units=16, count=4)
        assert paired_positions(local, remote, range(0, 64)) == [
            (p, p) for p in range(64)
        ]

    def test_heterogeneous_block_size_splits_runs_at_both_boundaries(self):
        """Each span must be contiguous on both sides to lower to one desc."""
        local = PositionMap(origin=0, stride=1, units=64, count=1)
        remote = PositionMap(origin=0, stride=1, units=16, count=4)
        spans = pair_positions(local, remote, range(0, 64))
        assert [(s.local_offset, s.remote_offset, s.length) for s in spans] == [
            (0, 0, 16),
            (16, 0, 16),
            (32, 0, 16),
            (48, 0, 16),
        ]

    def test_hetero_block_size_with_prefix_hit(self):
        """The two mechanisms compose without a combined code path."""
        local = PositionMap(origin=1 * 64, stride=1, units=64, count=1)
        remote = PositionMap(origin=4 * 16, stride=1, units=16, count=4)
        assert paired_positions(local, remote, range(64, 128)) == [
            (p, p) for p in range(64, 128)
        ]


class TestSpanIsAuthoritative:
    def test_span_clips_both_sides(self):
        """The transfer span is the single coverage authority."""
        side = PositionMap(origin=0, stride=1, units=16, count=4)
        assert paired_positions(side, side, range(8, 40)) == [
            (p, p) for p in range(8, 40)
        ]

    def test_empty_span_moves_nothing(self):
        """A full local hit is notify-only, not an empty transfer."""
        side = PositionMap(origin=0, stride=1, units=16, count=4)
        assert pair_positions(side, side, range(0, 0)) == []

    def test_positions_the_peer_lacks_are_skipped_not_guessed(self):
        """P sent fewer blocks than D allocated: move what exists."""
        local = PositionMap(origin=0, stride=1, units=16, count=4)
        remote = PositionMap(origin=0, stride=1, units=16, count=2)
        assert paired_positions(local, remote, range(0, 64)) == [
            (p, p) for p in range(32)
        ]


class TestUnwrittenSpans:
    def test_tail_the_peer_could_not_fill_is_reported(self):
        """Allocated but unwritten bytes hold another request's KV."""
        local = PositionMap(origin=0, stride=1, units=16, count=4)
        remote = PositionMap(origin=0, stride=1, units=16, count=2)
        span = range(0, 64)
        paired = pair_positions(local, remote, span)
        assert unwritten_spans(local, span, paired) == [range(32, 64)]

    def test_fully_covered_transfer_leaves_nothing(self):
        side = PositionMap(origin=0, stride=1, units=16, count=4)
        span = range(0, 64)
        assert unwritten_spans(side, span, pair_positions(side, side, span)) == []

    def test_positions_this_rank_does_not_own_are_not_zeroed(self):
        """Another DCP rank fills the gaps; zeroing them corrupts its KV."""
        local = PositionMap(origin=0, stride=2, units=16, count=2)
        remote = PositionMap(origin=0, stride=1, units=16, count=4)
        span = range(0, 64)
        paired = pair_positions(local, remote, span)
        assert unwritten_spans(local, span, paired) == []


class TestMatchesTheCodeItReplaces:
    """`PositionMap` must reproduce `transfer_block_positions` exactly.

    That helper is today's only correct account of where a rank's blocks sit in
    a request. If the new primitive disagrees anywhere, the rewrite silently
    moves KV to the wrong place under DCP.
    """

    @pytest.mark.parametrize("dcp_size,dcp_rank", [(1, 0), (2, 0), (2, 1), (4, 3)])
    @pytest.mark.parametrize("per_block", [1, 2, 4])
    @pytest.mark.parametrize("num_computed", [0, 1, 5])
    @pytest.mark.parametrize("num_transfer_blocks", [1, 3, 8])
    def test_agrees_with_transfer_block_positions(
        self, dcp_size, dcp_rank, per_block, num_computed, num_transfer_blocks
    ):
        from vllm.distributed.kv_transfer.kv_connector.utils import (
            transfer_block_positions,
        )

        expected = transfer_block_positions(
            num_transfer_blocks,
            per_block,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            num_computed_blocks=num_computed,
        )
        m = PositionMap.for_slots(
            units=per_block,
            dcp_sharded=True,
            count=-(-num_transfer_blocks // per_block),
            first_block=num_computed,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        actual = [
            m.slot_span(slot).start + offset
            for slot in range(m.count)
            for offset in range(m.units)
        ][:num_transfer_blocks]
        assert actual == expected.tolist()


class TestBuiltFromSpecDeclarations:
    """The map is built from what a spec declares, never from its class.

    `KVCacheSpec.num_states` and `KVCacheSpec.dcp_sharded` already exist and
    are already read by the Mooncake and MoriIO connectors; only NIXL still
    type-tests for the same facts. These use real spec objects, so a new cache
    type that sets the declarations correctly is carried with no new branch.
    """

    @staticmethod
    def attention_spec(block_size=16, **kw):
        import torch

        from vllm.v1.kv_cache_interface import AttentionSpec

        return AttentionSpec(
            block_size=block_size,
            num_kv_heads=8,
            head_size=64,
            dtype=torch.bfloat16,
            **kw,
        )

    def test_attention_units_are_tokens_per_block(self):
        spec = self.attention_spec(block_size=32)
        m = PositionMap.for_slots(
            units=spec.num_states, dcp_sharded=spec.dcp_sharded, count=2
        )
        assert m.units == 32
        assert m.slot_span(0) == range(0, 32)

    def test_compressed_mla_units_follow_tokens_per_state(self):
        """DSv4 packs several tokens into one state; positions are states."""
        spec = self.attention_spec(block_size=64, tokens_per_state=4)
        assert spec.num_states == 16
        m = PositionMap.for_slots(
            units=spec.num_states, dcp_sharded=spec.dcp_sharded, count=1
        )
        assert m.slot_span(0) == range(0, 16)

    def test_recurrent_state_is_a_single_unit(self):
        import torch

        from vllm.v1.kv_cache_interface import MambaSpec

        spec = MambaSpec(block_size=16, shapes=((4, 8),), dtypes=(torch.float32,))
        assert spec.num_states == 1
        assert spec.dcp_sharded is False
        m = PositionMap.for_slots(
            units=spec.num_states,
            dcp_sharded=spec.dcp_sharded,
            count=1,
            dcp_size=4,
            dcp_rank=2,
        )
        # Declared not sharded: DCP must not stride it, whatever the rank.
        assert (m.origin, m.stride, m.units) == (0, 1, 1)

    def test_attention_declares_itself_dcp_sharded(self):
        spec = self.attention_spec()
        assert spec.dcp_sharded is True
        m = PositionMap.for_slots(
            units=spec.num_states,
            dcp_sharded=spec.dcp_sharded,
            count=2,
            first_block=1,
            dcp_size=4,
            dcp_rank=2,
        )
        # An origin is a position: block (2 + 1 * 4) of 16 tokens each.
        assert (m.origin, m.stride) == ((2 + 1 * 4) * spec.num_states, 4)

    def test_prefix_hit_without_dcp_shifts_origin_only(self):
        spec = self.attention_spec()
        m = PositionMap.for_slots(
            units=spec.num_states,
            dcp_sharded=spec.dcp_sharded,
            count=2,
            first_block=3,
        )
        assert (m.origin, m.stride) == (3 * spec.num_states, 1)


class TestReplacesApplyPrefixCaching:
    """Position pairing must reproduce `_apply_prefix_caching` exactly.

    That function end-trims P's block list to D's length. It is correct only
    because both lists end at the same token; the position map says so
    explicitly instead. Proving equivalence here is what makes deleting it
    safe, rather than discovering the difference on a cluster.
    """

    @staticmethod
    def end_trim(decode_ids: list[int], prefill_ids: list[int]) -> list[int]:
        """`_apply_prefix_caching`, non-Mamba branch, for one group."""
        assert len(decode_ids) <= len(prefill_ids)
        if len(decode_ids) < len(prefill_ids):
            return prefill_ids[-len(decode_ids) :]
        return prefill_ids

    @pytest.mark.parametrize("total_blocks", [1, 2, 5, 9])
    @pytest.mark.parametrize("hit_blocks", [0, 1, 3])
    @pytest.mark.parametrize("units", [1, 16, 64])
    def test_agrees_with_end_trim(self, total_blocks, hit_blocks, units):
        if hit_blocks >= total_blocks:
            pytest.skip("a full hit is notify-only, not a transfer")
        remote_ids = list(range(100, 100 + total_blocks))
        local_ids = list(range(200, 200 + total_blocks - hit_blocks))

        local = PositionMap.for_slots(
            units=units, dcp_sharded=False, count=len(local_ids), first_block=hit_blocks
        )
        remote = PositionMap.for_slots(
            units=units, dcp_sharded=False, count=len(remote_ids)
        )
        span = range(hit_blocks * units, total_blocks * units)
        li, ri = paired_slots(pair_positions(local, remote, span))

        assert [local_ids[i] for i in li] == local_ids
        assert [remote_ids[i] for i in ri] == self.end_trim(local_ids, remote_ids)


class TestRunsAreCutAtTheInnermostAxis:
    """A block's positions may be spread over several axes of a component's
    view, and only the innermost may be crossed freely. Pairing works in
    positions; `split_runs` is the single step that knows otherwise.

    Nothing here is attention-specific: the run length is a declared number,
    so a recurrent state (run 1) and a split attention block (run 16) take
    the same path.
    """

    def test_run_is_cut_at_the_local_bound(self):
        spans = pair_positions(
            PositionMap(0, 1, 64, 1), PositionMap(0, 1, 64, 1), range(64)
        )
        assert [s.length for s in spans] == [64]
        assert [s.alignment for s in split_runs(spans, 16, 64)] == [
            (0, 0, 16),
            (16, 16, 16),
            (32, 32, 16),
            (48, 48, 16),
        ]

    def test_run_is_cut_by_whichever_side_bounds_first(self):
        spans = pair_positions(
            PositionMap(0, 1, 64, 1), PositionMap(0, 1, 64, 1), range(64)
        )
        assert [s.length for s in split_runs(spans, 32, 16)] == [16] * 4

    def test_no_cut_when_the_block_is_one_run(self):
        spans = pair_positions(
            PositionMap(0, 1, 16, 2), PositionMap(0, 1, 16, 2), range(32)
        )
        assert split_runs(spans, 16, 16) == list(spans)

    def test_a_single_state_needs_no_cutting(self):
        """A recurrent cache: one position per block, run of 1."""
        spans = pair_positions(
            PositionMap(0, 1, 1, 1), PositionMap(0, 1, 1, 1), range(1)
        )
        assert [s.alignment for s in split_runs(spans, 1, 1)] == [(0, 0, 1)]

    def test_cutting_preserves_every_position(self):
        spans = pair_positions(
            PositionMap(0, 1, 48, 4), PositionMap(0, 1, 32, 6), range(192)
        )
        assert sum(s.length for s in split_runs(spans, 16, 8)) == 192


class TestRunShapesAreKnownBeforeAnyRequest:
    """Descriptors are prepared once, so every run shape a request can ask
    for must be enumerable at handshake."""

    @pytest.mark.parametrize(
        "local_positions,local_run,peer_positions,peer_run",
        [(16, 16, 16, 16), (64, 16, 16, 16), (16, 16, 64, 16), (64, 64, 16, 16)],
    )
    def test_enumeration_covers_every_request(
        self, local_positions, local_run, peer_positions, peer_run
    ):
        known = set(
            enumerate_alignments(local_positions, local_run, peer_positions, peer_run)
        )
        period = alignment_period(local_positions, peer_positions)
        for first_block in range(3):
            # Each side starts at a block boundary of its own, which is
            # what a prefix hit leaves and what the enumeration assumes.
            spans = pair_positions(
                PositionMap(first_block * local_positions, 1, local_positions, 8),
                PositionMap(first_block * peer_positions, 1, peer_positions, 8),
                range(
                    first_block * max(local_positions, peer_positions),
                    first_block * max(local_positions, peer_positions) + period * 2,
                ),
            )
            for span in split_runs(spans, local_run, peer_run):
                assert span.alignment in known

    def test_enumeration_stays_small(self):
        """Heterogeneous 64/16 needs four shapes, not one per block."""
        assert len(enumerate_alignments(64, 16, 16, 16)) == 4

    def test_a_single_state_has_one_shape(self):
        assert enumerate_alignments(1, 1, 1, 1) == [(0, 0, 1)]


class TestSpansStayOnPreparedShapes:
    """Every run a request asks for must be a shape the handshake prepared.

    The scheduler states a span in tokens, so it can end part way through a
    block -- a prompt shorter than one does. Descriptors cannot: their
    shapes are laid out once, before any request. A block holding a wanted
    position therefore moves whole.
    """

    @staticmethod
    def clipped_stop(local, peer, wanted):
        from math import gcd

        start = max(local.start, peer.start, wanted.start)
        grain = gcd(local.units, peer.units)
        length = max(0, wanted.stop - start)
        return start, min(local.stop, peer.stop, start + -(-length // grain) * grain)

    @pytest.mark.parametrize(
        "local_units,peer_units,count,wanted_stop",
        [
            # A prompt shorter than a block: the block still moves whole.
            (16, 16, 1, 10),
            (16, 16, 2, 20),
            # Heterogeneous block sizes: the span may end on the finer
            # side's boundary, which both sides can address.
            (8, 4, 2, 4),
            (4, 8, 2, 4),
            # A single state.
            (1, 1, 1, 1),
        ],
    )
    def test_a_token_span_never_asks_for_an_unprepared_run(
        self, local_units, peer_units, count, wanted_stop
    ):
        local = PositionMap(origin=0, stride=1, units=local_units, count=count)
        peer = PositionMap(origin=0, stride=1, units=peer_units, count=count)
        run = min(local_units, peer_units)
        known = set(enumerate_alignments(local_units, run, peer_units, run))
        start, stop = self.clipped_stop(local, peer, range(0, wanted_stop))
        spans = pair_positions(local, peer, range(start, stop))
        for cut in split_runs(spans, run, run):
            assert cut.alignment in known
        # And the whole of what was asked for still moves.
        assert stop >= min(wanted_stop, local.stop, peer.stop)
