# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shapes the end-to-end P/D suites put through the connector.

Those suites need two GPUs and a running NIXL, so they cannot run here.
What they exercise, though, is a handful of *shapes*: a prompt shorter
than a block, one that ends exactly on a block boundary and one that ends
just past it; a full and a partial prefix cache hit; the two sides at
different block sizes, different TP sizes, and with DCP on one side only.

This walks the scheduler's span and the worker's pairing over those
shapes and checks the two invariants that a transfer cannot be correct
without:

  * every run asked for is a shape the handshake prepared, because
    descriptors are laid out once and a request only picks indices;
  * both sides of every pair name the same request positions.

A failure here is a wrong-bytes bug the GPU suites would find later, and
more expensively.
"""

import math

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.transfer_ir import (
    PositionMap,
    enumerate_alignments,
    pair_positions,
    split_runs,
)

# (block size on each side). The e2e sweeps run P and D at the same block
# size and, for the hybrid models, at different ones.
BLOCK_SIZES = [(16, 16), (16, 32), (32, 16), (64, 16), (16, 64)]

# Prompt lengths against a 16-token block: shorter than a block, exactly a
# block, one past it, several blocks, and several blocks plus a remainder.
PROMPT_TOKENS = [3, 11, 16, 17, 31, 32, 64, 71]


def _span(wanted_stop: int, start: int, local_units: int, peer_units: int) -> range:
    """The span the worker transfers, as `_paired_runs` derives it.

    The scheduler states a token count; a run cannot end part way through
    a block, so the end rounds out to what both sides can address.
    """
    grain = math.gcd(local_units, peer_units)
    length = max(0, wanted_stop - start)
    return range(start, start + -(-length // grain) * grain)


def _check(local: PositionMap, peer: PositionMap, span: range) -> int:
    """Pair over `span` and return how many positions moved."""
    run = min(local.units, peer.units)
    known = set(enumerate_alignments(local.units, run, peer.units, run))
    moved = 0
    for cut in split_runs(pair_positions(local, peer, span), run, run):
        assert cut.alignment in known, (
            f"run {cut.alignment} was never prepared: local={local} peer={peer}"
        )
        # Both sides must name the same positions, or the transfer writes
        # one token's KV into another token's slot.
        here = local.slot_span(cut.local_slot).start + cut.local_offset
        there = peer.slot_span(cut.remote_slot).start + cut.remote_offset
        assert here == there, f"pair names {here} here and {there} on the peer"
        moved += cut.length
    return moved


@pytest.mark.cpu_test
@pytest.mark.parametrize("local_block,peer_block", BLOCK_SIZES)
@pytest.mark.parametrize("tokens", PROMPT_TOKENS)
def test_a_cold_prompt_of_any_length_moves_whole(local_block, peer_block, tokens):
    """No prefix hit: every token of the prompt arrives."""
    local = PositionMap(0, 1, local_block, -(-tokens // local_block))
    peer = PositionMap(0, 1, peer_block, -(-tokens // peer_block))
    span = _span(tokens, 0, local_block, peer_block)
    moved = _check(local, peer, span)
    assert moved >= tokens, f"only {moved} of {tokens} tokens moved"


@pytest.mark.cpu_test
@pytest.mark.parametrize("local_block,peer_block", BLOCK_SIZES)
@pytest.mark.parametrize("tokens", PROMPT_TOKENS)
def test_a_partial_prefix_hit_moves_the_rest(local_block, peer_block, tokens):
    """One local block already cached: the remaining tokens still arrive."""
    cached = tokens // local_block
    if cached == 0:
        pytest.skip("no whole block to have hit")
    start = cached * local_block
    # The consumer allocated only for what it still needs.
    local = PositionMap(start, 1, local_block, -(-(tokens - start) // local_block))
    peer = PositionMap(0, 1, peer_block, -(-tokens // peer_block))
    moved = _check(local, peer, _span(tokens, start, local_block, peer_block))
    assert moved >= tokens - start


@pytest.mark.cpu_test
def test_a_full_prefix_hit_moves_nothing():
    """The consumer holds the whole prompt: there is nothing to pair."""
    local = PositionMap(0, 1, 16, 0)
    peer = PositionMap(0, 1, 16, 4)
    assert _check(local, peer, range(0, 0)) == 0


@pytest.mark.cpu_test
@pytest.mark.parametrize("peer_dcp", [1, 2, 4])
@pytest.mark.parametrize("local_dcp", [1, 2, 4])
def test_either_side_may_stripe_its_blocks(local_dcp, peer_dcp):
    """DCP on one side, the other, or both: each rank reads its own.

    Together the ranks must cover the request exactly once -- a position
    read twice is a wasted transfer, one read never is missing KV.
    """
    tokens, block = 64, 16
    blocks = tokens // block
    seen: dict[int, int] = {}
    for local_rank in range(local_dcp):
        local = PositionMap.for_slots(
            units=block,
            dcp_sharded=local_dcp > 1,
            count=-(-blocks // local_dcp),
            dcp_size=local_dcp,
            dcp_rank=local_rank,
        )
        for peer_rank in range(peer_dcp):
            peer = PositionMap.for_slots(
                units=block,
                dcp_sharded=peer_dcp > 1,
                count=-(-blocks // peer_dcp),
                dcp_size=peer_dcp,
                dcp_rank=peer_rank,
            )
            span = range(max(local.start, peer.start), min(local.stop, peer.stop))
            run = block
            for cut in split_runs(pair_positions(local, peer, span), run, run):
                here = local.slot_span(cut.local_slot).start + cut.local_offset
                there = peer.slot_span(cut.remote_slot).start + cut.remote_offset
                assert here == there
                for position in range(here, here + cut.length):
                    seen[position] = seen.get(position, 0) + 1
    assert set(seen) == set(range(tokens)), "a position was never read"
    assert set(seen.values()) == {1}, "a position was read more than once"


@pytest.mark.cpu_test
@pytest.mark.parametrize("states_per_block", [1, 2, 4])
def test_a_recurrent_state_moves_whole_however_long_the_prompt(states_per_block):
    """A cache whose position is a state does not follow the token count."""
    local = PositionMap(0, 1, states_per_block, 1)
    peer = PositionMap(0, 1, states_per_block, 1)
    # The scheduler gives such a group one block's worth, not `tokens`.
    moved = _check(local, peer, range(0, states_per_block))
    assert moved == states_per_block
