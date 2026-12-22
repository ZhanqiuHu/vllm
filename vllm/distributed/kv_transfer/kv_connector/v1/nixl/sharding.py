# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which slice of a component this rank exchanges with each peer rank.

Tensor parallelism cuts a component along one declared axis. Two engines may
cut it into different numbers of pieces, and either side may replicate rather
than split. This module answers, for one component, which piece of ours lines
up with which piece of theirs, on which of their ranks.

It is deliberately ignorant of what the component holds. Attention shards by
KV head; a Mamba convolution and recurrent state shard by state channel, or
declare themselves replicated and shard not at all; a linear-attention cache
does whichever its spec says. A cache type that does not exist yet gets the
same treatment, because the only inputs are two shard counts and two
tensor-parallel sizes.

The sequence axis is not involved. Which *positions* move is decided in
`transfer_ir`; this decides which *slice of each position* moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

__all__ = ["Shard", "ShardExchange", "plan_shard_exchange"]


@dataclass(frozen=True, slots=True)
class Shard:
    """The slice of a component one rank moves with one peer rank."""

    start: int
    count: int

    def __post_init__(self) -> None:
        if self.count < 1 or self.start < 0:
            raise ValueError(f"malformed shard {self.start}+{self.count}")


@dataclass(frozen=True, slots=True)
class ShardExchange:
    """One peer rank, and the slices this rank swaps with it."""

    peer_tensor_parallel_rank: int
    local_shard: Shard
    peer_shard: Shard


def plan_shard_exchange(
    *,
    local_shards_per_rank: int,
    local_tensor_parallel_size: int,
    local_tensor_parallel_rank: int,
    peer_shards_per_rank: int,
    peer_tensor_parallel_size: int,
    receiving: bool = True,
    peer_decode_context_parallel_size: int = 1,
    local_decode_context_parallel_rank: int = 0,
    local_decode_context_parallel_size: int = 1,
) -> list[ShardExchange]:
    """Which peer ranks hold our shard of a component, and which slice.

    Both sides are cut into pieces of the largest size that divides both
    declarations, so equal shard counts leave the component whole. Laid out
    in rank order the pieces of a side are the entire component:

        local  TP 2   | rank 0          | rank 1          |
        peer   TP 4   | rank 0 | rank 1 | rank 2 | rank 3 |

    When one side has fewer total pieces it is replicating: every one of its
    ranks holds the same bytes. Direction then matters. A receiver takes one
    copy, from the single peer rank that is its own to read. A sender must
    reach *every* peer rank holding a copy, or the ranks it skipped never get
    their KV. Anything else is refused: an unsupported split must fail at
    handshake, not move the wrong bytes.
    """
    if min(local_shards_per_rank, peer_shards_per_rank) < 1:
        raise ValueError("a component must have at least one shard")
    if not receiving and (
        peer_decode_context_parallel_size != local_decode_context_parallel_size
    ):
        # A sender pairs the two sides' block lists in order, which only
        # names the same positions when both stripe their blocks alike.
        raise NotImplementedError(
            f"Pushing from DCP size {local_decode_context_parallel_size} to "
            f"another DCP size ({peer_decode_context_parallel_size}) would "
            "pair blocks that hold different positions."
        )
    piece = gcd(local_shards_per_rank, peer_shards_per_rank)
    local_pieces_per_rank = local_shards_per_rank // piece
    peer_pieces_per_rank = peer_shards_per_rank // piece
    local_total = local_tensor_parallel_size * local_pieces_per_rank
    peer_total = peer_tensor_parallel_size * peer_pieces_per_rank

    if local_total != peer_total:
        # The side counting more pieces is the one replicating: its surplus
        # pieces are copies of the other side's, not extra content.
        replicating, pieces = (
            ("local", local_pieces_per_rank)
            if local_total > peer_total
            else ("peer", peer_pieces_per_rank)
        )
        if pieces != 1:
            raise ValueError(
                f"this rank holds {local_total} shards of the component and the "
                f"peer {peer_total}; the {replicating} side would have to "
                "replicate, but it splits its own shards across ranks"
            )

    exchanges: list[ShardExchange] = []
    for index in range(local_pieces_per_rank):
        # Where our piece sits among every piece on our side, expressed in
        # the peer's numbering so the two can be compared directly.
        ours = local_tensor_parallel_rank * local_pieces_per_rank + index
        if not receiving and peer_total > local_total:
            # We replicate and they split: every one of their ranks holding
            # a copy of our piece must receive it.
            copies = peer_total // local_total
            targets = [ours * copies + c for c in range(copies)]
        else:
            targets = [ours * peer_total // local_total]
        for theirs in targets:
            peer_rank, peer_index = divmod(theirs, peer_pieces_per_rank)
            if peer_rank >= peer_tensor_parallel_size:
                continue
            # Widen across the peer's DCP ranks holding this shard: they
            # hold different blocks of the request, not copies.
            shared = gcd(
                local_decode_context_parallel_size,
                peer_decode_context_parallel_size,
            )
            for dcp_rank in range(peer_decode_context_parallel_size):
                # The peer's ranks are its shard groups times its DCP ranks;
                # those sharing our blocks each hold a different part of the
                # request, so all of them are read.
                if (dcp_rank - local_decode_context_parallel_rank) % shared:
                    continue
                exchanges.append(
                    ShardExchange(
                        peer_tensor_parallel_rank=(
                            peer_rank * peer_decode_context_parallel_size + dcp_rank
                        ),
                        local_shard=Shard(index * piece, piece),
                        peer_shard=Shard(peer_index * piece, piece),
                    )
                )
    return exchanges
