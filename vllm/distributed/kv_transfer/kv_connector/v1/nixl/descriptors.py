# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shapes a transfer is described in.

An `Alignment` is where a run sits in a block on one side and how long it
is; a `Shard` is the slice of a component one rank exchanges with one peer
rank. Both are decided once at handshake, in `prepare`, and consumed there
when descriptors are laid out.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Alignment", "Shard"]

# Where a run starts in a block and how many positions it covers, on one
# side. The pair of both sides' views of the same run is a `RunShape`.
Alignment = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Shard:
    """The slice of a component one rank moves with one peer rank."""

    start: int
    count: int

    def __post_init__(self) -> None:
        if self.count < 1 or self.start < 0:
            raise ValueError(f"malformed shard {self.start}+{self.count}")
