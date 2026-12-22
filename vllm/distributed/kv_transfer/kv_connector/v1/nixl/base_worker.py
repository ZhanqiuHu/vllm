# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base worker-side logic for the NIXL connector."""

import contextlib
import itertools
import logging
import math
import os
import queue
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from math import gcd
from typing import TYPE_CHECKING, Any, cast

import msgspec
import numpy as np
import regex as re
import torch
import zmq

from vllm.config import get_layers_from_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    EngineTransferInfo,
    TransferTopology,
    byte_view,
    check_compressed_kernel_split,
    expand_block_ids,
    get_current_attn_backends,
    get_current_attn_backends_and_specs,
    kv_postprocess_blksize_and_layout_on_receive,
    kv_postprocess_blksize_on_receive,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    HB_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    ReqId,
    ReqMeta,
    TransferHandle,
    compute_nixl_compatibility_hash,
    get_nixl_compatibility_factors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.placement import (
    ComponentPlacement,
    SequenceAxes,
    deserialize_placements,
    match_placements,
    serialize_placements,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.prepare import (
    PreparedExchange,
    prepare_exchange,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.sharding import (
    plan_shard_exchange,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.transfer_ir import (
    PositionMap,
    pair_positions,
    split_runs,
    unwritten_spans,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    _NIXL_SUPPORTED_DEVICE,
    _is_ssm_spec,
    get_dcp_replicated_group_ids,
    get_representative_spec_type,
    kv_lease_extension,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.validation import (
    check_remote_pp_supported,
    validate_csa_linear_tp_layout,
    validate_push_block_sizes,
    validate_remote_agent_handshake,
    validate_remote_parallel_config,
)
from vllm.distributed.nixl_utils import (
    NixlWrapper,
    check_nixl_version,
    nixl_agent_config,
    nixl_thread_sync_t,
    nixlRemoteDisconnectError,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.network_utils import make_zmq_path
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
)
from vllm.v1.hisparse.runtime import get_hisparse_host_leader_rank
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ComponentMeta,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import _LAYER_DIM_N
from vllm.v1.worker.utils import select_common_block_size

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


# Re-handshake delay bounds for a pull peer whose local metadata keeps getting
# invalidated, eg due to a persistent RDMA fault.
_INVALID_PEER_MIN_BACKOFF_S = 1.0
_INVALID_PEER_MAX_BACKOFF_S = 60.0
_MAX_HYBRID_BLOCK_SPLIT = 128


def _region_sort_key(layer_name: str) -> tuple[tuple[int, int | str], ...]:
    """Sort transfer regions in model-layer order, then by cache name."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in re.split(r"(\d+)", layer_name)
    )


# (remote region, local region, local cache group) of a pair of regions holding
# the same layers. A region shared by several cache groups pairs once per group.
RegionPair = tuple[int, int, int]


# Max slack (s) kept before a remote lease deadline when heartbeating or reading:
# absorbs clock-offset estimation error and notification/read latency.
_KV_BLOCKS_EXPIRY_SAFETY_MARGIN = 5.0


@dataclass(slots=True)
class _LocalDescs:
    """A prepared local desc list and the first desc id of each byte range."""

    handle: int
    starts: dict[tuple[int, int, int, int], int]
    # Mixed device/host regions: the host part, and per desc whether it is
    # host memory and its position in its own list.
    dram_handle: int | None = None
    desc_is_dram: np.ndarray | None = None
    desc_pos: np.ndarray | None = None


@dataclass(slots=True)
class _RemoteStage:
    """The KV regions of one PP stage of a remote engine, paired with this
    worker's regions, and what moves between them. An engine that runs PP=1
    is one stage."""

    pp_rank: int
    # The regions of both sides holding the same layers.
    pairs: list[RegionPair]
    # The local layers that transfers with the stage cover.
    layers: list[str]
    # Number of blocks of each of the stage's regions.
    region_num_blocks: list[int]
    # Remote TP rank -> prepped descriptor list of that rank's paired regions.
    xfer_side_handles: dict[int, int] = field(default_factory=dict)
    # What each pair of regions moves with each remote TP rank:
    #   byte_ranges[k][remote_rank] = [(local_offset, remote_offset, num_bytes)]
    # for the k-th pair of `pairs`, in bytes from the start of a transfer
    # block on each side. A rank that moves none of the pair is left out.
    byte_ranges: list[dict[int, list[tuple[int, int, int]]]] = field(
        default_factory=list
    )
    # Per remote TP rank and cache group, the local and remote first desc id of each
    # range moved at the group's blocks: e.g. FA group 0 over 2 layers of 1000 blocks
    # + SSM group 1 over 1 layer's conv and ssm views of 100 state blocks:
    #   descs: | L0 0..999 | L1 0..999 | conv 0..99 | ssm 0..99 |
    #   desc_starts[rank] = {0: [0, 1000], 1: [2000, 2100]}
    # so a request's block_ids [[7, 8], [4]] read descs
    #   group 0: [0, 1000][:, None] + [7, 8] -> [7, 8, 1007, 1008]
    #   group 1: [2000, 2100][:, None] + [4] -> [2004, 2104]
    # in one add per group, with nothing computed per request.
    desc_starts: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = field(
        default_factory=dict
    )
    # Local desc list covering this stage's byte ranges.
    local_descs: _LocalDescs | None = None
    # Everything fixed with this peer at handshake: which run shapes exist
    # and where each side's descriptors for them start.
    prepared: PreparedExchange | None = None
    # The peer this stage belongs to.
    engine_id: EngineId = ""
    # The peer's placements, kept so a request can read both sides'
    # geometry without going back to the handshake message.
    peer_placements: dict[tuple[str, str], ComponentPlacement] = field(
        default_factory=dict
    )


class DeferredBlockRelease:
    """Report requests only after the GPU work queued when they were handed in
    has completed: an event recorded on the current stream, polled with
    Event.query() so nothing blocks.

    With a host-pinned KV cache, a receive that queues post-processing kernels
    (block-size or heterogeneous-attention conversion) is reported done only once
    they finish: the report can free an aborted request's blocks, and a zero-copy
    pull could otherwise land in them while the kernels still run. Blocks of
    finished requests need no guard here: the scheduler frees them only after the
    output of their last step (see KVConnectorBase_V1.has_unordered_loads)."""

    def __init__(self) -> None:
        self._pending: list[tuple[ReqId, torch.cuda.Event]] = []

    def on_step(self, finished: Collection[ReqId]) -> None:
        if not finished:
            return
        event = torch.cuda.Event()
        event.record()
        self._pending.extend((req_id, event) for req_id in finished)

    def ready(self) -> set[ReqId]:
        done = {req_id for req_id, event in self._pending if event.query()}
        if done:
            self._pending = [p for p in self._pending if p[0] not in done]
        return done


class NixlBaseConnectorWorker:
    """Base implementation of Worker side methods shared by pull and push."""

    # Created in __init__ with a host-pinned KV cache (see DeferredBlockRelease).
    deferred_recv_report: DeferredBlockRelease | None = None

    # Transfer mode included in the NIXL compatibility hash so that a push
    # (WRITE) connector and a pull (READ) connector never handshake together.
    # Overridden by NixlPushConnectorWorker.
    _TRANSFER_MODE: str = "pull"

    # Default UCX `num_threads` (kv_connector_extra_config can override it).
    _DEFAULT_NUM_THREADS: int = 4

    # Push additionally supports MLA HMA and packed PP; attention-only HMA
    # pull uses the shared layer pairing without these paths.
    _supports_pp_hma = False

    # Declared for methods defined before __init__ (mypy has-type).
    transfer_tp_size: int
    transfer_tp_rank: int
    _group_spec_types: tuple[type[KVCacheSpec], ...]
    # Where every component's bytes are, rebuilt on each registration. The
    # empty default lets a worker be inspected before it has registered.
    _component_placements: Mapping[tuple[str, str], ComponentPlacement] = {}
    # Likewise: a worker holds no caches until it registers them, and so has
    # no page it could be asked to clear.
    device_kv_caches: dict[str, torch.Tensor] = {}
    _group_dcp_sharded: tuple[bool, ...]
    block_len_per_layer: list[int]
    _physical_blocks_per_group: list[int]
    model_config: Any
    attn_backends: list[Any]
    block_size: int
    num_blocks: int
    pp_size: int
    _has_mamba: bool
    vllm_config: "VllmConfig"
    kv_cache_config: "KVCacheConfig"
    region_members: list[list[str]]
    _layer_specs: dict[str, KVCacheSpec]
    _remote_block_splits: dict[EngineId, int]
    _physical_blocks_per_logical_kv_block: int
    _logical_num_blocks: int

    @property
    def transfer_kv_cache_layout(self) -> str:
        """The layout of the blocks that transfer: the host buffer's, if any."""
        if self.use_host_buffer:
            return self.host_buffer_kv_cache_layout
        return self.kv_cache_layout

    def _run_shapes_by_group(
        self, stage: _RemoteStage
    ) -> dict[int, tuple[int, int, int, int]]:
        """Per cache group, both sides' positions per block and the longest
        run each can address without a break.

        One shape per group: its components share a block table, so they
        share a block size and are cut the same way.
        """
        group_of_layer = self.kv_cache_config.transfer_group_index_by_layer
        if not stage.peer_placements:
            # A peer that advertised no placements is taken to hold what we
            # hold. Matching refuses a peer whose declarations differ, so
            # standing in only happens where there is nothing to compare.
            return {
                group_of_layer[layer]: (
                    here.positions,
                    here.sequence.run,
                    here.positions,
                    here.sequence.run,
                )
                for (layer, _name), here in self._component_placements.items()
                if layer in group_of_layer
            }
        shapes: dict[int, tuple[int, int, int, int]] = {}
        for key, there in stage.peer_placements.items():
            here = self._component_placements.get(key)
            if here is not None:
                shapes.setdefault(
                    group_of_layer[key[0]],
                    (
                        here.positions,
                        here.sequence.run,
                        there.positions,
                        there.sequence.run,
                    ),
                )
        return shapes

    def _paired_runs(
        self, meta: ReqMeta, peer_tensor_parallel_rank: int, stage: _RemoteStage
    ) -> list[tuple[int, tuple[int, int, int], int, int]]:
        """The runs this request moves with one peer rank, for one stage.

        Each side says where its block list sits in the request, pairing
        walks positions, and the result names a run shape and the block each
        side holds it in. A prefix cache hit, a sliding window, DCP striping,
        a single recurrent state and a different block size are parameters of
        those two descriptions, not cases here.
        """
        assert meta.remote is not None and stage.prepared is not None
        peer_info = self.transfer_topo.get_engine_info(meta.remote.engine_id)
        peer_groups = self.remote_group_ids[meta.remote.engine_id]
        computed = meta.local_num_computed_blocks
        runs: list[tuple[int, tuple[int, int, int], int, int]] = []

        exchanges_with = self.source_ranks[meta.remote.engine_id]
        for group, shape in self._run_shapes_by_group(stage).items():
            # A group moves only with the peer ranks holding its shards:
            # a replicated state reaches every rank, a sharded cache does
            # not, and asking the others would name descriptors that were
            # rightly never prepared.
            if peer_tensor_parallel_rank not in exchanges_with[group]:
                continue
            if (
                group in self._dcp_replicated_groups
                and peer_info.remote_dcp_size > 1
                and peer_tensor_parallel_rank
                != self.transfer_tp_rank % peer_info.remote_tp_size
            ):
                # Every DCP rank of the peer holds this group whole. A
                # receiver takes one copy -- the same rule replication
                # follows on the tensor-parallel axis -- so each of our
                # ranks reads the copy on the peer rank at its own place.
                continue
            # A request may name no blocks at all, or none for this group:
            # an empty recv is awaited and reported like any other.
            peer_group = peer_groups[group]
            if group >= len(meta.local_block_ids) or peer_group >= len(
                meta.remote.block_ids
            ):
                continue
            local_blocks = meta.local_block_ids[group]
            peer_blocks = meta.remote.block_ids[peer_group]
            if not len(local_blocks) or not len(peer_blocks):
                continue
            local_positions, local_run, peer_positions, peer_run = shape
            # A group every DCP rank holds whole is not shared out, whatever
            # its spec declares: one rank serves it entire. And a side only
            # stripes its blocks when its own DCP is on, so the two sides
            # answer this separately -- a DCP producer may be read by a
            # consumer that runs none.
            can_share = (
                self._group_dcp_sharded[group]
                and group not in self._dcp_replicated_groups
            )
            local_sharded = can_share and self.dcp_size > 1
            peer_sharded = can_share and peer_info.remote_dcp_size > 1
            # Where our list sits in the request. The scheduler's span says
            # which positions we allocated for, so its first position is our
            # first block's -- in positions, which a prefix counted in whole
            # blocks cannot always express. Without one, fall back to the
            # prefix count.
            wanted = (meta.step_range or {}).get(group)
            if wanted is not None:
                local_map = PositionMap(
                    origin=wanted.start
                    + (self.dcp_rank * local_positions if local_sharded else 0),
                    stride=self.dcp_size if local_sharded else 1,
                    units=local_positions,
                    count=len(local_blocks),
                )
            else:
                local_map = PositionMap.for_slots(
                    units=local_positions,
                    dcp_sharded=local_sharded,
                    count=len(local_blocks),
                    first_block=computed[group] if group < len(computed) else 0,
                    dcp_size=self.dcp_size,
                    dcp_rank=self.dcp_rank,
                )
            peer_map = PositionMap.for_slots(
                units=peer_positions,
                dcp_sharded=peer_sharded,
                count=len(peer_blocks),
                dcp_size=peer_info.remote_dcp_size,
                dcp_rank=peer_tensor_parallel_rank % peer_info.remote_dcp_size,
            )
            stop = min(local_map.stop, peer_map.stop)
            start = max(local_map.start, peer_map.start)
            # A block past the request's last token is still moved whole:
            # descriptor shapes are fixed at handshake, so a run cannot be
            # cut to the token count here. The padding lands in a block this
            # request owns, and `unwritten_pages` clears what no run covered.
            if wanted is not None:
                # Rule 4: the span is the scheduler's to state. The two
                # position maps only bound where the bytes may come from;
                # they do not decide how much of the request is wanted.
                #
                # The end is rounded out to the granularity both sides can
                # address, because run shapes are fixed at handshake: a
                # block holding any wanted position moves whole, and what
                # lies past the request is this engine's own padding. A
                # prompt shorter than a block would otherwise ask for a run
                # length no descriptor was ever prepared for.
                grain = gcd(local_positions, peer_positions)
                start = max(start, wanted.start)
                length = max(0, wanted.stop - start)
                stop = min(stop, start + -(-length // grain) * grain)
            span = range(start, stop)
            if stage.prepared is not None and group in stage.prepared.whole_groups:
                # The block moves whole: one run per paired block.
                local_run = peer_run = local_positions
            paired = pair_positions(local_map, peer_map, span)
            if wanted is not None:
                # A span the scheduler asked for must arrive entire. Padding
                # it never asked for may be left unwritten and zeroed; a
                # position it did ask for cannot be, because nothing else
                # will ever write it.
                missing = unwritten_spans(local_map, wanted, paired)
                if missing:
                    raise RuntimeError(
                        f"cache group {group}: peer rank "
                        f"{peer_tensor_parallel_rank} holds none of positions "
                        f"{missing[0].start}..{missing[0].stop} of this request, "
                        f"which the scheduler asked for"
                    )
            for run in split_runs(paired, local_run, peer_run):
                runs.append(
                    (
                        group,
                        run.alignment,
                        local_blocks[run.local_slot],
                        peer_blocks[run.remote_slot],
                    )
                )
        return runs

    def _zero_stale_pages(self, meta: ReqMeta) -> None:
        """Clear what the transfer left behind, once its reads have landed."""
        if not meta.unwritten_pages or not self.device_kv_caches:
            return
        groups = self.kv_cache_config.transfer_groups
        for group, pages in meta.unwritten_pages.items():
            if group >= len(groups):
                continue
            for name in groups[group].layer_names:
                cache = self.device_kv_caches.get(name)
                if cache is None:
                    continue
                for page in pages:
                    if page < cache.shape[0]:
                        cache[page].zero_()

    def _stale_pages(
        self,
        meta: ReqMeta,
        stage: _RemoteStage,
        runs: Sequence[tuple[int, tuple[int, int, int], int, int]],
    ) -> dict[int, set[int]]:
        """Pages of this request's blocks that no run wrote, per group.

        A transfer is quantized to the granularity prepared at handshake, so
        a block the scheduler allocated can be left partly filled. Those
        bytes still hold the previous request's KV. Which page a position
        lives in comes from the component's own layout, never from an
        assumed block shape -- a recurrent cache has one page per block and
        an attention block may have several.
        """
        shapes = self._run_shapes_by_group(stage)
        written: dict[int, set[int]] = {}
        for group, shape, block, _peer in runs:
            if group not in shapes:
                continue
            local_positions, local_run, _, _ = shapes[group]
            rows = max(1, local_positions // local_run)
            start, _, length = shape
            first, last = start // local_run, (start + length - 1) // local_run
            written.setdefault(group, set()).update(
                block * rows + row for row in range(first, last + 1)
            )
        stale: dict[int, set[int]] = {}
        for group, blocks in enumerate(meta.local_block_ids):
            if not blocks or group not in shapes:
                continue
            local_positions, local_run, _, _ = shapes[group]
            rows = max(1, local_positions // local_run)
            touched = written.get(group, set())
            missing = {
                block * rows + row for block in blocks for row in range(rows)
            } - touched
            if missing:
                stale[group] = missing
        return stale

    def _paired_runs_for_push(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        peer_block_ids: BlockIds,
        peer_tensor_parallel_rank: int,
        stage: _RemoteStage,
    ) -> list[tuple[int, tuple[int, int, int], int, int]]:
        """The runs a push moves to one peer rank.

        Identical to the pull case but for which side is being filled: this
        engine holds the produced blocks and the peer the ones receiving
        them. Both lists name the same positions, so neither side carries a
        prefix offset here -- the decoder registered the blocks it wants
        filled, in order.
        """
        runs: list[tuple[int, tuple[int, int, int], int, int]] = []
        exchanges_with = self.source_ranks.get(stage.engine_id)
        for group, shape in self._run_shapes_by_group(stage).items():
            if group >= len(local_block_ids) or group >= len(peer_block_ids):
                continue
            if (
                exchanges_with
                and peer_tensor_parallel_rank not in exchanges_with[group]
            ):
                continue
            mine, theirs = local_block_ids[group], peer_block_ids[group]
            if not len(mine) or not len(theirs):
                continue
            local_positions, local_run, peer_positions, peer_run = shape
            # The consumer registered only the blocks it still needs; the
            # producer holds the whole sequence. The two end at the same
            # position, so the producer's last blocks are the ones written.
            # The consumer's shorter list names the tail of the sequence, so
            # its first block sits `behind` positions into the producer's.
            behind = len(mine) * local_positions - len(theirs) * peer_positions
            local_map = PositionMap(max(0, -behind), 1, local_positions, len(mine))
            peer_map = PositionMap(max(0, behind), 1, peer_positions, len(theirs))
            span = range(
                max(local_map.start, peer_map.start),
                min(local_map.stop, peer_map.stop),
            )
            if stage.prepared is not None and group in stage.prepared.whole_groups:
                # The block moves whole: one run per paired block.
                local_run = peer_run = local_positions
            for run in split_runs(
                pair_positions(local_map, peer_map, span), local_run, peer_run
            ):
                runs.append(
                    (
                        group,
                        run.alignment,
                        mine[run.local_slot],
                        theirs[run.remote_slot],
                    )
                )
        return runs

    def _compat_backend_name(self) -> str:
        """Attention backend name folded into the compatibility hash.

        Only backends of attention KV caches count: every PP stage holds some,
        while other caches (Mamba/SSM states, indexer keys) may sit on some
        layers only, so a stage may start on, or hold none of, their layers.
        """
        other_layers = [
            name
            for group in self.kv_cache_config.kv_cache_groups
            for name, spec in group.kv_cache_specs.items()
            if not isinstance(spec, AttentionSpec)
            or spec.cache_role is SparseCacheRole.INDEXER
        ]
        layer_type = cast(type[Any], AttentionLayerBase)
        other_backends = {
            layer.get_attn_backend()
            for layer in get_layers_from_vllm_config(
                self.vllm_config, layer_type, other_layers
            ).values()
        }
        backends = [
            b for b in self.attn_backends if b not in other_backends
        ] or self.attn_backends
        if self._supports_pp_hma and self._has_packed_cache:
            # PP can reorder the same backends across stages of a packed model.
            return ",".join(sorted({backend.get_name() for backend in backends}))
        return backends[0].get_name()

    def _set_region_layers(self, region_layers: list[list[str]]) -> None:
        self.region_members: list[list[str]] = region_layers
        self._region_by_layer: dict[str, int] = {
            layer_name: region
            for region, layer_names in enumerate(region_layers)
            for layer_name in layer_names
        }

    def _pair_regions(
        self, nixl_agent_meta: NixlAgentMetadata, remote_pp_stage: bool = False
    ) -> tuple[list[RegionPair], dict[int, int]]:
        """Pair a peer's regions with the local ones through the layers both
        hold: the `(remote, local, group)` region pairs, and the peer's cache
        group each local group pairs with.

        The peer must hold every local layer; layers only the peer holds are
        skipped on a PP stage, which holds a slice of them.
        """
        engine_id = nixl_agent_meta.engine_id
        num_regions = len(nixl_agent_meta.kv_caches_base_addr)
        if any(
            values is not None and len(values) != num_regions
            for values in (
                nixl_agent_meta.block_lens,
                nixl_agent_meta.block_strides,
                nixl_agent_meta.region_num_blocks,
                nixl_agent_meta.region_group_ids,
                nixl_agent_meta.region_mem_types,
            )
        ):
            raise RuntimeError(
                f"Engine {engine_id} advertised KV region metadata of different "
                "lengths."
            )
        if len(nixl_agent_meta.region_members) != num_regions:
            raise RuntimeError(
                f"Engine {engine_id} did not advertise the layers of its KV regions."
            )
        remote_groups = nixl_agent_meta.region_group_ids
        remote_layer_groups = nixl_agent_meta.layer_group_ids
        group_by_layer = self.kv_cache_config.transfer_group_index_by_layer

        pairs: dict[RegionPair, None] = {}
        remote_group_by_group: dict[int, int] = {}
        layers: set[str] = set()
        for remote, layer_names in enumerate(nixl_agent_meta.region_members):
            for layer_name in layer_names:
                local = self._region_by_layer.get(layer_name)
                if local is None:
                    if self.pp_size > 1:
                        # This PP stage holds a slice of the peer's layers.
                        continue
                    raise RuntimeError(
                        f"Engine {engine_id} holds KV layer {layer_name!r}, which "
                        "has no counterpart here."
                    )
                group = group_by_layer[layer_name]
                layers.add(layer_name)
                # Block ids are listed per group: the peer's group of the layer
                # says which of its lists the layer's blocks are in.
                remote_group = remote_layer_groups.get(layer_name)
                if remote_group is None:
                    remote_group = remote_groups[remote] if remote_groups else group
                # A cache group's blocks pair with those of a single peer group.
                paired_group = remote_group_by_group.setdefault(group, remote_group)
                if paired_group != remote_group:
                    raise NotImplementedError(
                        f"Engine {engine_id} splits the layers of a local KV "
                        "cache group across several of its cache groups."
                    )
                pairs[(remote, local, group)] = None
        missing = self._region_by_layer.keys() - layers
        if missing and not remote_pp_stage:
            raise RuntimeError(
                f"Engine {engine_id} does not hold the KV layers "
                f"{sorted(missing, key=_region_sort_key)}."
            )
        if self._has_mamba and any(
            group != remote_group
            for group, remote_group in remote_group_by_group.items()
        ):
            raise NotImplementedError(
                f"Engine {engine_id} puts Mamba/SSM hybrid KV layers in other "
                "cache groups than this worker; use the same KV cache plan on P "
                "and D."
            )
        return list(pairs), remote_group_by_group

    def _groups_match(self, engine_id: EngineId) -> bool:
        """Whether every paired layer is in the same cache group on both
        sides."""
        return all(
            group == remote_group
            for group, remote_group in enumerate(self.remote_group_ids[engine_id])
        )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        nixl_wrapper_cls = NixlWrapper
        if nixl_wrapper_cls is None:
            logger.error("NIXL is not available")
            raise RuntimeError("NIXL is not available")
        # Descriptor lists are prepared in NIXL's strided (Nx5) form.
        check_nixl_version("1.5.0")
        logger.info("Initializing NIXL wrapper")
        logger.info("Initializing NIXL worker %s", engine_id)

        # Config.
        self.vllm_config = vllm_config

        if vllm_config.kv_transfer_config is None:
            raise ValueError("kv_transfer_config must be set for NixlConnector")
        self.kv_transfer_config = vllm_config.kv_transfer_config

        self.nixl_backends = vllm_config.kv_transfer_config.get_from_extra_config(
            "backends", ["UCX"]
        )
        kv_lease_duration: int = vllm_config.kv_transfer_config.get_from_extra_config(
            "kv_lease_duration", 30
        )
        # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
        self._lease_extension = kv_lease_extension(kv_lease_duration)
        # At most the heartbeat interval so heartbeats can keep a short lease
        # alive (assumes both sides share kv_lease_duration, like the interval).
        self._lease_safety_margin = min(
            _KV_BLOCKS_EXPIRY_SAFETY_MARGIN, kv_lease_duration / 6
        )

        self._bidirectional_kv_xfer_enabled: bool = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            )
        )

        self.kv_cache_config = kv_cache_config
        # The whole model's groups, so a group with no layer on this stage still
        # has a spec type.
        global_transfer_groups = [
            kv_cache_config.global_kv_cache_groups[group_id]
            for group_id in kv_cache_config.transfer_group_ids
        ]
        transfer_block_sizes = [
            group.block_size
            for group in global_transfer_groups
            if not _is_ssm_spec(get_representative_spec_type(group))
            and not issubclass(group.manager_cls, CircularBufferManager)
        ]
        self.block_size = (
            math.lcm(*transfer_block_sizes)
            if transfer_block_sizes
            else vllm_config.cache_config.block_size
        )
        self._layer_specs: dict[str, KVCacheSpec] = {
            name: spec
            for group in kv_cache_config.transfer_groups
            for name, spec in group.kv_cache_specs.items()
        }
        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not issubclass(g.manager_cls, FullAttentionManager)
                for g in kv_cache_config.transfer_groups
            )
        )
        # A failed load also reports the request's blocks only when the
        # scheduler can map them back to requests: one KV cache group, counting
        # groups outside the transfer (e.g. HiSparse). Otherwise the scheduler
        # raises on invalid_block_ids, so failures go through failed_recving.
        # TODO: Drop this once _handle_invalid_blocks supports several groups.
        self._report_invalid_block_ids = (
            not self._is_hma_required and len(kv_cache_config.kv_cache_groups) == 1
        )

        # ---- Model state (derived from model config) ----
        self._has_mamba = any(
            isinstance(spec, MambaSpec) for spec in self._layer_specs.values()
        )
        assert not self._has_mamba or self._is_hma_required
        self._is_csa_linear = any(
            issubclass(group.manager_cls, CircularBufferManager)
            for group in kv_cache_config.kv_cache_groups
        )

        # Agent.
        non_ucx_backends = [b for b in self.nixl_backends if b != "UCX"]
        # Configure NIXL num_threads to avoid UAR exhaustion on Mellanox NICs.
        # Each UCX thread allocates UARs (doorbell pages) via DevX, and
        # excessive NIXL UAR usage can exhaust NIC UAR space. This can cause
        # components like NVSHMEM (used by DeepEP kernels) to fail during RDMA
        # initialization with "mlx5dv_devx_alloc_uar" errors.
        # Ref: https://network.nvidia.com/files/doc-2020/ethernet-adapters-programming-manual.pdf#page=63
        num_threads = vllm_config.kv_transfer_config.get_from_extra_config(
            "num_threads", self._DEFAULT_NUM_THREADS
        )
        if nixl_agent_config is None:
            config = None
        else:
            # Enable telemetry by default for NIXL 0.7.1 and above.
            config = (
                nixl_agent_config(backends=self.nixl_backends, capture_telemetry=True)
                if len(non_ucx_backends) > 0
                else nixl_agent_config(num_threads=num_threads, capture_telemetry=True)
            )

        # Extra UCX backend init params, e.g. {"ucx_error_handling_mode": "none"}.
        params = self.kv_transfer_config.get_from_extra_config("ucx_backend_params", {})
        ucx_backend_params = {k: str(v) for k, v in params.items()}
        sleep_mode = vllm_config.model_config.enable_sleep_mode and config is not None
        # With UCX params, create every backend here, in the configured order.
        explicit_backends = (config is not None and not sleep_mode) and (
            bool(ucx_backend_params) and "UCX" in self.nixl_backends
        )
        # Backends to create on each agent, with their params.
        self._nixl_backend_params: list[tuple[str, dict[str, str]]] = []
        if sleep_mode or explicit_backends:
            config = nixl_agent_config(backends=[], capture_telemetry=True)
        if config is not None and nixl_thread_sync_t is not None:
            # Handshake threads load remote agents while others post, and NIXL
            # only locks the agent given a sync mode. RW keeps posting concurrent.
            config.sync_mode = nixl_thread_sync_t.NIXL_THREAD_SYNC_RW
        if sleep_mode:
            # Keep slept pages unpinned, for this agent only; UCX_* env vars win.
            self._nixl_backend_params.append(
                (
                    "UCX",
                    {
                        "num_threads": str(num_threads),
                        "engine_config": "RCACHE_ENABLE=n,TLS=^cuda_ipc",
                        **ucx_backend_params,
                    },
                )
            )
        elif explicit_backends:
            for backend in self.nixl_backends:
                nixl_params: dict[str, str] = {}
                if backend == "UCX":
                    if not non_ucx_backends:
                        nixl_params["num_threads"] = str(num_threads)
                    nixl_params.update(ucx_backend_params)
                self._nixl_backend_params.append((backend, nixl_params))
        self._nixl_wrapper_cls = nixl_wrapper_cls
        self._nixl_agent_config = config
        # UCX caches routes for the life of the process, so an engine that
        # prepares at startup creates its agent at checkpoint restore.
        self._has_agent = not vllm_config.model_config.checkpoint_prepare_on_startup
        if self._has_agent:
            self.nixl_wrapper = self._create_nixl_wrapper()
        # Map of engine_id -> {(pp_rank, tp_rank): agent_name, ...}.
        # non-PP remote uses pp_rank 0, i.e. (0, tp_rank).
        self._remote_agents: dict[EngineId, dict[tuple[int, int], str]] = defaultdict(
            dict
        )
        # Failed reads need a local metadata probe; invalid peers wait for drain.
        self._failed_remote_engines: set[EngineId] = set()
        # Failed reads that NIXL reported as a lost connection. Their metadata
        # can still be loaded, so they are invalidated without the probe.
        self._disconnected_remote_engines: set[EngineId] = set()
        self._invalid_remote_engines: set[EngineId] = set()
        # Invalid engine -> (backoff, earliest release time). Kept across release
        # so that repeat invalidations back off.
        self._invalid_engine_backoff: dict[EngineId, tuple[float, float]] = {}
        # Map of engine_id -> clock offset.
        self._engine_clock_offset: dict[EngineId, float] = {}
        # (remote engine, remote req id) -> lease deadline renewed by our heartbeats.
        self._remote_leases: dict[tuple[EngineId, str], float] = {}

        # Metadata.
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.world_size = get_tensor_model_parallel_world_size()
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0

        # TP1 PCP+DCP owns distinct KV shards; replicated PCP uses rank zero.
        self.pcp_dcp_sharded = self.pcp_size > 1 and self.dcp_size > 1
        self.transfer_tp_size = (
            self.pcp_size if self.pcp_dcp_sharded else self.world_size
        )
        self.transfer_tp_rank = self.pcp_rank if self.pcp_dcp_sharded else self.tp_rank

        # MLA is either fully replicated or fully sharded across transfer ranks.
        self.dcp_rank = self.transfer_tp_rank % self.dcp_size

        self.num_blocks = kv_cache_config.num_blocks
        self.enable_permute_local_kv = False
        self.enable_heterogeneous_attn_post_process = False

        # KV Caches and nixl tracking data.
        self.device_type = current_platform.device_type
        self.kv_buffer_device: str = vllm_config.kv_transfer_config.kv_buffer_device
        if self.device_type not in _NIXL_SUPPORTED_DEVICE:
            raise RuntimeError(f"{self.device_type} is not supported.")
        elif self.kv_buffer_device not in _NIXL_SUPPORTED_DEVICE[self.device_type]:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        self.device_kv_caches: dict[str, torch.Tensor] = {}

        # cpu kv buffer for xfer
        # used when device memory can not be registered under nixl
        self.host_xfer_buffers: dict[str, torch.Tensor] = {}
        if self.device_type == "cpu":
            self.use_host_buffer = False
        else:
            self.use_host_buffer = self.kv_buffer_device == "cpu"

        # reserve different cores for start_load_kv() from model_forward()
        if self.device_type == "cpu":
            numa_core_list = current_platform.discover_numa_topology()
            # setup one last core in each numa for kv transfer.
            rsv_cores_for_kv = [
                max(each_numa_core_list) for each_numa_core_list in numa_core_list
            ]

            if rsv_cores_for_kv:
                if not hasattr(os, "sched_setaffinity"):
                    raise NotImplementedError(
                        "os.sched_setaffinity is not available on this platform"
                    )
                os.sched_setaffinity(0, rsv_cores_for_kv)

        # support for oot platform which can't register nixl memory
        # type based on kv_buffer_device
        nixl_memory_type = current_platform.get_nixl_memory_type()
        if nixl_memory_type is None:
            if self.kv_buffer_device in ["cuda", "xpu"]:
                nixl_memory_type = "VRAM"
            elif self.kv_buffer_device == "cpu":
                nixl_memory_type = "DRAM"
        if nixl_memory_type is None:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        if (
            vllm_config.cache_config.kv_cache_host_pinned
            and self.kv_buffer_device == "cuda"
        ):
            # CUDA tensors backed by host-pinned memory: register them as DRAM
            # so UCX takes the plain ibv_reg_mr path, no GDR and no staging.
            nixl_memory_type = "DRAM"
        self.nixl_memory_type = nixl_memory_type
        # Receives that queue post-processing kernels are reported once those
        # finish: the report can free an aborted request's blocks.
        self.deferred_recv_report = (
            DeferredBlockRelease()
            if vllm_config.cache_config.kv_cache_host_pinned
            and self.kv_buffer_device == "cuda"
            else None
        )

        # Note: host xfer buffer ops when use_host_buffer is True
        self.copy_blocks: CopyBlocksOp | None = None

        # Map of engine_id -> kv_caches_base_addr. For TP case, each local
        self.device_id: int = 0
        # Current rank may pull from multiple remote TP workers.
        # EngineId, dict[int, list[int]] -> engine_id, tp_rank, base_addr_for_layer
        self.kv_caches_base_addr = defaultdict[EngineId, dict[int, list[int]]](dict)

        # Number of NIXL regions: one per layer, or per set of layers viewing
        # the same blocks.
        self.num_regions = 0
        self.region_mem_types: list[str] = []
        self.region_group_ids: list[int] = []
        self.region_num_blocks: list[int] = []
        self._mixed_mem_types = False
        # True on TP ranks that share a HiSparse host pool with their node's
        # host leader and leave its NIXL registration and DRAM reads to it.
        self._skip_dram_xfer = False

        # PP>1: this worker holds a contiguous layer slice. Push transfers it
        # into the PP=1 remote's regions that hold its layers; a PP=1 puller
        # reads each stage's regions into the local ones holding its layers.
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        if self.pp_size > 1:
            if (
                self._is_hma_required
                and not self._supports_pp_hma
                and (vllm_config.model_config.use_mla or self._is_csa_linear)
            ):
                raise NotImplementedError(
                    "NixlConnector (pull) supports pipeline_parallel_size > 1 with "
                    "hybrid KV cache layouts (HMA) only without MLA or CSA-linear "
                    "caches; use NixlPushConnector for those."
                )
            # A stage of SSM layers alone has no kernel blocks, so its block
            # geometry cannot match a decoder that also holds attention.
            if self._has_mamba and all(
                isinstance(spec, MambaSpec) for spec in self._layer_specs.values()
            ):
                raise NotImplementedError(
                    "NIXL connectors require every pipeline stage of a "
                    "Mamba/SSM hybrid to hold an attention layer."
                )
            # Decode-side PP is unsupported for push (completions counted per
            # consumer rank). Pull producers may be PP-sharded.
            if (
                self._supports_pp_hma
                and vllm_config.kv_transfer_config.kv_role == "kv_consumer"
            ):
                raise NotImplementedError(
                    "NixlPushConnector consumer (decode) does not support "
                    "pipeline_parallel_size > 1."
                )
        # Keep heartbeat handshakes notif-only.
        self._hb_handshake_notif_only = False

        # Push decode side: per engine and PP stage, the ranks pushing here.
        self._push_senders = defaultdict[EngineId, dict[int, int]](dict)

        # Map of engine_id -> num_blocks. All ranks in the same deployment will
        # have the same number of blocks.
        self.dst_num_blocks: dict[EngineId, int] = {}
        # engine_id -> pp_rank -> that stage of the engine. A PP=1 remote is
        # a single stage 0.
        self._remote_stages: dict[EngineId, dict[int, _RemoteStage]] = {}
        # Engine -> physical blocks per logical block of each of its cache
        # groups, and how many smaller blocks each of its token blocks moves as.
        self._remote_physical_blocks_per_group: dict[EngineId, list[int]] = {}
        self._remote_block_splits: dict[EngineId, int] = {}
        self._registered_descs: list[Any] = []
        # Memory type -> (address, length, device, "") ranges to register.
        self._registration_ranges: dict[str, list[tuple[int, int, int, str]]] = {}
        self._kv_unregistered = False

        # In progress transfers.
        # [req_id -> list[handle]]
        self._recving_metadata: dict[ReqId, ReqMeta] = {}
        self._recving_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        # Track the expiration time of requests that are waiting to be sent.
        self._reqs_to_send: dict[ReqId, float] = {}
        # Replicated-KV PCP ranks > 0 never transfer; requests they are asked
        # to send are reported finished immediately (see get_finished).
        self._replicated_pcp_done_sending: set[ReqId] = set()
        # Requests whose send lease expired, reaped once per step in
        # start_load_kv() and reported by the next get_transfer_results().
        self._expired_send_reqs: set[ReqId] = set()
        # Set of requests that have been part of a batch, regardless of status.
        self._reqs_to_process: set[ReqId] = set()

        # Invalid blocks from failed NIXL operations (thread-safe queue of block ids)
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        # requests that skipped transfer (handshake or transfer failures)
        # Uses Queue for thread-safe cross-thread coordination with the
        # background handshake thread, matching the _ready_requests pattern.
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()
        self._recv_failures: set[ReqId] = set()
        self._pending_recv_notifs: dict[ReqId, list[tuple[str, bytes]]] = {}

        # Handshake metadata of this worker for NIXL transfers.
        self.xfer_handshake_metadata: NixlHandshakePayload | None = None
        # Background thread for initializing new NIXL handshakes.
        self._handshake_initiation_executor = ThreadPoolExecutor(
            # NIXL is not guaranteed to be thread-safe, limit 1 worker.
            max_workers=1,
            thread_name_prefix="vllm-nixl-handshake-initiator",
        )
        self._ready_requests = queue.Queue[tuple[ReqId, ReqMeta]]()
        self._handshake_futures: dict[
            EngineId, Future[tuple[dict[tuple[int, int], str], float]]
        ] = {}
        # Protects _handshake_futures and _remote_agents.
        self._handshake_lock = threading.RLock()

        # TTL-based eviction of stale remote engine state.
        self._engine_last_active: dict[EngineId, float] = {}
        self._engine_ttl: float = vllm_config.kv_transfer_config.get_from_extra_config(
            "engine_ttl", 3600.0
        )
        # Map of pull peer (host, port) -> engine_id currently serving it.
        self._engine_by_address: dict[tuple[str, int], EngineId] = {}

        self.model_config = vllm_config.model_config

        self.use_mla = self.model_config.use_mla

        # Get the attention backend from the first layer
        # NOTE (NickLucche) models with multiple backends are not supported yet
        self.attn_backends = get_current_attn_backends(vllm_config)
        self.backend_name = self.attn_backends[0].get_name()

        self.kv_cache_layout = (
            vllm_config.cache_config.get_resolved_kv_cache_layout().name
        )
        self.host_buffer_kv_cache_layout = self.kv_cache_layout
        logger.info(
            "Detected attention backend(s) %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        logger.info("Detected kv cache layout %s", self.kv_cache_layout)

        # lazy initialized in register_kv_caches
        self.compat_hash: str | None = None
        self.transfer_topo: TransferTopology | None = None

        # With heterogeneous TP (or DCP), P must wait for all assigned D
        # workers to finish reading before safely freeing the blocks.
        self.consumer_notification_counts_by_req = defaultdict[ReqId, int](int)
        self.expected_consumer_notifications_by_req: dict[ReqId, int] = {}
        self.xfer_stats = NixlKVConnectorStats()

        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()
        self._physical_blocks_per_group = [1] * len(kv_cache_config.transfer_groups)
        self._logical_num_blocks = getattr(self, "_logical_num_blocks", self.num_blocks)

        self._group_spec_types = tuple(
            get_representative_spec_type(g) for g in global_transfer_groups
        )
        # What each group declares about itself. `num_states` is the
        # positions one block holds -- block_size for attention,
        # block_size/tokens_per_state for a compressed cache, 1 for a
        # recurrent state -- and `dcp_sharded` whether DCP shares its blocks
        # out. Read once here so no later step asks what kind of cache it is.
        group_specs = [
            next(iter(g.kv_cache_specs.values())) for g in global_transfer_groups
        ]
        self._group_dcp_sharded = tuple(s.dcp_sharded for s in group_specs)
        # MLA drafts running at DCP=1 under a DCP target: a DCP peer holds
        # them in full on every rank.
        self._dcp_replicated_groups = get_dcp_replicated_group_ids(
            global_transfer_groups
        )
        # Per region, the length of its blocks.
        self.block_len_per_layer = list[int]()

        # Per-region block stride in bytes. Taken from the registered tensor's
        # stride(0) so it stays correct under layouts that interleave layers
        # within a block (BLHNC/BHLNC), where stride > block_len.
        self.block_stride_per_layer = list[int]()

        # Block-outermost layouts (BLHNC/BHLNC) interleave every layer's page of
        # a block in one allocation.
        self._has_packed_cache = KVCacheLayout[self.kv_cache_layout].is_block_outermost
        if (
            self._TRANSFER_MODE == "pull"
            and self.pp_size > 1
            and self._has_packed_cache
        ):
            raise NotImplementedError(
                "NixlConnector (pull) does not support PP with packed KV cache layout "
                f"{self.kv_cache_layout}. Use a supported non-packed layout; "
                "NixlPushConnector has separate packed PP restrictions."
            )
        # The layers of each region, which pair regions with a peer's.
        self.region_members = []
        self._region_by_layer = {}
        # Per engine and cache group, the remote ranks its blocks move with.
        self.source_ranks: dict[EngineId, list[tuple[int, ...]]] = {}
        # Per engine and cache group, the remote cache group its blocks pair
        # with (`_pair_regions`).
        self.remote_group_ids: dict[EngineId, list[int]] = {}

        self.enforce_compat_hash = self.kv_transfer_config.get_from_extra_config(
            "enforce_handshake_compat", True
        )

    def _sync_block_size_with_kernel(self) -> None:
        backends, specs, layer_names = get_current_attn_backends_and_specs(
            self.vllm_config, self.kv_cache_config, self.attn_backends
        )
        kernel_block_size = select_common_block_size(
            self.block_size, backends, specs, layer_names
        )
        check_compressed_kernel_split(
            self.vllm_config, self.kv_cache_config, kernel_block_size
        )
        self._logical_num_blocks = self.num_blocks
        if self.block_size != kernel_block_size:
            logger.info_once(
                "User-specified logical block size (%s) does not match"
                " physical kernel block size (%s). Using the latter.",
                self.block_size,
                kernel_block_size,
            )
            assert self.block_size > kernel_block_size
            self._physical_blocks_per_logical_kv_block = (
                self.block_size // kernel_block_size
            )
            self.block_size = kernel_block_size
            self.num_blocks *= self._physical_blocks_per_logical_kv_block

    def _nixl_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_dcp_size: int = 1,
        remote_pp_size: int = 1,
        notif_agents_only: bool = False,
    ) -> tuple[dict[tuple[int, int], str], float]:
        """Do a NIXL handshake with a remote instance."""
        if self._is_csa_linear:
            assert self.transfer_topo is not None
            validate_csa_linear_tp_layout(
                self.world_size, remote_tp_size, self.transfer_topo.total_num_kv_heads
            )

        # the first time we connect to a remote agent.
        # be careful, the handshake happens in a background thread.
        # it does not have an active cuda context until any cuda runtime
        # call is made. when UCX fails to find a valid cuda context, it will
        # disable any cuda ipc communication, essentially disabling any NVLink
        # communication.
        # when we are using device buffers, we need to set the device
        # explicitly to make sure the handshake background thread has a valid
        # cuda context.
        if not self.use_host_buffer:
            current_platform.set_device(self.device_id)

        # When target instance TP > local TP, we need to perform multiple
        # handshakes. Do it in a single background job for simplicity.
        # Regardless, only handshake with the remote TP rank(s) that current
        # local rank will read from. Note that With homogeneous TP,
        # this happens to be the same single rank_i.
        assert self.transfer_topo is not None
        p_remote_ranks = self.transfer_topo.handshake_target_ranks(
            remote_tp_size, remote_dcp_size
        )
        remote_rank_to_agent_name: dict[tuple[int, int], str] = {}
        path = make_zmq_path("tcp", host, port)
        # Clock offset to the peer, estimated from the handshake round-trip.
        # Keep the lowest-RTT sample: hop cost is ~uniform across ranks, so a
        # higher RTT is just noise that skews the midpoint estimate.
        best_rtt = float("inf")
        best_offset: float | None = None

        with zmq_ctx(zmq.REQ, path) as sock:
            for remote_pp_rank, remote_rank in itertools.product(
                range(remote_pp_size), p_remote_ranks
            ):
                logger.debug(
                    "Querying metadata on path: %s at remote pp rank %s, tp rank %s",
                    path,
                    remote_pp_rank,
                    remote_rank,
                )

                # Send query for the request.
                msg = msgspec.msgpack.encode(
                    (GET_META_MSG, remote_pp_rank, remote_rank)
                )
                # Set receive timeout to 5 seconds to avoid hanging on dead server
                sock.setsockopt(zmq.RCVTIMEO, 5000)  # milliseconds
                start_time = time.perf_counter()
                sock.send(msg)
                reply_parts = sock.recv_multipart()
                recv_time = time.perf_counter()
                assert len(reply_parts) == 2
                handshake_bytes = reply_parts[0]

                remote_perf = msgspec.msgpack.decode(reply_parts[1])
                rtt = recv_time - start_time
                if rtt < best_rtt:
                    best_rtt = rtt
                    best_offset = remote_perf - (start_time + recv_time) / 2

                # Decode handshake payload to get compatibility hash
                handshake_decoder = msgspec.msgpack.Decoder(NixlHandshakePayload)
                try:
                    handshake_payload = handshake_decoder.decode(handshake_bytes)
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    raise RuntimeError(
                        f"Failed to decode NixlHandshakePayload. This likely indicates "
                        f"an incompatibility between connector version. Error: {e}"
                    ) from e

                got_metadata_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: get metadata took: %s",
                    got_metadata_time - start_time,
                )

                # Check compatibility hash BEFORE decoding agent metadata
                assert self.compat_hash is not None
                if (
                    self.enforce_compat_hash
                    and handshake_payload.compatibility_hash != self.compat_hash
                ):
                    local_factors = get_nixl_compatibility_factors(
                        self.vllm_config,
                        self._compat_backend_name(),
                        transfer_mode=self._TRANSFER_MODE,
                    )
                    raise RuntimeError(
                        f"NIXL compatibility hash mismatch. "
                        f"Local: {self.compat_hash}, "
                        f"Remote: {handshake_payload.compatibility_hash}. "
                        f"Local factors: {local_factors}. "
                        f"Compare with the remote factors logged at DEBUG. "
                        f"Disable this check using "
                        f'--kv-transfer-config \'{{"kv_connector_extra_config": '
                        f'{{"enforce_handshake_compat": false}}}}\''
                    )

                logger.info(
                    "NIXL compatibility check passed (hash: %s)",
                    handshake_payload.compatibility_hash,
                )

                # Decode agent metadata
                metadata_decoder = msgspec.msgpack.Decoder(NixlAgentMetadata)
                try:
                    metadata = metadata_decoder.decode(
                        handshake_payload.agent_metadata_bytes
                    )
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    # This should not happen if hash matched
                    raise RuntimeError(
                        f"Failed to decode NixlAgentMetadata. Error: {e}"
                    ) from e

                validate_remote_parallel_config(self.pcp_size, self.dcp_size, metadata)
                if self._TRANSFER_MODE == "push":
                    validate_push_block_sizes(self, metadata)

                # Ensure engine id matches.
                if metadata.engine_id != expected_engine_id:
                    raise RuntimeError(
                        f"Remote NIXL agent engine ID mismatch. "
                        f"Expected {expected_engine_id},"
                        f"received {metadata.engine_id}."
                    )

                # Register Remote agent.
                if notif_agents_only:
                    remote_agent_name = self._add_notif_only_remote_agent(
                        metadata, remote_pp_rank, remote_tp_size, metadata.dcp_size
                    )
                else:
                    remote_agent_name = self.add_remote_agent(
                        metadata,
                        remote_rank,
                        remote_tp_size,
                        metadata.dcp_size,
                        remote_pp_rank=remote_pp_rank,
                        remote_pp_size=remote_pp_size,
                    )
                setup_agent_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: add agent took: %s (notif_agents_only=%s)",
                    setup_agent_time - got_metadata_time,
                    notif_agents_only,
                )
                remote_ranks = (remote_pp_rank, remote_rank)
                remote_rank_to_agent_name[remote_ranks] = remote_agent_name

        assert best_offset is not None
        return remote_rank_to_agent_name, best_offset

    def _add_notif_only_remote_agent(
        self,
        metadata: NixlAgentMetadata,
        remote_pp_rank: int,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
    ) -> str:
        """Load a remote agent for notifs only on the push-mode decode side.

        Skips descriptor setup but records engine info for block accounting,
        and how many of the stage's ranks push to this one.
        """
        assert self.transfer_topo is not None
        # How many of the peer's ranks send to this one. Asked from the
        # sender's side, because that is the side whose answer differs: a
        # receiver takes a replicated component from one rank, while every
        # rank holding a copy writes it.
        peer_placements = deserialize_placements(metadata.component_placements)
        shared = [
            (here.shards, there.shards)
            for key, here in self._component_placements.items()
            if (there := peer_placements.get(key)) is not None
        ]
        senders = {
            peer_rank
            for peer_rank in range(remote_tp_size)
            for mine, theirs in shared
            if any(
                exchange.peer_tensor_parallel_rank == self.transfer_tp_rank
                for exchange in plan_shard_exchange(
                    local_shards_per_rank=theirs,
                    local_tensor_parallel_size=remote_tp_size,
                    local_tensor_parallel_rank=peer_rank,
                    peer_shards_per_rank=mine,
                    peer_tensor_parallel_size=self.transfer_tp_size,
                    receiving=False,
                )
            )
        }
        self._push_senders[metadata.engine_id][remote_pp_rank] = len(senders)
        self.transfer_topo.register_remote_engine(
            metadata.engine_id,
            EngineTransferInfo(
                remote_tp_size=remote_tp_size,
                remote_block_size=metadata.block_size,
                remote_block_len=metadata.block_lens[0],
                remote_physical_blocks_per_logical=max(
                    metadata.physical_blocks_per_group, default=1
                ),
                remote_dcp_size=remote_dcp_size,
            ),
        )
        return self.nixl_wrapper.add_remote_agent(metadata.agent_metadata)

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Initialize transfer buffer in CPU mem for accelerators
        NOT directly supported by NIXL (e.g., tpu)
        """
        xfer_buffers: dict[str, torch.Tensor] = {}
        try:
            for layer_name, kv_cache in kv_caches.items():
                kv_shape = kv_cache.shape
                kv_dtype = kv_cache.dtype
                permute_shape = False
                inv_order = (0, 2, 1, 3)
                if not self.use_mla:
                    assert kv_cache.ndim == 4

                    if self.kv_cache_layout == "LBNHC":
                        if self.kv_transfer_config.enable_permute_local_kv:
                            logger.info_once(
                                "'enable_permute_local_kv' flag is enabled while "
                                "device KV Layout is LBNHC. Init host buffer with"
                                " LBHNC to better support Decode/Prefill TP_ratio > 1."
                            )
                            # Since LBNHC will not support Decode/Prefill TP_ratio > 1,
                            # we can leverage host_buffer for permute.
                            self.host_buffer_kv_cache_layout = "LBHNC"
                        else:
                            # Packed KV layout is logical (B, H, N, 2*D). Allocate
                            # (B, N, H, 2*D) and view it as logical (B, H, N, 2*D)
                            # so raw NIXL transfers see NHD physical strides.
                            kv_shape = tuple(kv_shape[i] for i in inv_order)
                            permute_shape = True

                xfer_buffers[layer_name] = torch.empty(
                    kv_shape, dtype=kv_dtype, device="cpu"
                )
                if permute_shape:
                    xfer_buffers[layer_name] = xfer_buffers[layer_name].permute(
                        inv_order
                    )
        except MemoryError as e:
            logger.error("NIXLConnectorWorker gets %s.", e)
            raise

        self.host_xfer_buffers = xfer_buffers

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """Assign copy (d2h, h2d) operations when host buffer is used."""
        # Set a no-op if the host buffer is not cpu.
        if self.kv_buffer_device != "cpu":
            return
        # Set a no-op if self.device_type is 'cpu'.
        if self.device_type == "cpu":
            return
        assert self.use_host_buffer
        self.copy_blocks = copy_operation

    def _log_failure(
        self,
        failure_type: str,
        req_id: str | None,
        msg: str = "",
        error: BaseException | None = None,
        meta: ReqMeta | None = None,
        **extra_context,
    ):
        """Log transfer failure with structured context for easier debugging."""
        context: dict[str, Any] = {
            "failure_type": failure_type,
            "request_id": req_id,
            "engine_id": self.engine_id,
        }
        if meta is None and req_id is not None:
            # Try to get metadata from in progress transfers when not provided
            meta = self._recving_metadata.get(req_id)

        if meta and meta.remote:
            context.update(
                {
                    "remote_engine_id": meta.remote.engine_id,
                    "remote_request_id": meta.remote.request_id,
                    "remote_host": meta.remote.host,
                    "remote_port": meta.remote.port,
                    "num_local_blocks": sum(
                        len(group) for group in meta.local_block_ids
                    ),
                    "num_remote_blocks": sum(
                        len(group) for group in meta.remote.block_ids
                    ),
                    "local_block_ids_sample": meta.local_block_ids[0][:10]
                    if meta.local_block_ids
                    else [],
                }
            )

        context.update(extra_context)
        if msg:
            failure_type = f"{failure_type}. {msg}"

        logger.error(
            "NIXL transfer failure: %s | Context: %s",
            failure_type,
            context,
            exc_info=error is not None,
            stacklevel=2,
        )

    def _ensure_handshake(
        self,
        engine_id: EngineId,
        host: str,
        port: int,
        tp_size: int,
        dcp_size: int = 1,
        pp_size: int = 1,
        notif_agents_only: bool = False,
    ) -> Future[tuple[dict[tuple[int, int], str], float]] | None:
        """Ensure a handshake is in-flight (or already done) for *engine_id*.

        Returns the `Future` if a handshake is pending (or was just
        started), or `None` if the handshake already completed
        successfully.  Callers can attach per-request callbacks to the
        returned future.
        Failures to handshake are logged and the request is marked as failed.
        """
        self._evict_stale_engines()
        with self._handshake_lock:
            if engine_id in self._remote_agents:
                return None
            fut = self._handshake_futures.get(engine_id)
            if fut is not None:
                return fut
            fut = self._handshake_initiation_executor.submit(
                self._nixl_handshake,
                host,
                port,
                tp_size,
                engine_id,
                dcp_size,
                pp_size,
                notif_agents_only,
            )
            self._handshake_futures[engine_id] = fut

            def done_callback(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                eid=engine_id,
            ):
                with self._handshake_lock:
                    del self._handshake_futures[eid]
                    try:
                        remote_agents, clock_offset = f.result()
                        self._remote_agents[eid] = remote_agents
                        self._engine_clock_offset[eid] = clock_offset
                        # Exported lease deadlines are rebased with this offset.
                        logger.info(
                            "NIXL clock offset to engine %s: %.3fs", eid, clock_offset
                        )
                        self._engine_last_active[eid] = time.perf_counter()
                        self._track_remote_engine_replacement(eid, host, port)
                    except Exception as e:
                        self._log_failure(
                            failure_type="handshake_setup_failed",
                            req_id=None,
                            error=e,
                            remote_engine_id=eid,
                        )
                        # Count once per handshake, regardless of waiting requests.
                        self.xfer_stats.record_failed_handshake()

            fut.add_done_callback(done_callback)
            return fut

    def _background_nixl_handshake(
        self, req_id: str, remote_engine_id: EngineId, meta: ReqMeta
    ):
        # Do NIXL handshake in background and add to _ready_requests when done.
        assert meta.remote is not None
        fut = self._ensure_handshake(
            remote_engine_id,
            meta.remote.host,
            meta.remote.port,
            meta.tp_size,
            meta.dcp_size,
            meta.pp_size,
        )
        if fut is None:
            # Already handshaked — only happens if caller does not pre-check.
            self._ready_requests.put((req_id, meta))
            return

        # Check handshake success before proceeding with request.
        def request_ready(f: Future[Any], entry=(req_id, meta)):
            try:
                f.result()
                self._ready_requests.put(entry)
            except Exception as e:
                self._log_failure(
                    failure_type="handshake_failed",
                    req_id=req_id,
                    error=e,
                    meta=meta,
                )
                self._failed_recv_reqs.put(req_id)

        fut.add_done_callback(request_ready)

    def register_kv_caches(self, kv_caches: KVCacheViews):
        """Register the KV Cache data in nixl."""
        # Rebuilt from scratch: a re-registration invalidates every address,
        # which is what a peer's generation check is there to notice.
        self._component_placements: dict[tuple[str, str], ComponentPlacement] = {}
        config = self.kv_cache_config
        memory = kv_caches.memory
        self._physical_blocks_per_group = [
            config.kv_cache_groups[group_id].block_size
            // kv_caches.kernel_block_sizes[group_id]
            for group_id in config.transfer_group_ids
        ]
        self.transfer_topo = TransferTopology(
            tp_rank=self.transfer_tp_rank,
            tp_size=self.transfer_tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            total_num_kv_heads=1
            if self.use_mla
            else self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
            dcp_size=self.dcp_size,
            # SSM States come in tuples (ssm, conv)
            tensor_shape=next(iter(kv_caches.values())).shape
            if not self._has_mamba
            else None,
            is_mamba=self._has_mamba,
        )
        self.compat_hash = compute_nixl_compatibility_hash(
            self.vllm_config,
            self._compat_backend_name(),
            transfer_mode=self._TRANSFER_MODE,
        )

        if self._is_csa_linear and self.use_host_buffer:
            raise NotImplementedError(
                "NIXL host staging does not preserve CSA-linear shared tensors."
            )

        if self.use_host_buffer:
            self.initialize_host_xfer_buffer(kv_caches=kv_caches)
            assert len(self.host_xfer_buffers) == len(kv_caches), (
                f"host_buffer: {len(self.host_xfer_buffers)}, "
                f"kv_caches: {len(kv_caches)}"
            )
            xfer_buffers = self.host_xfer_buffers
        else:
            xfer_buffers = kv_caches
            assert not self.host_xfer_buffers, (
                "host_xfer_buffer should not be initialized when "
                f"kv_buffer_device is {self.kv_buffer_device}"
            )

        logger.info(
            "Registering KV_Caches. use_mla: %s, kv_buffer_device: %s, "
            "use_host_buffer: %s",
            self.use_mla,
            self.kv_buffer_device,
            self.use_host_buffer,
        )

        region_mem_types: list[str] = []
        base_addrs: list[int] = []
        region_layers: list[list[str]] = []
        regions: list[tuple[int, int, int, int, str]] = []
        if (
            self._has_packed_cache
            and self._supports_pp_hma
            and self.pp_size > 1
            and not self._has_mamba
            and any(
                not isinstance(spec, MLAAttentionSpec)
                for spec in self._layer_specs.values()
            )
        ):
            raise NotImplementedError("PP push with packed KV caches requires MLA")

        # Each layer is a region: an array of kernel blocks. P and D may
        # allocate equivalent layers in different cache-group orders; model-layer
        # order keeps their region lists aligned.
        layer_names = (
            xfer_buffers
            if self._is_csa_linear
            else sorted(xfer_buffers, key=_region_sort_key)
        )
        for layer_name in layer_names:
            cache = xfer_buffers[layer_name]
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s as no KVCache spec is present. "
                    "This is likely because the layer is sharing its KV cache",
                    layer_name,
                )
                continue
            group_id = self.kv_cache_config.transfer_group_index_by_layer[layer_name]
            physical_blocks = self._physical_blocks_per_group[group_id]
            logger.debug(
                "Registering layer %s with cache shape: %s", layer_name, cache.shape
            )
            if self.use_host_buffer:
                # Our own staging copy of the layer: compact blocks.
                base_addr = cache.data_ptr()
                block_stride = block_len = cache.stride(0) * cache.element_size()
                num_blocks = cache.shape[0]
            else:
                # A page of several spans (heads apart) starts at its first.
                page_spans = memory.layer_spans[layer_name]
                pool = page_spans[0].pool
                base_addr = memory.address(page_spans[0])
                block_stride = page_spans[0].block_stride // physical_blocks
                block_len = sum(s.length for s in page_spans) // physical_blocks
                num_blocks = config.pool_num_blocks(pool) * physical_blocks
            if cache.device.type == "cpu":
                mem_type = "DRAM"
            else:
                mem_type = self.nixl_memory_type
                self.device_id = max(cache.get_device(), 0)
            block = byte_view(cache)
            # Stage 1: where each of this layer's components lives. A block
            # of this group spans `physical_blocks` separately addressed
            # sub-arrays, which is one more sequence axis and nothing else;
            # no consumer of a placement knows why there are two.
            for component_name, view in layer_spec.slice_for_tp_transfer(block).items():
                sequence = SequenceAxes(
                    (((physical_blocks, block_stride),) if physical_blocks > 1 else ())
                    + ((view.shape[_LAYER_DIM_N], view.stride(_LAYER_DIM_N)),)
                )
                self._component_placements[layer_name, component_name] = (
                    ComponentPlacement(
                        # One block: a component's geometry, not its extent.
                        meta=ComponentMeta(component_name, view[:1]),
                        sequence=sequence,
                        base_addr=base_addr + view.storage_offset(),
                        block_stride=block_stride * physical_blocks,
                        num_blocks=num_blocks // physical_blocks,
                        device_id=self.device_id,
                        mem_type=mem_type,
                        row_base_addr=base_addr,
                        row_bytes=block_len,
                        row_stride=block_stride,
                    )
                )
            # Layers that view the same blocks are one region.
            region = (base_addr, block_len, block_stride, group_id, mem_type)
            if region in regions:
                region_layers[regions.index(region)].append(layer_name)
                continue
            regions.append(region)
            region_layers.append([layer_name])
            base_addrs.append(base_addr)
            self.block_len_per_layer.append(block_len)
            self.block_stride_per_layer.append(block_stride)
            self.region_group_ids.append(group_id)
            self.region_num_blocks.append(num_blocks)
            region_mem_types.append(mem_type)

        logger.debug(
            "Different block lengths collected: %s", set(self.block_len_per_layer)
        )
        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = base_addrs
        self.num_regions = len(base_addrs)
        self.region_mem_types = region_mem_types
        self._set_region_layers(region_layers)
        self._mixed_mem_types = len(set(region_mem_types)) > 1
        self._skip_dram_xfer = self._leaves_dram_xfer_to_host_leader()
        if self._mixed_mem_types:
            assert self.use_mla and not self._has_mamba, (
                "Mixed-device KV registration is only supported for MLA "
                "models without Mamba layers."
            )
        # Each separately backed tensor once: our own staging copy of each
        # layer, or the registration tensors of the layers' block pools.
        if self.use_host_buffer:
            backed = [xfer_buffers[name] for names in region_layers for name in names]
        else:
            pools = dict.fromkeys(
                memory.layer_spans[names[0]][0].pool for names in region_layers
            )
            backed = [t for pool in pools for t in memory.registration_tensors[pool]]
        registration_ranges: dict[str, list[tuple[int, int, int, str]]] = {}
        for tensor in backed:
            mem_type = "DRAM" if tensor.device.type == "cpu" else self.nixl_memory_type
            registration_ranges.setdefault(mem_type, []).append(
                (tensor.data_ptr(), tensor.nbytes, max(tensor.get_device(), 0), "")
            )
        self._registration_ranges = {
            mem_type: ranges
            for mem_type, ranges in sorted(registration_ranges.items())
            if not (mem_type == "DRAM" and self._skip_dram_xfer)
        }

        self.device_kv_caches = kv_caches
        self.dst_num_blocks[self.engine_id] = self.num_blocks

        if self._has_mamba:
            logger.info(
                "Hybrid SSM registration: num_blocks=%s, "
                "logical_num_blocks=%s, ratio=%s, num_regions=%s, "
                "block_len_per_layer=%s",
                self.num_blocks,
                self._logical_num_blocks,
                self._physical_blocks_per_logical_kv_block,
                self.num_regions,
                set(self.block_len_per_layer),
            )

        if self._has_agent:
            self._register_with_nixl()

    def _register_with_nixl(self) -> None:
        """Register the KV regions with the agent and build the handshake payload."""
        for mem_type, ranges in self._registration_ranges.items():
            descs = self.nixl_wrapper.get_reg_descs(ranges, mem_type)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
            self._registered_descs.append(descs)

        # After KV Caches registered, listen for new connections.
        agent_metadata = NixlAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.nixl_wrapper.get_agent_metadata(),
            device_id=self.device_id,
            kv_caches_base_addr=self.kv_caches_base_addr[self.engine_id][self.tp_rank],
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_layer,
            block_strides=self.block_stride_per_layer,
            kv_cache_layout=self.transfer_kv_cache_layout,
            block_size=self.block_size,
            attn_backend_name=self.backend_name,
            physical_blocks_per_group=self._physical_blocks_per_group,
            region_num_blocks=self.region_num_blocks,
            region_group_ids=self.region_group_ids,
            region_mem_types=self.region_mem_types,
            dcp_size=self.dcp_size,
            pcp_size=self.pcp_size,
            region_members=self.region_members,
            layer_group_ids={
                name: self.kv_cache_config.transfer_group_index_by_layer[name]
                for names in self.region_members
                for name in names
            },
            layer_meta_tensors={
                layer: {
                    name: (
                        placement.meta.meta_tensor.storage_offset(),
                        tuple(placement.meta.meta_tensor.shape),
                        tuple(placement.meta.meta_tensor.stride()),
                    )
                    for (owner, name), placement in self._component_placements.items()
                    if owner == layer
                }
                for layer in {k[0] for k in self._component_placements}
            },
            component_placements=serialize_placements(self._component_placements),
        )
        # Wrap metadata in payload with hash for defensive decoding
        assert self.compat_hash is not None
        encoder = msgspec.msgpack.Encoder()
        self.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=encoder.encode(agent_metadata),
        )

    def unregister_kv_caches(self) -> None:
        if self._kv_unregistered or not self._registered_descs:
            return
        self._release_local_xfer_handles()
        # Remote engines hold local handles too; they handshake again on demand.
        for engine_id in list(self._remote_agents):
            self._cleanup_remote_engine(engine_id, log_eviction=False)
        for descs in self._registered_descs:
            self.nixl_wrapper.deregister_memory(descs)
        self._kv_unregistered = True

    def restore_kv_caches(self) -> None:
        if self.xfer_handshake_metadata is None:
            # First registration of an agent created at checkpoint restore.
            self._register_with_nixl()
            return
        if not self._kv_unregistered:
            return
        for descs in self._registered_descs:
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
        # Peers load the new registration from the agent metadata.
        payload = self.xfer_handshake_metadata
        assert payload is not None
        agent_metadata = msgspec.msgpack.decode(
            payload.agent_metadata_bytes, type=NixlAgentMetadata
        )
        agent_metadata.agent_metadata = self.nixl_wrapper.get_agent_metadata()
        # A checkpoint restore gives the engine a new id.
        agent_metadata.engine_id = self.engine_id
        payload.agent_metadata_bytes = msgspec.msgpack.encode(agent_metadata)
        self._kv_unregistered = False

    def _split_remote_blocks(self, meta: NixlAgentMetadata) -> None:
        """View remote blocks as gcd-sized kernel blocks when the local block
        size is not a multiple of the remote one.

        Hybrid blocks are sized to cover the TP-sharded SSM page, so P and D
        differ with TP. Backends that accept any kernel block size keep them
        whole, and non-multiples cannot otherwise be paired.
        """
        if self.block_size % meta.block_size == 0:
            return
        unit = math.gcd(self.block_size, meta.block_size)
        split = meta.block_size // unit
        if max(split, self.block_size // unit) > _MAX_HYBRID_BLOCK_SPLIT:
            logger.warning(
                "Not pairing remote %d-token blocks with local %d-token blocks: "
                "their %d-token common unit would split each block into more "
                "than %d transfers.",
                meta.block_size,
                self.block_size,
                unit,
                _MAX_HYBRID_BLOCK_SPLIT,
            )
            return
        # Only token blocks split; recurrent state blocks move whole.
        group_by_layer = self.kv_cache_config.transfer_group_index_by_layer
        if any(
            block_len % split
            for block_len, names in zip(meta.block_lens, meta.region_members)
            if not all(
                _is_ssm_spec(self._group_spec_types[group_by_layer[n]]) for n in names
            )
        ):
            logger.warning(
                "Not pairing remote %d-token blocks with local %d-token blocks: "
                "the remote KV layout cannot be split into %d-token units.",
                meta.block_size,
                self.block_size,
                unit,
            )
            return
        logger.info_once(
            "Transferring remote %d-token blocks as %d-token kernel blocks to "
            "pair them with local %d-token blocks.",
            meta.block_size,
            unit,
            self.block_size,
        )
        meta.block_size //= split
        meta.num_blocks *= split
        meta.physical_blocks_per_group = [
            num * (1 if _is_ssm_spec(self._group_spec_types[group]) else split)
            for group, num in enumerate(meta.physical_blocks_per_group)
        ]
        # An MLA block has one head, so a cut in its tokens is contiguous.
        for name, views in meta.layer_meta_tensors.items():
            if not isinstance(self._layer_specs.get(name), MambaSpec):
                meta.layer_meta_tensors[name] = {
                    component: (
                        offset // split,
                        (blocks, heads, tokens // split, channels),
                        (stride // split, *strides),
                    )
                    for component, (
                        offset,
                        (blocks, heads, tokens, channels),
                        (stride, *strides),
                    ) in views.items()
                }
        self._remote_block_splits[meta.engine_id] = split

    def add_remote_agent(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int = 0,
        remote_tp_size: int = 1,
        remote_dcp_size: int = 1,
        remote_pp_rank: int = 0,
        remote_pp_size: int = 1,
    ) -> str:
        """Add the remote NIXL agent and prepare the descriptors for reading cache
        blocks from remote.

        A PP-sharded remote registers each stage separately: every stage holds a
        slice of the layers and is read into the local regions holding them.

        In particular, handle both homogeneous and heterogeneous TP. The former
        requires local rank_i to read from remote rank_i.
        The latter, in the case of D.world_size < P.world_size, requires that a
        local (D) TP worker reads from multiple remote (P) TP workers.
        Conversely, assuming D.world_size > P.world_size, two or more local TP
        workers will read from a single remote TP worker.

        Here's an example for the last case described above (non-MLA):

        rank_offset     p_remote_tp_rank
        (kv split no)
        --------------------------------
            0                 0      Worker0  ---- 1st half of KV ----> Worker0  [ KV Cache ]
                                                                        /
            1                 0      Worker1  ---- 2nd half of KV -----/

            0                 1      Worker2  ---- 1st half of KV ----> Worker1  [ KV Cache ]
                                                                        /
            1                 1      Worker3  ---- 2nd half of KV -----/


                                Decoder TP workers                     Prefix TP workers
                                  (world_size=4)                         (world_size=2)
                                                 tp_ratio = 4 // 2 = 2

        Considering the KV Caches, if P-Worker_i has cache size [2, num_blocksP, kv_heads, block_size, head_dim]
        then D-Worker_j has [2, num_blocksD, kv_heads//tp_ratio, block_size, head_dim]. Mind the "LBHNC" layout format.
        Assuming num_blocksD >= num_blocksP, D-Worker0 reads from P-Worker0 by preparing the kv_heads//tp_ratio
        first heads from all the slots of all the blocks. D-Worker1 will do the same, but reading the second split
        along the kv_heads dimension, and so forth until "tp_ratio" D TP workers have pulled from P-Worker0.

        Note that the above will also hold true for the homogeneous TP case, where tp_ratio evaluates to 1.

        Regarding MLA case, the cache is replicated across TP workers so the rank_offset will just always be 0
        so that the whole cache is shared by "tp_ratio" D TP workers.

        For Mamba hetero-TP, both tp_ratio > 0 (D_TP > P_TP) and
        tp_ratio < 0 (P_TP > D_TP) are supported by the 3-read transfer.
        """  # noqa: E501
        engine_id = nixl_agent_meta.engine_id
        # TODO re-evaluate refreshing for scaling/recovery
        remote_ranks = (remote_pp_rank, remote_tp_rank)
        if remote_ranks in self._remote_agents.get(engine_id, {}):
            logger.debug(
                "Remote agent with engine_id %s and rank"
                "%s already exchanged metadata, skip handshake.",
                engine_id,
                remote_ranks,
            )
            return self._remote_agents[engine_id][remote_ranks]

        assert self.transfer_topo is not None
        transfer_topo = self.transfer_topo
        if (
            self._supports_pp_hma
            and self.pp_size > 1
            and (self._is_hma_required or self._has_packed_cache)
        ):
            if self.block_size != nixl_agent_meta.block_size:
                raise NotImplementedError(
                    "Attention-HMA push requires identical P/D block sizes."
                )
            if remote_tp_size > transfer_topo.tp_size and not self.use_mla:
                raise NotImplementedError(
                    "Attention-HMA push does not support decode TP greater than "
                    "prefill TP yet"
                )
        if remote_pp_size > 1:
            check_remote_pp_supported(self, nixl_agent_meta)
        pairs, remote_groups = self._pair_regions(
            nixl_agent_meta, remote_pp_stage=remote_pp_size > 1
        )
        # Every stage adds the remote cache group its groups pair with.
        remote_group_ids = self.remote_group_ids.setdefault(
            engine_id, list(range(len(self._group_spec_types)))
        )
        for group, remote_group in remote_groups.items():
            remote_group_ids[group] = remote_group
        if remote_pp_size > 1 and not self._groups_match(engine_id):
            raise NotImplementedError(
                "Pulling KV from a pipeline-parallel producer requires the same "
                "KV cache groups on both sides."
            )
        # The push WRITE path is not validated with split remote blocks.
        if self._has_mamba and self.use_mla and self._TRANSFER_MODE == "pull":
            self._split_remote_blocks(nixl_agent_meta)
        stage = self._add_remote_stage(
            nixl_agent_meta, pairs, remote_pp_rank, remote_pp_size
        )

        ### Register remote engine in TransferTopology (idempotent).
        transfer_info = EngineTransferInfo(
            remote_tp_size=remote_tp_size,
            remote_block_size=nixl_agent_meta.block_size,
            remote_block_len=nixl_agent_meta.block_lens[0],
            remote_physical_blocks_per_logical=max(
                nixl_agent_meta.physical_blocks_per_group, default=1
            ),
            remote_dcp_size=remote_dcp_size,
        )
        # This list is indexed by *remote* group: readers zip it positionally
        # against the remote's block ids, so it must never be rewritten in
        # local-group order. Every PP stage advertises the ratios of the groups
        # it holds; a stage that holds none of a group advertises 1, so keep
        # the largest ratio any stage reports.
        advertised = nixl_agent_meta.physical_blocks_per_group
        remote_physical = self._remote_physical_blocks_per_group.get(engine_id)
        if remote_physical is None:
            self._remote_physical_blocks_per_group[engine_id] = list(advertised)
        else:
            for remote_group, num in enumerate(advertised):
                if remote_group < len(remote_physical):
                    remote_physical[remote_group] = max(
                        remote_physical[remote_group], num
                    )
                else:
                    remote_physical.append(num)
        transfer_topo.register_remote_engine(engine_id, transfer_info)
        logger.info("Transfer plan: %s", transfer_topo.describe(engine_id))

        remote_agent_name = self.nixl_wrapper.add_remote_agent(
            nixl_agent_meta.agent_metadata
        )

        self.dst_num_blocks.setdefault(engine_id, nixl_agent_meta.num_blocks)

        # Keep track of remote agent kv caches base addresses.
        self.kv_caches_base_addr[engine_id][remote_tp_rank] = (
            nixl_agent_meta.kv_caches_base_addr
        )
        validate_remote_agent_handshake(
            self, nixl_agent_meta, remote_tp_size, remote_dcp_size
        )

        # Everything this worker can ever exchange with the peer, decided
        # once: which components match, which slice of each this rank owns,
        # and one descriptor per run shape. A request afterwards only picks
        # indices.
        self._prepare_exchange_with(
            engine_id, nixl_agent_meta, remote_tp_rank, remote_agent_name, stage
        )
        return remote_agent_name

    def _prepare_exchange_with(
        self,
        engine_id: EngineId,
        nixl_agent_meta: NixlAgentMetadata,
        peer_tensor_parallel_rank: int,
        peer_agent_name: str,
        stage: _RemoteStage,
    ) -> None:
        """Match components with a peer and lay out their descriptors.

        Matching is by `(layer, component)`. Cache group indices play no part
        in it: two engines may cut the same layers into different groups, and
        the ids are used only to find block tables once a match succeeds.
        """
        peer_placements = deserialize_placements(nixl_agent_meta.component_placements)
        matched = match_placements(
            self._component_placements, peer_placements, only=set(stage.layers)
        )
        if not matched:
            raise RuntimeError(
                f"engine {engine_id} holds none of the components of this "
                f"stage's layers {sorted(stage.layers)[:4]}"
            )
        prepared = prepare_exchange(
            local_placements=self._component_placements,
            peer_placements=peer_placements,
            matched=matched,
            group_of_layer=self.kv_cache_config.transfer_group_index_by_layer,
            local_tensor_parallel_size=self.transfer_tp_size,
            local_tensor_parallel_rank=self.transfer_tp_rank,
            peer_tensor_parallel_size=self.transfer_topo.get_engine_info(
                engine_id
            ).remote_tp_size,
            device_id=self.device_id,
            receiving=self._TRANSFER_MODE == "pull",
            peer_decode_context_parallel_size=self.transfer_topo.get_engine_info(
                engine_id
            ).remote_dcp_size,
            local_decode_context_parallel_rank=self.dcp_rank,
            local_decode_context_parallel_size=self.dcp_size,
        )
        stage.prepared = prepared
        stage.engine_id = engine_id
        stage.peer_placements = {k: peer_placements[k] for k in matched}

        # The peer ranks each cache group exchanges with, which the read path
        # loops over.
        source_ranks = [set(r) for r in self.source_ranks.get(engine_id, [])]
        source_ranks += [set() for _ in self._group_spec_types[len(source_ranks) :]]
        for peer_rank, by_key in prepared.starts.items():
            for group, _ in by_key:
                source_ranks[group].add(peer_rank)
        self.source_ranks[engine_id] = [tuple(sorted(r)) for r in source_ranks]

        # Our own side of the exchange does not depend on which peer rank we
        # are talking to, so it is registered once for the whole stage.
        if stage.local_descs is None and len(prepared.local_descs):
            stage.local_descs = self._register_local_descs(prepared)
        peer_descs = prepared.peer_descs.get(peer_tensor_parallel_rank)
        if peer_descs is not None and len(peer_descs):
            stage.xfer_side_handles[peer_tensor_parallel_rank] = (
                self.nixl_wrapper.prep_xfer_dlist(
                    peer_agent_name, peer_descs, mem_type=self.nixl_memory_type
                )
            )

    def _register_local_descs(self, prepared: PreparedExchange) -> _LocalDescs:
        """Register our side of the exchange with NIXL.

        One list per memory type, because that is what NIXL registers. An
        engine whose caches all live in one kind of memory has a single
        list; one holding some of them on the host has two, and each
        descriptor records which list it landed in and where.
        """
        host = prepared.local_host
        if not self._mixed_mem_types or not host.any():
            return _LocalDescs(
                self.nixl_wrapper.prep_xfer_dlist(
                    "NIXL_INIT_AGENT",
                    prepared.local_descs,
                    mem_type="DRAM" if host.all() else self.nixl_memory_type,
                ),
                {},
            )
        dram_handle = self.nixl_wrapper.prep_xfer_dlist(
            "NIXL_INIT_AGENT", prepared.local_descs[host], mem_type="DRAM"
        )
        handle = self.nixl_wrapper.prep_xfer_dlist(
            "NIXL_INIT_AGENT",
            prepared.local_descs[~host],
            mem_type=self.nixl_memory_type,
        )
        # A row covers `count` blocks, so expand to one entry per descriptor
        # id, which is what a request indexes.
        blocks = prepared.local_descs[:, 4].astype(np.int64)
        desc_is_dram = np.repeat(host, blocks)
        desc_pos = np.empty(desc_is_dram.size, dtype=np.int64)
        for in_list in (desc_is_dram, ~desc_is_dram):
            desc_pos[in_list] = np.arange(int(in_list.sum()))
        return _LocalDescs(
            handle,
            {},
            dram_handle=dram_handle,
            desc_is_dram=desc_is_dram,
            desc_pos=desc_pos,
        )

    def _add_remote_stage(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        pairs: list[RegionPair],
        pp_rank: int,
        pp_size: int,
    ) -> _RemoteStage:
        """Register one PP stage of a remote engine (the whole engine when
        `pp_size` is 1) once for all its TP ranks."""
        engine_id = nixl_agent_meta.engine_id
        num_regions = len(nixl_agent_meta.kv_caches_base_addr)
        stage = _RemoteStage(
            pp_rank=pp_rank,
            pairs=pairs,
            layers=sorted(
                {
                    name
                    for members in nixl_agent_meta.region_members
                    for name in members
                    if name in self._region_by_layer
                }
            ),
            region_num_blocks=nixl_agent_meta.region_num_blocks
            or [nixl_agent_meta.num_blocks] * num_regions,
        )
        stages = self._remote_stages.setdefault(engine_id, {})
        # Another TP rank of the stage may have registered it already.
        if stages.setdefault(pp_rank, stage).pairs != pairs:
            raise RuntimeError(
                f"The TP ranks of PP stage {pp_rank} of engine {engine_id} lay "
                "out their KV regions differently."
            )
        # Checked whenever every stage is known, so a retried handshake
        # checks again.
        if len(stages) == pp_size and sorted(
            name for s in stages.values() for name in s.layers
        ) != sorted(self._region_by_layer):
            raise RuntimeError(
                f"The {pp_size} PP stages of engine {engine_id} do not hold "
                "every local KV layer exactly once."
            )
        return stages[pp_rank]

    def _single_remote_stage(self, engine_id: EngineId) -> _RemoteStage:
        """The only stage of a remote engine that runs PP=1."""
        (stage,) = self._remote_stages[engine_id].values()
        return stage

    def sync_recved_kv_to_device(self, req_id: str, meta: ReqMeta):
        """Copy recved kv from host buffer to device."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        local_block_ids = meta.local_block_ids
        # The h2d block copies below are intentionally synchronous.
        with gpu_sync_allowed():
            # NIXL fills each layer's host buffer only at its own group's
            # blocks, and layers of different groups share device tensors.
            for group, block_ids in zip(
                self.kv_cache_config.transfer_groups, local_block_ids
            ):
                self.copy_blocks(
                    {n: self.host_xfer_buffers[n] for n in group.layer_names},
                    {n: self.device_kv_caches[n] for n in group.layer_names},
                    block_ids,
                    block_ids,
                    "h2d",
                )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "synced recved kv of request[%s] to device kv buffer,"
                "local_block_ids: %s. ",
                req_id,
                ",".join(map(str, local_block_ids)),
            )

    def save_kv_to_host(self, metadata: NixlConnectorMetadata):
        """Copy kv from device to host buffer."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        # The d2h block copies below are intentionally synchronous.
        with gpu_sync_allowed():
            for req_id, meta in metadata.reqs_to_save.items():
                meta.local_block_ids = self._logical_to_kernel_block_ids(
                    meta.local_block_ids, self._physical_blocks_per_group
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "save_load_kv for request[%s] to host xfer buffer."
                        "local_block_ids: %s. ",
                        req_id,
                        ",".join(map(str, meta.local_block_ids)),
                    )
                # blocking
                block_ids = [
                    block_id for group in meta.local_block_ids for block_id in group
                ]
                self.copy_blocks(
                    self.device_kv_caches,
                    self.host_xfer_buffers,
                    block_ids,
                    block_ids,
                    "d2h",
                )

    def post_process_device_kv_on_receive(
        self,
        block_size_ratio: int,
        block_ids_list: list[tuple[int, list[int], range]],
        convert: bool = True,
    ):
        """Post process device kv cache after receiving from remote.

        3 types of conversion supported (`convert`):
            * kv_cache_postprocess_layout => convert from HND to NHD
            * kv_cache_postprocess_blksize => convert from small block size
              to large block size
            * kv_cache_postprocess_blksize_and_layout => convert from small
              block size to large block size and convert from HND to NHD

        The transfer only covers `covered_sub_blocks` remote-sized
        sub-blocks of each request's local attention blocks; the rest was
        clipped when pairing local and remote blocks from the last token
        (`_pair_blocks`). Those blocks were
        excluded from the scheduler's alloc-time KV zeroing (which would race
        the RDMA write), so everything outside the covered range is zeroed here.
        Stale bytes would otherwise surface as garbage or NaNs once decode
        grows into the untransferred tail.
        """
        if len(self.device_kv_caches) == 0:
            return
        assert block_size_ratio >= 1, "Only nP < nD supported currently."
        assert self.transfer_topo is not None
        if not convert:
            logger.debug(
                "Post-processing device kv cache on receive by zeroing "
                "untransferred blocks."
            )
        elif self.enable_permute_local_kv and block_size_ratio > 1:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger and permuting layout from HND"
                " to NHD.",
                block_size_ratio,
            )
        elif self.enable_permute_local_kv:
            logger.debug(
                "Post-processing device kv cache on receive by permuting layout"
                "from HND to NHD."
            )
        else:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger.",
                block_size_ratio,
            )

        for group, block_ids, covered_sub_blocks in block_ids_list:
            attn_caches = [
                self.device_kv_caches[name]
                for name in self.kv_cache_config.transfer_groups[group].layer_names
            ]
            # Older call sites pass a covered count; `_pair_blocks`
            # records a range of remote-sized sub-blocks.
            if isinstance(covered_sub_blocks, int):
                covered_sub_blocks = range(covered_sub_blocks)
            # Blocks the transfer didn't write: the token tail of the last
            # partially covered block, then everything beyond it, and the token
            # head of the first one, then everything before it.
            covered_blocks, sub_blocks_in_last = divmod(
                covered_sub_blocks.stop, block_size_ratio
            )
            first_stale = covered_blocks + (1 if sub_blocks_in_last else 0)
            head_blocks, sub_blocks_in_head = divmod(
                covered_sub_blocks.start, block_size_ratio
            )
            has_stale = head_blocks > 0 or first_stale < len(block_ids)
            indices = None
            if convert or has_stale:
                indices = async_tensor_h2d(block_ids, attn_caches[0].device, torch.long)

            if convert:
                for cache in attn_caches:
                    if self.enable_permute_local_kv:
                        kv_postprocess_blksize_and_layout_on_receive(
                            cache, indices, block_size_ratio
                        )
                    elif KVCacheLayout[self.kv_cache_layout].is_block_contiguous:
                        # Token-major blocks get the sub-blocks in token order.
                        kv_postprocess_blksize_on_receive(
                            cache, indices, block_size_ratio
                        )

            if sub_blocks_in_last:
                last_block_id = block_ids[covered_blocks]
                for cache in attn_caches:
                    # Attention caches are [B, H, N, C]: tokens on dim 2.
                    sub_block_tokens = cache.shape[2] // block_size_ratio
                    zero_from = sub_blocks_in_last * sub_block_tokens
                    cache[last_block_id, :, zero_from:].zero_()
            if sub_blocks_in_head:
                for cache in attn_caches:
                    sub_block_tokens = cache.shape[2] // block_size_ratio
                    zero_to = sub_blocks_in_head * sub_block_tokens
                    cache[block_ids[head_blocks], :, :zero_to].zero_()
            if has_stale:
                assert indices is not None
                stale_ids = torch.cat((indices[:head_blocks], indices[first_stale:]))
                for cache in attn_caches:
                    cache.index_fill_(0, stale_ids, 0)

    def post_process_device_kv_on_receive_heterogeneous_attn(
        self, block_ids: list[int]
    ):
        """Post process device kv cache after receiving from remote
        for heterogeneous attention.
        """
        assert self.enable_heterogeneous_attn_post_process

        indices = torch.tensor(block_ids, device=self.device_type, dtype=torch.long)

        for _, cache_or_caches in self.device_kv_caches.items():
            current_platform.pack_kv_cache(
                kv_cache=cache_or_caches,
                indices=indices,
            )

    def _leaves_dram_xfer_to_host_leader(self) -> bool:
        """Whether this rank leaves the DRAM regions' NIXL work to its node's
        HiSparse host leader.

        A HiSparse host pool shared by a node's TP ranks (one mmap per node)
        is registered with NIXL and filled by the node's host leader alone:
        every rank would otherwise register the same pages on every NIC and
        READ the same host KV into them. Private pools are unaffected.
        """
        if not (
            self._mixed_mem_types and self.kv_cache_config.hisparse_shared_host_pool
        ):
            return False
        leader = get_hisparse_host_leader_rank(self.vllm_config, self.tp_rank)
        skip = self.tp_rank != leader
        logger.info(
            "HiSparse host pool: NIXL DRAM registration and reads on host "
            "leader TP rank %d only (tp_rank=%d, skip=%s)",
            leader,
            self.tp_rank,
            skip,
        )
        return skip

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Get transfers that completed on this specific worker.

        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        assert self.transfer_topo is not None
        done_sending = self._get_new_notifs()
        done_recving, newly_failed = self._pop_done_transfers(self._recving_transfers)
        if newly_failed:
            self._recv_failures.update(newly_failed)

        done_sending.update(self._replicated_pcp_done_sending)
        self._replicated_pcp_done_sending.clear()
        done_sending.update(self._expired_send_reqs)
        self._expired_send_reqs.clear()

        # Process receive failures reported by background threads. Each
        # producer already recorded a specific metric (handshake or
        # notification), so only the failure bookkeeping runs here.
        while not self._failed_recv_reqs.empty():
            try:
                req_id = self._failed_recv_reqs.get_nowait()
            except queue.Empty:
                break
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )

        failed_recv_reqs: set[ReqId] = set()
        if self._recv_failures:
            # Keep failure bookkeeping independent of healthy request count.
            for req_id in tuple(self._recv_failures):
                if req_id not in self._recving_metadata:
                    self._recv_failures.remove(req_id)
                elif req_id not in self._recving_transfers:
                    self._recv_failures.remove(req_id)
                    failed_recv_reqs.add(req_id)
            done_recving.update(failed_recv_reqs)
        # KV read while the remote may have released the blocks must not be used.
        failed_recv_reqs |= self._get_lease_lapsed_recvs(
            done_recving - failed_recv_reqs
        )

        if len(done_sending) > 0 or len(done_recving) > 0:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving (%s failed)",
                self.tp_rank,
                len(done_sending),
                len(done_recving),
                len(failed_recv_reqs),
            )

        block_ids_for_blocksize_post_process = defaultdict(list)
        block_ids_for_heterogeneous_attn_post_process = list[list[int]]()
        direct_device_recving = set[str]()
        post_processed = set[str]()
        for req_id in done_recving:
            # clean up metadata for completed requests
            meta = self._recving_metadata.pop(req_id, None)
            assert meta is not None, f"{req_id} not found in recving_metadata list"

            # Skip KV sync and post-processing for failed requests
            if req_id in failed_recv_reqs:
                self._pending_recv_notifs.pop(req_id, None)
                if self._report_invalid_block_ids:
                    self._invalid_block_ids.put(set(meta.local_block_ids[0]))
                logger.warning(
                    "Skipping KV post-processing for failed request %s",
                    req_id,
                )
                continue

            self._send_pending_recv_notifs(req_id)
            assert meta.remote is not None
            if self.use_host_buffer:
                self.sync_recved_kv_to_device(req_id, meta)

            direct_device_recving.add(req_id)
            self._zero_stale_pages(meta)

            # Post processing for heteroblocksize/layout, and for blocks the
            # transfer clipped. _pair_blocks records the covered
            # sub-block range per request in meta.covered_sub_blocks.
            remote_info = self.transfer_topo.get_engine_info(meta.remote.engine_id)
            block_size_ratio = self.transfer_topo.block_size_ratio(
                remote_info.remote_block_size
            )
            hetero_ppl = (
                remote_info.remote_physical_blocks_per_logical
                != self._physical_blocks_per_logical_kv_block
            )
            if block_size_ratio > 1 or self.enable_permute_local_kv or hetero_ppl:
                remote_group_ids = self.remote_group_ids[meta.remote.engine_id]
                for g, local_group in enumerate(meta.local_block_ids):
                    if not local_group or _is_ssm_spec(self._group_spec_types[g]):
                        continue
                    # Range of remote-sized sub-blocks the transfer covered;
                    # everything outside it was clipped and must be zeroed.
                    covered_sub_blocks = (
                        meta.covered_sub_blocks[g]
                        if meta.covered_sub_blocks is not None
                        else range(
                            min(
                                len(local_group) * block_size_ratio,
                                len(meta.remote.block_ids[remote_group_ids[g]]),
                            )
                        )
                    )
                    block_ids_for_blocksize_post_process[block_size_ratio].append(
                        (g, local_group, covered_sub_blocks)
                    )
                    post_processed.add(req_id)
            # post processing for heterogeneous attention
            if self.enable_heterogeneous_attn_post_process:
                block_ids_for_heterogeneous_attn_post_process.append(
                    meta.local_block_ids[0]
                )
                post_processed.add(req_id)
        for (
            block_size_ratio,
            block_ids_list,
        ) in block_ids_for_blocksize_post_process.items():
            # MLA never needs the block-size/layout conversion, but its
            # clipped blocks still need zeroing.
            convert = not self.use_mla and (
                block_size_ratio > 1 or self.enable_permute_local_kv
            )
            self.post_process_device_kv_on_receive(
                block_size_ratio, block_ids_list, convert
            )

        for block_ids in block_ids_for_heterogeneous_attn_post_process:
            self.post_process_device_kv_on_receive_heterogeneous_attn(block_ids)

        self._sync_device_after_direct_recv(direct_device_recving)

        if self.deferred_recv_report is not None:
            self.deferred_recv_report.on_step(post_processed)
            done_recving = (
                done_recving - post_processed
            ) | self.deferred_recv_report.ready()

        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recv_reqs,
        )

    def get_finished(self) -> tuple[set[str], set[str]]:
        """Compatibility wrapper for the legacy completion API."""
        results = self.get_transfer_results()
        return results.finished_sending, results.finished_recving

    def _sync_device_after_direct_recv(self, done_recving: set[str]) -> None:
        """Make direct NIXL writes visible before model execution."""
        requires_sync = current_platform.is_rocm() and self._has_mamba
        if self.use_host_buffer or not done_recving or not requires_sync:
            return

        torch.accelerator.synchronize()

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer notification.

        Subclasses must implement this to handle mode-specific notifications.
        """
        raise NotImplementedError

    def _get_lease_lapsed_recvs(self, done_recving: set[ReqId]) -> set[ReqId]:
        """Completed receives whose remote lease may have lapsed mid-read."""
        return set()

    def _step_housekeeping(self) -> None:
        """Per-step work kept out of get_transfer_results(), which may be
        polled between steps. Called at the end of start_load_kv()."""
        # Reap expired leases, so as not to strand blocks on remote.
        self._reap_expired_send_leases(self._expired_send_reqs)
        self._cleanup_remote_engines()

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        """Reclaim expired send-side KV leases into `done_sending`.

        `_reqs_to_send` is not ordered by expiry: heartbeats update the
        deadline in place, and mixed TTLs share the map, so a live head
        entry can sit in front of already-expired ones. Scan every entry
        rather than stopping at the first still-live request.
        """
        if not self._reqs_to_send:
            return
        now = time.perf_counter()
        # Blocks still being sent stay leased until their transfer ends.
        expired = [
            req_id
            for req_id, expires in self._reqs_to_send.items()
            if now >= expires and not self._has_inflight_send(req_id)
        ]
        for req_id in expired:
            count = self.consumer_notification_counts_by_req.pop(req_id, 0)
            self.expected_consumer_notifications_by_req.pop(req_id, None)
            self.xfer_stats.record_kv_expired_req()
            logger.warning(
                "Releasing expired KV blocks for request %s which were "
                "retrieved by %d remote worker(s) before lease expired.",
                req_id,
                count,
            )
            self._reqs_to_process.remove(req_id)
            del self._reqs_to_send[req_id]
            done_sending.add(req_id)

    def _has_inflight_send(self, req_id: str) -> bool:
        """Whether this worker is still sending the request's KV blocks."""
        return False

    def _handle_heartbeat(self, payload: str) -> None:
        """Extend leases for requests referenced in a heartbeat.

        Args:
            payload: comma-separated P-side request IDs, e.g.
                     "req_abc,req_def".

        """
        new_expiry = time.perf_counter() + self._lease_extension
        for req_id in payload.split(","):
            if req_id in self._reqs_to_send:
                old = self._reqs_to_send[req_id]
                self._reqs_to_send[req_id] = max(old, new_expiry)
                logger.debug(
                    "Heartbeat extended lease for request %s "
                    "by %ds (old_expiry=%.1f, new_expiry=%.1f)",
                    req_id,
                    self._lease_extension,
                    old,
                    new_expiry,
                )

    def _pop_done_transfers(
        self, transfers: dict[str, list[int]]
    ) -> tuple[set[str], set[str]]:
        """Poll transfers, retaining handles until they can be released.

        Args:
            transfers: Outstanding handles by request, updated in place.

        Returns:
            Requests with no outstanding handles and requests with observed
            failures. Failed requests may still have outstanding handles.

        """
        done_req_ids: set[str] = set()
        failed_req_ids: set[str] = set()
        for req_id, handles in list(transfers.items()):
            in_progress = []
            for handle in handles:
                try:
                    xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                    if xfer_state == "DONE":
                        self.xfer_stats.record_transfer(
                            self._try_get_xfer_telemetry(handle)
                        )
                        self.nixl_wrapper.release_xfer_handle(handle)
                    elif xfer_state == "PROC":
                        in_progress.append(handle)
                    else:
                        self._log_failure(
                            failure_type="transfer_failed",
                            req_id=req_id,
                            xfer_state=xfer_state,
                        )
                        if not self._handle_failed_transfer(
                            req_id, handle, failed_req_ids
                        ):
                            in_progress.append(handle)
                except Exception as e:
                    self._log_failure(
                        failure_type="transfer_exception",
                        req_id=req_id,
                        error=e,
                    )
                    if not self._handle_failed_transfer(
                        req_id, handle, failed_req_ids, error=e
                    ):
                        in_progress.append(handle)

            if not in_progress:
                done_req_ids.add(req_id)
                del transfers[req_id]
            else:
                transfers[req_id] = in_progress
        return done_req_ids, failed_req_ids

    def _try_get_xfer_telemetry(self, handle: int):
        """Return NIXL transfer telemetry, or None when it is unavailable.

        A NIXL build without telemetry raises from `get_xfer_telemetry` even
        when the agent was created with `capture_telemetry=True`. Missing
        stats must not fail a transfer that NIXL reported as DONE.
        """
        try:
            return self.nixl_wrapper.get_xfer_telemetry(handle)
        except Exception as e:
            logger.warning_once(
                "NIXL transfer telemetry is unavailable (%s); KV transfer "
                "stats will be omitted. Transfers are unaffected.",
                type(e).__name__,
            )
            return None

    def _try_release_xfer_handle(self, req_id: str, handle: int) -> bool:
        """Release a handle, returning False if the caller must retain it."""
        try:
            self.nixl_wrapper.release_xfer_handle(handle)
        except Exception as e:
            # A status error does not guarantee that the backend stopped DMA.
            self._log_failure(
                failure_type="transfer_release_failed",
                msg="Retaining handle and blocks until release succeeds",
                req_id=req_id,
                error=e,
            )
            return False
        return True

    def _handle_failed_transfer(
        self,
        req_id: str,
        handle: int | None,
        failed_req_ids: set[str] | None = None,
        record_failed_transfer: bool = True,
        error: BaseException | None = None,
    ) -> bool:
        """Record a failure and release its handle, returning False to retain it.

        Args:
            req_id: The request ID.
            handle: The transfer handle.
            failed_req_ids: Requests observed as failed; each stays listed
                until it has no outstanding handles.
            record_failed_transfer: Whether to count the failure toward the
                transport-failure metric. Callers that already recorded a more
                specific metric (eg KV expiry, reported separately from
                transport failures) pass False.
            error: The exception that failed the transfer, if any. A lost
                connection invalidates the remote engine.

        """
        if record_failed_transfer:
            self.xfer_stats.record_failed_transfer()
            if (
                self._TRANSFER_MODE == "pull"
                and (meta := self._recving_metadata.get(req_id)) is not None
                and meta.remote is not None
            ):
                self._failed_remote_engines.add(meta.remote.engine_id)
                if nixlRemoteDisconnectError is not None and isinstance(
                    error, nixlRemoteDisconnectError
                ):
                    self._disconnected_remote_engines.add(meta.remote.engine_id)
        if failed_req_ids is not None:
            failed_req_ids.add(req_id)
        return handle is None or self._try_release_xfer_handle(req_id, handle)

    def _send_pending_recv_notifs(self, req_id: str) -> None:
        """Send notifications deferred by split DRAM/VRAM reads."""
        for agent_name, notif_id in self._pending_recv_notifs.pop(req_id, []):
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=req_id,
                    error=e,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()

    def _send_heartbeats(self, metadata: NixlConnectorMetadata) -> None:
        """Send heartbeats to remote engines, extending the lease on KV blocks."""
        now = time.perf_counter()
        for engine_id, hb_info in metadata.heartbeat_by_engine.items():
            # Proactive handshake (this request may still be in waiting queue) so
            # the **next** heartbeat for this remote can go through.
            if (
                self._ensure_handshake(
                    engine_id,
                    hb_info.host,
                    hb_info.port,
                    hb_info.tp_size,
                    hb_info.dcp_size,
                    hb_info.pp_size,
                    self._hb_handshake_notif_only,
                )
                is not None
            ):
                continue  # handshake is still pending

            # Refresh the TTL: a heartbeat means the router still paired this P-D,
            # so requests are still waiting on this engine
            self._engine_last_active[engine_id] = time.perf_counter()
            hb_msg = (HB_NOTIF_PREFIX + ",".join(hb_info.req_ids)).encode()
            all_sent = True
            for agent_name in self._remote_agents[engine_id].values():
                try:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=hb_msg)
                except Exception:
                    all_sent = False
                    logger.debug(
                        "Failed to send heartbeat to engine %s",
                        engine_id,
                        exc_info=True,
                    )
            clock_offset = self._engine_clock_offset.get(engine_id)
            if all_sent and clock_offset is not None:
                # Only count rounds that reached every remote rank.
                for remote_req_id, (expiry, extension) in hb_info.leases.items():
                    if "," in remote_req_id:
                        # Heartbeats are comma-separated: P can't match this id.
                        continue
                    self._record_heartbeat_sent(
                        (engine_id, remote_req_id),
                        now,
                        expiry - clock_offset,
                        extension,
                    )
        if metadata.heartbeat_by_engine:
            # Expired leases no longer matter: the read is declined either way.
            self._remote_leases = {
                k: d for k, d in self._remote_leases.items() if d > now
            }

    def _record_heartbeat_sent(
        self, key: tuple[EngineId, str], now: float, deadline: float, extension: int
    ) -> None:
        """Mirror the remote's `_handle_heartbeat` for a heartbeat sent at `now`:
        a live lease (initial `deadline`, our clock) renews to `now + extension`;
        a lapsed one stays lapsed, as its deadline no longer moves."""
        lease = self._remote_leases.setdefault(key, deadline)
        if now + self._lease_safety_margin <= lease:
            self._remote_leases[key] = max(lease, now + extension)

    @staticmethod
    def _logical_to_kernel_block_ids(
        block_ids: BlockIds, physical_blocks_per_group: Sequence[int]
    ) -> BlockIds:
        """Expand each group's block ids to the kernel blocks they span, e.g.
        `[1, 3]` at 2 kernel blocks per block to `[2, 3, 6, 7]`."""
        if all(num == 1 for num in physical_blocks_per_group):
            return block_ids
        return [
            expand_block_ids(group, num).tolist()
            for group, num in zip(block_ids, physical_blocks_per_group)
        ]

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Get the KV transfer stats for the connector."""
        # Clear stats for next iteration
        if not self.xfer_stats.is_empty():
            return self.xfer_stats.clone_and_reset()
        return None

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return and clear the set of block IDs that failed to load.

        This is called by the scheduler to identify blocks that need
        to be retried after a NIXL transfer failure.
        """
        # Drain the queue (thread-safe, no lock needed).
        result: set[int] = set()
        while not self._invalid_block_ids.empty():
            try:
                result.update(self._invalid_block_ids.get_nowait())
            except queue.Empty:
                break
        return result

    def _evict_stale_engines(self) -> None:
        """Scan for and evict remote engines that have exceeded their TTL.

        Called from the main thread in when a new remote engine appears.
        We can only go OOM as we discover and register a new remote, therefore we make
        sure we clean up stale engine data structures before then. This invariant
        prevents us from using background threads, though memory usage is not guaranteed
        to be "optimal" until a new handshake is performed.

        Engines with active transfers, heartbeats or pending handshakes cannot
        be stale:
        - Reads stamp _engine_last_active when they are issued, and engines a
          transfer is still reading from are held back explicitly, since the
          stamp is not refreshed while the read runs.
        - Heartbeats stamp it too, so an engine stays registered while this
          instance holds requests waiting on it.
        - Pending handshakes don't have an _engine_last_active entry yet
        """
        # NOTE (NickLucche): This does NOT currently prevent OOMing if a huge number
        # of remote engines is registered all at once (adding a background cleanup
        # thread wouldnt help either).
        # If that scenario is plausible, we can follow up with an LRU eviction policy.
        if self._engine_ttl <= 0:
            return

        now = time.perf_counter()
        stale = [
            eid
            for eid, last_active in list(self._engine_last_active.items())
            if now - last_active > self._engine_ttl
        ]
        if not stale:
            return
        busy = self._engines_with_inflight_transfers()
        for eid in stale:
            if eid not in busy:
                self._cleanup_remote_engine(eid)

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        """Remote engines a transfer is still reading from.

        The timestamp is stamped when a read is issued and not refreshed while
        it runs, so a transfer that outlives the TTL leaves its engine looking
        idle. A peer that has lost its NIC holds one indefinitely.
        """
        return {
            meta.remote.engine_id
            # Snapshot: push evicts from its writer thread too.
            for req_id in list(self._recving_transfers)
            if (meta := self._recving_metadata.get(req_id)) is not None
            and meta.remote is not None
        }

    def _track_remote_engine_replacement(
        self, engine_id: EngineId, host: str, port: int
    ) -> None:
        """Record the engine currently serving a pull peer address."""
        # TODO: Also handle push mode, which handshakes in both directions.
        if self._TRANSFER_MODE != "pull":
            return
        previous = self._engine_by_address.get((host, port))
        self._engine_by_address[(host, port)] = engine_id
        if previous is None or previous == engine_id:
            return
        logger.info(
            "Remote engine at %s:%d changed from %s to %s.",
            host,
            port,
            previous,
            engine_id,
        )

    def _cleanup_remote_engines(self) -> None:
        """Release replaced or locally invalid pull peers after their reads drain."""
        # TODO: Also handle push mode, which handshakes in both directions.
        if self._TRANSFER_MODE != "pull":
            return
        # A background handshake may be loading native metadata with the GIL
        # released. Defer both probing and cleanup until it has finished.
        with self._handshake_lock:
            if self._handshake_futures:
                return
            replaced = self._remote_agents.keys() - self._engine_by_address.values()
        now = time.perf_counter()
        for engine_id in self._failed_remote_engines - self._invalid_remote_engines:
            if engine_id in self._disconnected_remote_engines:
                # Skip an engine whose agents were already removed (no NIXL state left).
                if engine_id in self._remote_agents:
                    # The metadata may still be loaded; the connection is not.
                    logger.warning(
                        "NIXL lost the connection to remote engine %s.", engine_id
                    )
                    self._mark_remote_engine_invalid(engine_id, now)
                continue
            agents = self._remote_agents.get(engine_id, {}).values()
            try:
                # No descriptors: query local existence, not peer health.
                if not all(map(self.nixl_wrapper.check_remote_metadata, agents)):
                    self._mark_remote_engine_invalid(engine_id, now)
            except Exception:
                logger.warning(
                    "Could not check local NIXL metadata for engine %s.",
                    engine_id,
                    exc_info=True,
                )
        self._failed_remote_engines.clear()
        self._disconnected_remote_engines.clear()
        # Invalid peers keep rejecting new reads until their backoff has elapsed.
        invalid = {
            engine_id
            for engine_id in self._invalid_remote_engines
            if self._invalid_engine_backoff.get(engine_id, (0.0, 0.0))[1] <= now
        }
        if not replaced and not invalid:
            return
        # _recving_metadata is only accessed from this (main) thread.
        busy = {
            meta.remote.engine_id
            for meta in self._recving_metadata.values()
            if meta.remote is not None
        }
        # Replaced peers can still serve queued requests. Invalid peers reject
        # new reads, but must retain descriptors until outstanding handles end.
        invalid -= self._engines_with_inflight_transfers()
        for engine_id in (replaced - busy) | invalid:
            self._cleanup_remote_engine(engine_id, log_eviction=False)
            logger.info(
                "Released NIXL state for replaced or locally invalid remote engine %s.",
                engine_id,
            )

    def _mark_remote_engine_invalid(self, engine_id: EngineId, now: float) -> None:
        """Schedule release of an engine whose local NIXL metadata is gone.

        The first invalidation is released as soon as reads drain. Repeats
        before the peer has stayed healthy for the max backoff double the
        delay, during which reads fail fast instead of re-handshaking.
        """
        # Forget engines that have stayed healthy long enough.
        for eid, (_, release_at) in list(self._invalid_engine_backoff.items()):
            if now - release_at > _INVALID_PEER_MAX_BACKOFF_S:
                del self._invalid_engine_backoff[eid]
        prev = self._invalid_engine_backoff.get(engine_id)
        backoff = 0.0
        if prev is not None:
            backoff = min(
                max(2 * prev[0], _INVALID_PEER_MIN_BACKOFF_S),
                _INVALID_PEER_MAX_BACKOFF_S,
            )
        self._invalid_engine_backoff[engine_id] = (backoff, now + backoff)
        self._invalid_remote_engines.add(engine_id)
        logger.warning(
            "Local NIXL metadata for remote engine %s was invalidated; "
            "re-handshaking after reads drain%s.",
            engine_id,
            f" and a {backoff:.0f}s backoff" if backoff else "",
        )

    def _cleanup_remote_engine(
        self, engine_id: EngineId, *, log_eviction: bool = True
    ) -> None:
        """Remove all state for a single remote engine.

        Releases NIXL resources (dlist handles, remote agents) and clears
        all per-engine data structures. Used by TTL eviction, replaced/invalid
        peer cleanup and shutdown.
        """
        assert engine_id in self._remote_agents

        # Notif-only engines (push-mode D side) have no stages.
        for stage in self._remote_stages.pop(engine_id, {}).values():
            self._release_stage_handles(stage)
        # Pop under the handshake lock; NIXL teardown stays outside it.
        with self._handshake_lock:
            agents = self._remote_agents.pop(engine_id)
            for address, eid in list(self._engine_by_address.items()):
                if eid == engine_id:
                    del self._engine_by_address[address]
        for agent_name in agents.values():
            self.nixl_wrapper.remove_remote_agent(agent_name)

        self._failed_remote_engines.discard(engine_id)
        self._disconnected_remote_engines.discard(engine_id)
        self._invalid_remote_engines.discard(engine_id)

        self.kv_caches_base_addr.pop(engine_id, None)
        self.dst_num_blocks.pop(engine_id, None)
        self.source_ranks.pop(engine_id, None)
        self.remote_group_ids.pop(engine_id, None)
        self._remote_physical_blocks_per_group.pop(engine_id, None)
        self._remote_block_splits.pop(engine_id, None)
        self._push_senders.pop(engine_id, None)
        if self.transfer_topo is not None:
            self.transfer_topo.unregister_remote_engine(engine_id)

        # Drop the cached clock offset; it is re-measured on the next handshake.
        self._engine_clock_offset.pop(engine_id, None)
        # A just-completed handshake may not have recorded activity yet, so
        # tolerate a missing entry.
        last_active = self._engine_last_active.pop(engine_id, None)
        if log_eviction and last_active is not None:
            logger.info(
                "Evicted stale remote engine %s (inactive for %.1fs).",
                engine_id,
                time.perf_counter() - last_active,
            )

    def __del__(self):
        with contextlib.suppress(Exception):
            self.shutdown()

    def _release_local_xfer_handles(self) -> None:
        """Release every stage's own side of its prepared descriptors."""
        for stages in self._remote_stages.values():
            for stage in stages.values():
                self._release_stage_handles(stage, peer=False)

    def _release_stage_handles(self, stage: _RemoteStage, *, peer: bool = True) -> None:
        """Give back the NIXL descriptor lists a stage holds.

        Our own list is registered once per stage, so it is released with
        the stage rather than per peer rank.
        """
        if peer:
            for handle in stage.xfer_side_handles.values():
                self.nixl_wrapper.release_dlist_handle(handle)
            stage.xfer_side_handles = {}
        descs, stage.local_descs = stage.local_descs, None
        if descs is not None:
            for handle in (descs.handle, descs.dram_handle):
                if handle is not None:
                    self.nixl_wrapper.release_dlist_handle(handle)

    def _finish_shutdown(self) -> None:
        self._recving_transfers.clear()
        try:
            self._release_local_xfer_handles()
        except Exception:
            logger.exception("NIXL dlist-handle release failed at shutdown.")
        try:
            for engine_id in list(self._remote_agents):
                self._cleanup_remote_engine(engine_id, log_eviction=False)
        except Exception:
            logger.exception("NIXL remote-engine cleanup failed at shutdown.")
        try:
            if not self._kv_unregistered:
                for desc in self._registered_descs:
                    self.nixl_wrapper.deregister_memory(desc)
        finally:
            self._registered_descs.clear()
            # Drop cache references before their owners release registered
            # host memory; handshake futures may outlive model-runner shutdown.
            self.device_kv_caches = {}
            self.host_xfer_buffers = {}

    def _create_nixl_wrapper(self) -> Any:
        # Each restored copy of the process needs a new agent name.
        wrapper = self._nixl_wrapper_cls(str(uuid.uuid4()), self._nixl_agent_config)
        for backend, params in self._nixl_backend_params:
            wrapper.create_backend(backend, params)
        return wrapper

    def checkpoint_prepare(self) -> None:
        # Preparing is refused unless the agent is created at restore.
        if self._has_agent:
            logger.warning_once(
                "This process created its NIXL agent at a checkpoint restore, so "
                "a checkpoint of it cannot be restored. Preparing and restoring "
                "in place still works."
            )

    def checkpoint_restore(self) -> None:
        """Create a new agent under the restored engine id."""
        if self._has_agent:
            # Let pending handshakes finish, then drop the old agent's peers.
            self._handshake_initiation_executor.submit(lambda: None).result()
            self._release_local_xfer_handles()
            for peer in list(self._remote_agents):
                self._cleanup_remote_engine(peer, log_eviction=False)
        self.nixl_wrapper = self._create_nixl_wrapper()
        self._has_agent = True
        engine_id = self.kv_transfer_config.engine_id
        assert engine_id is not None
        local_state: tuple[dict[EngineId, Any], ...] = (
            self.kv_caches_base_addr,
            self.dst_num_blocks,
        )
        for state in local_state:
            state[engine_id] = state.pop(self.engine_id)
        if self.transfer_topo is not None:
            self.transfer_topo.engine_id = engine_id
        self.engine_id = engine_id

    def shutdown(self) -> None:
        """Shutdown the connector worker."""
        if not hasattr(self, "_handshake_initiation_executor"):
            # error happens during init, no need to shutdown
            return
        self._handshake_initiation_executor.shutdown(wait=False)
        for handles in self._recving_transfers.values():
            for handle in handles:
                self.nixl_wrapper.release_xfer_handle(handle)
        self._recving_transfers.clear()
        self._finish_shutdown()
