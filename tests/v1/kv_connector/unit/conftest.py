# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.platforms import current_platform


@pytest.fixture(autouse=True)
def _mock_cpu_backend_block_sizes(monkeypatch):
    """Mock the CPU attention backend's kernel block-size declaration.

    Connector unit tests exercise transfer logic, never the attention
    kernel, and hard-code block_size=16. On CPU-only machines
    `CPUAttentionBackend` declares `MultipleOf(32)` (#54042), so every
    worker construction would fail in `select_common_block_size` before
    reaching the code under test.
    """
    if not current_platform.is_cpu():
        return
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend

    monkeypatch.setattr(
        CPUAttentionBackend,
        "get_supported_kernel_block_sizes",
        staticmethod(lambda kv_cache_spec=None: [MultipleOf(16)]),
    )


@pytest.fixture(autouse=True)
def _fake_remote_layer_meta_tensors(monkeypatch):
    """Remote metadata under test advertises no views, so stand in for them
    (see `fake_remote_layer_meta_tensors`)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )

    from tests.v1.kv_connector.unit.utils import (
        fake_remote_component_placements,
    )

    prepare = NixlBaseConnectorWorker._prepare_exchange_with

    def with_peer_placements(self, engine_id, meta, *args, **kwargs):
        remote_tp_size = self.transfer_topo.get_engine_info(engine_id).remote_tp_size
        fake_remote_component_placements(self, meta, remote_tp_size)
        return prepare(self, engine_id, meta, *args, **kwargs)

    monkeypatch.setattr(
        NixlBaseConnectorWorker, "_prepare_exchange_with", with_peer_placements
    )
