# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the experimental HiSparse SSD tier (vllm/v1/hisparse/ssd.py).

The read plan is plain torch, so it runs here on the CPU; its reads are served
by `execute_requests` from a real file, and the hot buffer is filled the way
`hisparse_gather_compact` fills it. The C++ engine test needs the library built
from csrc/hisparse_ssd_io.cu (VLLM_HISPARSE_SSD_TEST_LIB). It and the tier file
tests need a directory with O_DIRECT (VLLM_HISPARSE_SSD_TEST_DIR, default: the
temp directory).
"""

import mmap
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.config.kv_transfer import (
    KVTransferConfig,
    hisparse_host_pool_gib,
    hisparse_ssd_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorMetadata,
    HiSparseConnectorWorkerMetadata,
)
from vllm.v1.hisparse.ssd import (
    SSD_STAT_NAMES,
    HiSparseSSDConfig,
    HiSparseSSDPlacement,
    HiSparseSSDReadPlan,
    HiSparseSSDSpace,
    HiSparseSSDTier,
    SSDReadGeometry,
    create_hisparse_ssd_file,
    execute_requests,
    hisparse_ssd_file_name,
    remove_stale_hisparse_ssd_files,
)
from vllm.v1.hisparse.ssd_io import TRACE_COLUMNS
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES

ROW_BYTES = 1152  # GLM-5.x bf16 MLA row
BLOCK_SIZE = 64


def _config(**overrides):
    raw = {"path": "/tmp/ssd", "io_library": "/tmp/lib.so", **overrides}
    return HiSparseSSDConfig.from_dict(raw)


def test_config_defaults_and_validation():
    config = _config()
    assert config.read_alignment == 4096 and config.io_threads == 32
    assert config.io_mode == "threads" and config.trace_entries == 0
    assert config.max_file_gib == 64.0 and config.min_free_gib == 200.0
    assert config.verify is False and config.stats_interval_s == 2.0
    assert _config(verify=True).verify is True
    with pytest.raises(ValueError, match="verify"):
        _config(verify="yes")
    with pytest.raises(ValueError, match="stats_interval_s"):
        _config(stats_interval_s=0)
    assert _config(io_mode="aio").io_mode == "aio"
    assert _config(io_mode="aio_spin").io_mode == "aio_spin"
    with pytest.raises(ValueError, match="io_mode"):
        _config(io_mode="uring")
    with pytest.raises(ValueError, match="max_file_gib"):
        _config(max_file_gib=0)
    assert _config(read_alignment=512).read_alignment == 512
    with pytest.raises(ValueError, match="path"):
        HiSparseSSDConfig.from_dict({"io_library": "/x.so"})
    with pytest.raises(ValueError, match="io_library"):
        HiSparseSSDConfig.from_dict({"path": "/x"})
    with pytest.raises(ValueError, match="Unknown"):
        _config(frames=4)
    with pytest.raises(ValueError, match="power of two"):
        _config(read_alignment=1000)
    with pytest.raises(ValueError, match="staging_rows"):
        _config(staging_rows=0)
    with pytest.raises(ValueError, match="keep_recent_pages"):
        _config(keep_recent_pages=-1)


def test_ssd_option_lookup():
    ssd = {"path": "/data/x", "io_library": "/tmp/lib.so"}
    single = KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"host_pool_gib": 8, "ssd": ssd},
    )
    assert hisparse_ssd_config(single) == ssd
    assert hisparse_host_pool_gib(single) == 8.0
    multi = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": 4},
                },
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"ssd": ssd},
                },
            ]
        },
    )
    # Only the HiSparseConnector entry counts; without `ssd` the tier is off.
    assert hisparse_ssd_config(multi) is None
    assert hisparse_host_pool_gib(multi) == 4.0
    assert hisparse_ssd_config(None) is None


def test_metadata_defaults_leave_the_tier_off():
    metadata = HiSparseConnectorMetadata(None, (), (), {}, False, {})
    assert metadata.ssd_demotions == metadata.ssd_activations == ()
    assert metadata.ssd_drops == ()
    first = HiSparseConnectorWorkerMetadata({1: 1}, {}, ())
    second = HiSparseConnectorWorkerMetadata({1: 1}, {2: 1}, (), ((5, 0), (7, 1)))
    merged = first.aggregate(second)
    assert isinstance(merged, HiSparseConnectorWorkerMetadata)
    assert merged.enqueued_transfer_counts == {1: 2}
    # (block, extent) pairs from the host writer.
    assert sorted(merged.ssd_written_blocks) == [(5, 0), (7, 1)]


@pytest.mark.parametrize(
    "row_bytes,alignment,slot_rows,inverse",
    [(1152, 512, 4, 1), (1152, 4096, 32, 25), (656, 512, 32, 25), (576, 512, 8, 1)],
)
def test_geometry_slots(row_bytes, alignment, slot_rows, inverse):
    geometry = SSDReadGeometry(
        row_bytes=row_bytes, block_size=BLOCK_SIZE, num_layers=3, alignment=alignment
    )
    assert geometry.slot_rows == slot_rows
    assert geometry.slot_bytes % alignment == 0
    assert geometry.row_inverse == inverse
    # Every row's first byte lands on a whole staging row from an aligned read.
    for token in range(BLOCK_SIZE):
        delta = (token * row_bytes) % alignment
        lead = (delta // geometry.unit * geometry.row_inverse) % slot_rows
        start = lead * row_bytes - delta
        assert start >= 0 and start % alignment == 0
    assert geometry.file_offset(2, 1, 3) == (
        2 * 3 * BLOCK_SIZE * row_bytes + BLOCK_SIZE * row_bytes + 3 * row_bytes
    )


def test_geometry_rejects_unaligned_pages():
    with pytest.raises(ValueError, match="read_alignment"):
        SSDReadGeometry(row_bytes=656, block_size=64, num_layers=1, alignment=4096)


class _Pool:
    """A host pool, its SSD image in a file, and the hot buffer.

    Block b's page is in file extent `extents[b]`, a permutation, so a plan
    that used the block id as the extent would read the wrong page.
    """

    def __init__(self, tmp_path, *, num_layers, num_blocks, alignment, seed=0):
        self.geometry = SSDReadGeometry(
            row_bytes=ROW_BYTES,
            block_size=BLOCK_SIZE,
            num_layers=num_layers,
            alignment=alignment,
        )
        generator = np.random.default_rng(seed)
        self.host = generator.integers(
            0, 256, (num_layers, num_blocks * BLOCK_SIZE, ROW_BYTES), dtype=np.uint8
        )
        self.extents = generator.permutation(num_blocks).astype(np.int32)
        image = self.host.reshape(num_layers, num_blocks, BLOCK_SIZE * ROW_BYTES)
        by_extent = np.empty_like(image.transpose(1, 0, 2))
        by_extent[self.extents] = image.transpose(1, 0, 2)
        self.path = os.path.join(tmp_path, "ssd.bin")
        with open(self.path, "wb") as f:
            f.write(np.ascontiguousarray(by_extent).tobytes())
        self.num_blocks = num_blocks
        self.num_layers = num_layers

    def extent_of(self, resident):
        """The tier's extent table for the blocks marked in `resident`."""
        return torch.from_numpy(np.where(resident != 0, self.extents, -1))


def _swap_plan(generator, num_rows, top_k, num_host_rows, shared):
    """Random compacted swap lists; `shared` host rows repeat across rows."""
    host = np.full((num_rows, top_k), -1, dtype=np.int32)
    device = np.full((num_rows, top_k), -1, dtype=np.int32)
    counts = generator.integers(0, top_k + 1, num_rows).astype(np.int32)
    for r in range(num_rows):
        n = counts[r]
        picks = generator.choice(num_host_rows, n, replace=False)
        if n and shared is not None:
            m = min(n, len(shared))
            picks[:m] = shared[:m]
            picks = np.unique(picks)
            while len(picks) < n:
                extra = generator.choice(num_host_rows, n - len(picks), replace=False)
                picks = np.unique(np.concatenate([picks, extra]))
            picks = generator.permutation(picks[:n])
        host[r, :n] = picks
        device[r, :n] = r * top_k + np.arange(n)
    return host, device, counts


def _run_plan(pool, plan, host, device, counts, resident):
    host_t = torch.from_numpy(host.copy())
    device_t = torch.from_numpy(device.copy())
    counts_t = torch.from_numpy(counts.copy())
    plan.plan(host_t, device_t, counts_t, pool.extent_of(resident))
    num_rows, top_k = host.shape
    geometry = pool.geometry
    count = int(plan.io_count.item())
    staging_bytes = plan.staging_slots * geometry.slot_bytes
    fd = os.open(pool.path, os.O_RDONLY)
    staged = []
    hot = np.zeros((pool.num_layers, num_rows * top_k, ROW_BYTES), dtype=np.uint8)
    try:
        for layer in range(pool.num_layers):
            buffer = bytearray(staging_bytes)
            base = 1 << 40  # any fake address: requests are relative to it
            requests = plan.build_requests(layer, base).clone()
            _check_requests(requests[:count], geometry, base, staging_bytes, plan)
            execute_requests(requests, count, fd, memoryview(buffer), base)
            staging = np.frombuffer(buffer, dtype=np.uint8).reshape(-1, ROW_BYTES)
            staged.append(staging)
            # hisparse_gather_compact over the host list, then the SSD list.
            for r in range(num_rows):
                for i in range(int(counts_t[r])):
                    hot[layer, device_t[r, i]] = pool.host[layer, host_t[r, i]]
                ssd_rows = plan.ssd_rows(num_rows)
                ssd_device = plan.ssd_device_rows(num_rows)
                for i in range(int(plan.ssd_counts[r])):
                    hot[layer, ssd_device[r, i]] = staging[ssd_rows[r, i]]
            # Verify mode (hisparse_ssd_verify): each SSD row against its
            # host copy.
            checked, mismatched = _verify(pool, plan, hot, layer, num_rows)
            plan.stats[_STAT["verify_checked"]] += checked
            plan.stats[_STAT["verify_mismatch"]] += mismatched
    finally:
        os.close(fd)
    return hot, host_t, device_t, counts_t


_STAT = {name: i for i, name in enumerate(SSD_STAT_NAMES)}


def _verify(pool, plan, hot, layer, num_rows):
    host_rows = plan.ssd_host_rows(num_rows)
    device_rows = plan.ssd_device_rows(num_rows)
    checked = mismatched = 0
    for r in range(num_rows):
        for i in range(int(plan.ssd_counts[r])):
            checked += 1
            row = pool.host[layer, int(host_rows[r, i])]
            mismatched += int(not np.array_equal(hot[layer, device_rows[r, i]], row))
    return checked, mismatched


def _check_requests(requests, geometry, base, staging_bytes, plan):
    alignment = geometry.alignment
    spans = []
    for file_offset, address, word in requests.tolist():
        length = word & 0xFFFFFFFF
        assert file_offset % alignment == 0
        assert length % alignment == 0 and length > 0
        assert (address - base) % alignment == 0
        assert address - base >= 0 and address - base + length <= staging_bytes
        # A read stays inside one page of one layer, and one window of rows.
        page_start = file_offset - file_offset % geometry.page_bytes
        assert file_offset + length <= page_start + geometry.page_bytes
        # The first row starts at most alignment - unit past an aligned offset.
        window_bytes = alignment - geometry.unit + plan.read_window_rows * ROW_BYTES
        assert length <= -(-window_bytes // alignment) * alignment
        spans.append((address - base, address - base + length))
    spans.sort()
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert end <= start, "two reads overlap in staging"


def _expected_hot(pool, host, device, counts, num_rows, top_k):
    hot = np.zeros((pool.num_layers, num_rows * top_k, ROW_BYTES), dtype=np.uint8)
    for layer in range(pool.num_layers):
        for r in range(num_rows):
            for i in range(counts[r]):
                hot[layer, device[r, i]] = pool.host[layer, host[r, i]]
    return hot


@pytest.mark.parametrize("alignment", [512, 4096])
@pytest.mark.parametrize("window", [1, 4, 16])
@pytest.mark.parametrize("seed", [0, 1])
def test_plan_reads_match_host_rows(tmp_path, alignment, window, seed):
    generator = np.random.default_rng(seed)
    pool = _Pool(tmp_path, num_layers=3, num_blocks=24, alignment=alignment, seed=seed)
    num_rows, top_k = 6, 48
    num_host_rows = pool.num_blocks * BLOCK_SIZE
    # Rows two requests share (a shared prefix), and dense runs for packing.
    shared = np.concatenate([np.arange(130, 150), generator.choice(num_host_rows, 8)])
    host, device, counts = _swap_plan(
        generator, num_rows, top_k, num_host_rows, np.unique(shared)
    )
    resident = (generator.random(pool.num_blocks) < 0.6).astype(np.uint8)
    resident[0] = 0
    plan = HiSparseSSDReadPlan(
        pool.geometry,
        max_rows=8,
        top_k=top_k,
        staging_slots=4096,
        read_window_rows=window,
        device="cpu",
    )
    hot, host_t, _, counts_t = _run_plan(pool, plan, host, device, counts, resident)
    np.testing.assert_array_equal(
        hot, _expected_hot(pool, host, device, counts, num_rows, top_k)
    )
    stats = dict(zip(SSD_STAT_NAMES, plan.stats.tolist()))
    on_ssd = sum(
        resident[host[r, i] // BLOCK_SIZE] != 0
        for r in range(num_rows)
        for i in range(counts[r])
    )
    assert stats["ssd_entries"] == on_ssd == stats["ssd_served_entries"] > 0
    assert stats["ssd_overflow_entries"] == 0
    assert stats["ssd_reads"] == int(plan.io_count.item()) <= stats["ssd_unique_rows"]
    assert stats["swap_entries"] == int(counts.sum())
    assert stats["verify_checked"] == on_ssd * pool.num_layers
    assert stats["verify_mismatch"] == 0
    # The entry hash does not depend on the order of a row's entries.
    shuffled = HiSparseSSDReadPlan(
        pool.geometry,
        max_rows=8,
        top_k=top_k,
        staging_slots=4096,
        read_window_rows=window,
        device="cpu",
    )
    order = np.stack([generator.permutation(top_k) for _ in range(num_rows)])
    for r in range(num_rows):
        n = counts[r]
        keep = order[r][order[r] < n]
        host[r, :n], device[r, :n] = host[r, keep], device[r, keep]
    shuffled.plan(
        torch.from_numpy(host),
        torch.from_numpy(device),
        torch.from_numpy(counts.copy()),
        pool.extent_of(resident),
    )
    hash_index = SSD_STAT_NAMES.index("swap_entry_hash")
    assert int(shuffled.stats[hash_index]) == stats["swap_entry_hash"] != 0
    # The host list keeps only rows of pages that are not on SSD.
    for r in range(num_rows):
        for i in range(int(counts_t[r])):
            assert resident[int(host_t[r, i]) // BLOCK_SIZE] == 0
        assert int(counts_t[r]) + int(plan.ssd_counts[r]) == counts[r]


def test_verify_counts_rows_that_differ_from_the_host_copy(tmp_path):
    """Negative control: a corrupted SSD row shows up as a verify mismatch."""
    pool = _Pool(tmp_path, num_layers=2, num_blocks=4, alignment=512, seed=4)
    top_k = 8
    rows = [64 + 1, 64 + 2, 64 + 40, 128 + 7]  # blocks 1 and 2
    host = np.full((1, top_k), -1, dtype=np.int32)
    host[0, : len(rows)] = rows
    device = np.arange(top_k, dtype=np.int32)[None, :]
    counts = np.array([len(rows)], dtype=np.int32)
    resident = np.array([0, 1, 1, 0], dtype=np.uint8)
    # Flip one byte of row 64 + 40 (block 1) of layer 1 in the file.
    geometry = pool.geometry
    offset = geometry.file_offset(int(pool.extents[1]), 1, 40) + 17
    with open(pool.path, "r+b") as f:
        f.seek(offset)
        byte = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([byte ^ 0xFF]))
    plan = HiSparseSSDReadPlan(
        geometry,
        max_rows=1,
        top_k=top_k,
        staging_slots=64,
        read_window_rows=16,
        device="cpu",
    )
    _run_plan(pool, plan, host, device, counts, resident)
    stats = dict(zip(SSD_STAT_NAMES, plan.stats.tolist()))
    assert stats["verify_checked"] == len(rows) * pool.num_layers
    assert stats["verify_mismatch"] == 1


def test_plan_packs_neighbours_into_one_read(tmp_path):
    pool = _Pool(tmp_path, num_layers=1, num_blocks=4, alignment=512)
    top_k = 16
    host = np.full((1, top_k), -1, dtype=np.int32)
    rows = [64 + 3, 64 + 4, 64 + 5, 64 + 9, 64 + 17]  # block 1
    host[0, : len(rows)] = rows
    device = np.arange(top_k, dtype=np.int32)[None, :]
    counts = np.array([len(rows)], dtype=np.int32)
    resident = np.array([0, 1, 0, 0], dtype=np.uint8)
    plan = HiSparseSSDReadPlan(
        pool.geometry,
        max_rows=1,
        top_k=top_k,
        staging_slots=64,
        read_window_rows=16,
        device="cpu",
    )
    hot, *_ = _run_plan(pool, plan, host, device, counts, resident)
    np.testing.assert_array_equal(
        hot, _expected_hot(pool, host, device, counts, 1, top_k)
    )
    # Rows 3-9 share window 0 and row 17 is in window 1: two reads.
    assert int(plan.io_count.item()) == 2
    assert dict(zip(SSD_STAT_NAMES, plan.stats.tolist()))["ssd_unique_rows"] == 5


def test_plan_without_resident_pages_changes_nothing(tmp_path):
    generator = np.random.default_rng(3)
    pool = _Pool(tmp_path, num_layers=1, num_blocks=8, alignment=4096)
    host, device, counts = _swap_plan(generator, 4, 32, 8 * BLOCK_SIZE, None)
    plan = HiSparseSSDReadPlan(
        pool.geometry,
        max_rows=4,
        top_k=32,
        staging_slots=128,
        read_window_rows=16,
        device="cpu",
    )
    resident = np.zeros(8, dtype=np.uint8)
    _, host_t, device_t, counts_t = _run_plan(
        pool, plan, host, device, counts, resident
    )
    np.testing.assert_array_equal(counts_t.numpy(), counts)
    for r in range(4):
        n = counts[r]
        np.testing.assert_array_equal(host_t[r, :n].numpy(), host[r, :n])
        np.testing.assert_array_equal(device_t[r, :n].numpy(), device[r, :n])
    assert int(plan.io_count.item()) == 0
    assert plan.ssd_counts.sum().item() == 0


def test_plan_overflow_keeps_the_host_copy(tmp_path):
    generator = np.random.default_rng(5)
    pool = _Pool(tmp_path, num_layers=2, num_blocks=16, alignment=4096)
    num_rows, top_k = 4, 64
    host, device, counts = _swap_plan(generator, num_rows, top_k, 16 * BLOCK_SIZE, None)
    counts[:] = top_k
    for r in range(num_rows):
        host[r] = generator.choice(16 * BLOCK_SIZE, top_k, replace=False)
        device[r] = r * top_k + np.arange(top_k)
    resident = np.ones(16, dtype=np.uint8)
    plan = HiSparseSSDReadPlan(
        pool.geometry,
        max_rows=num_rows,
        top_k=top_k,
        staging_slots=6,  # far fewer than the reads
        read_window_rows=4,
        device="cpu",
    )
    hot, _, _, counts_t = _run_plan(pool, plan, host, device, counts, resident)
    np.testing.assert_array_equal(
        hot, _expected_hot(pool, host, device, counts, num_rows, top_k)
    )
    stats = dict(zip(SSD_STAT_NAMES, plan.stats.tolist()))
    assert stats["ssd_overflow_entries"] > 0
    assert stats["ssd_served_entries"] + stats["ssd_overflow_entries"] == (
        num_rows * top_k
    )
    assert int(counts_t.sum()) == stats["ssd_overflow_entries"]


def test_plan_hashes_tell_slot_plans_and_topk_order_apart():
    # TP ranks can swap the same host rows into other hot slots, and get the
    # same top-k in another order: the decode top-k writes in atomic order.
    geometry = SSDReadGeometry(
        row_bytes=ROW_BYTES, block_size=BLOCK_SIZE, num_layers=1, alignment=4096
    )

    def hashes(device, topk):
        plan = HiSparseSSDReadPlan(
            geometry,
            max_rows=3,
            top_k=4,
            staging_slots=16,
            read_window_rows=16,
            device="cpu",
        )
        plan.plan(
            torch.tensor([[5, 9, 0, 0], [7, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32),
            torch.tensor(device, dtype=torch.int32),
            torch.tensor([2, 1, 0], dtype=torch.int32),
            torch.full((8,), -1, dtype=torch.int32),
            torch.tensor(topk, dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
        )
        stats = dict(zip(SSD_STAT_NAMES, plan.stats.tolist()))
        return [stats[name] for name in names]

    names = ("swap_entry_hash", "swap_slot_hash", "topk_set_hash", "topk_order_hash")

    device = [[100, 101, 0, 0], [102, 0, 0, 0], [0, 0, 0, 0]]
    topk = [[10, 20, 30, -1], [11, 21, -1, -1], [1, 2, 3, 4]]
    base = hashes(device, topk)
    assert all(base)
    # Row 2 is padding (num_valid_rows=2): its top-k does not count.
    assert hashes(device, topk[:2] + [[5, 6, 7, 8]]) == base
    # The same swaps into exchanged hot slots.
    swapped = hashes([[101, 100, 0, 0]] + device[1:], topk)
    assert swapped[0] == base[0] and swapped[1] != base[1]
    # The same top-k in another order, then another top-k.
    reordered = hashes(device, [[30, 10, 20, -1]] + topk[1:])
    assert reordered[:3] == base[:3] and reordered[3] != base[3]
    assert hashes(device, [[10, 20, 31, -1]] + topk[1:])[2] != base[2]


def _coordinator(pages, synced):
    blocks = {
        request_id: [SimpleNamespace(block_id=b) for b in ids]
        for request_id, ids in pages.items()
    }
    return SimpleNamespace(
        host_manager=SimpleNamespace(req_to_blocks=blocks),
        request_states={
            request_id: SimpleNamespace(num_host_synced_prefix_pages=n)
            for request_id, n in synced.items()
        },
    )


def test_placement_demotes_sealed_synced_pages():
    config = _config(keep_first_pages=1, keep_recent_pages=2, max_demotions_per_step=5)
    placement = HiSparseSSDPlacement(config)
    num_pages = 12
    coordinator = _coordinator(
        {"a": list(range(100, 100 + num_pages))}, {"a": num_pages}
    )
    end = num_pages - ACTIVE_TAIL_PAGES - 2
    assert placement.take_step(coordinator, ["a"], []) == (
        tuple(range(101, 106)),
        (),
        (),
    )
    assert placement.take_step(coordinator, ["a"], []) == (
        tuple(range(106, 100 + end)),
        (),
        (),
    )
    # Written pages become readable in the next step, with the extent the
    # writer gave them; reallocated ones never.
    placement.on_written([(101, 7), (102, 0), (103, 2)])
    assert placement.take_step(coordinator, ["a"], [102, 500]) == (
        (),
        ((101, 7), (103, 2)),
        (102,),
    )
    assert placement.resident == {101: 7, 103: 2}
    # Allocating a resident block again drops its SSD copy.
    assert placement.take_step(coordinator, ["a"], [101]) == ((), (), (101,))
    assert placement.resident == {103: 2}
    # A write report for a reallocated block is ignored.
    placement.on_written([(102, 0)])
    assert placement.take_step(coordinator, ["a"], []) == ((), (), ())
    # A pending write of a reallocated block is dropped too.
    assert placement.take_step(coordinator, ["a"], [104]) == ((), (), (104,))
    placement.on_written([(104, 1)])
    assert placement.take_step(coordinator, ["a"], [])[1] == ()


def test_placement_waits_for_the_host_synced_prefix():
    placement = HiSparseSSDPlacement(_config(keep_first_pages=0, keep_recent_pages=0))
    coordinator = _coordinator({"a": list(range(1, 21))}, {"a": 5})
    demoted, _, _ = placement.take_step(coordinator, ["a", "missing"], [])
    assert demoted == (1, 2, 3, 4, 5)
    coordinator.request_states["a"].num_host_synced_prefix_pages = 20
    demoted, _, _ = placement.take_step(coordinator, ["a"], [])
    assert demoted == tuple(range(6, 21 - ACTIVE_TAIL_PAGES))
    # A preempted request comes back with fewer blocks: start over.
    coordinator.host_manager.req_to_blocks["a"] = [
        SimpleNamespace(block_id=b) for b in range(50, 54)
    ]
    coordinator.request_states["a"].num_host_synced_prefix_pages = 4
    demoted, _, _ = placement.take_step(coordinator, ["a"], [])
    assert demoted == (50, 51)
    placement.forget_request("a")
    assert "a" not in placement._cursors


def test_placement_demotes_one_page_in_k():
    placement = HiSparseSSDPlacement(
        _config(keep_first_pages=0, keep_recent_pages=0, demote_every_pages=3)
    )
    coordinator = _coordinator({"a": list(range(1, 15))}, {"a": 14})
    demoted, _, _ = placement.take_step(coordinator, ["a"], [])
    # Pages 0..11 qualify (14 - ACTIVE_TAIL_PAGES); every third goes.
    assert demoted == (1, 4, 7, 10)
    assert placement.take_step(coordinator, ["a"], [])[0] == ()
    with pytest.raises(ValueError, match="demote_every_pages"):
        _config(demote_every_pages=0)


def test_placement_skips_pages_already_on_ssd():
    """A request that hits a host prefix on SSD reuses those pages."""
    placement = HiSparseSSDPlacement(_config(keep_first_pages=0, keep_recent_pages=0))
    coordinator = _coordinator({"a": [1, 2, 3, 4, 5, 6]}, {"a": 6})
    demoted, _, _ = placement.take_step(coordinator, ["a"], [])
    assert demoted == (1, 2, 3, 4)
    placement.on_written([(block, i) for i, block in enumerate(demoted)])
    placement.take_step(coordinator, ["a"], [])
    placement.forget_request("a")
    coordinator = _coordinator({"b": [1, 2, 3, 4, 7, 8, 9, 10]}, {"b": 8})
    demoted, activated, drops = placement.take_step(coordinator, ["b"], [7, 8, 9, 10])
    assert demoted == (7, 8) and activated == () and drops == ()
    assert placement.resident == {1: 0, 2: 1, 3: 2, 4: 3}


def _test_dir():
    return os.environ.get("VLLM_HISPARSE_SSD_TEST_DIR") or tempfile.gettempdir()


def _statvfs(free_bytes):
    return lambda path: SimpleNamespace(f_bavail=free_bytes // 4096, f_frsize=4096)


class _Event:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done


def test_space_caps_pages_on_ssd_and_reuses_extents():
    extent = 5 * 2**20
    with pytest.raises(ValueError, match="min_free_gib"):
        HiSparseSSDSpace(
            "/x",
            extent_bytes=extent,
            max_bytes=10 * extent,
            min_free_bytes=95 * extent,
            statvfs=_statvfs(100 * extent),
        )
    free = [100 * extent]
    space = HiSparseSSDSpace(
        "/x",
        extent_bytes=extent,
        max_bytes=3 * extent,
        min_free_bytes=50 * extent,
        statvfs=lambda path: SimpleNamespace(f_bavail=free[0] // 4096, f_frsize=4096),
    )
    assert [space.allocate(b) for b in (10, 11, 12)] == [0, 1, 2]
    assert space.allocate(13) is None  # 3 pages on SSD: the cap
    assert space.allocate(11) == 1  # a block keeps its extent
    assert space.used_bytes == space.file_bytes == 3 * extent
    assert space.refused == 1
    # Block 11 is given out again: its extent is free once the steps that may
    # still read the old page are done.
    event = _Event()
    space.release([11], after=event)
    assert space.used_bytes == 2 * extent
    assert space.allocate(13) is None
    event.done = True
    assert space.allocate(13) == 1 and space.reused == 1
    # A write that lost its block (dropped while written) gives it back now.
    space.release([13])
    assert space.allocate(14) == 1 and space.reused == 2
    # 100 more blocks over time, never more than 3 extents of disk space.
    owned = [10, 12, 14]
    for block in range(100, 200):
        space.release([owned.pop(0)])
        assert space.allocate(block) is not None
        owned.append(block)
    assert space.file_bytes == space.used_bytes == 3 * extent
    assert space.reused == 102
    # Releasing an unknown block is a no-op.
    space.release([999], after=_Event())


def test_space_takes_new_extents_only_with_free_disk_space():
    extent = 5 * 2**20
    free = [100 * extent]
    space = HiSparseSSDSpace(
        "/x",
        extent_bytes=extent,
        max_bytes=10 * extent,
        min_free_bytes=50 * extent,
        statvfs=lambda path: SimpleNamespace(f_bavail=free[0] // 4096, f_frsize=4096),
    )
    assert space.allocate(1) == 0 and space.allocate(2) == 1
    free[0] = 50 * extent  # another writer filled the disk
    assert space.allocate(3) is None and space.refused == 1
    # An extent written before takes no new space.
    space.release([2])
    assert space.allocate(3) == 1


def test_startup_scan_removes_only_files_without_a_live_writer():
    with tempfile.TemporaryDirectory(dir=_test_dir()) as directory:
        live, dead = (
            os.path.join(directory, hisparse_ssd_file_name(name, 0, 0, 0, 0))
            for name in ("live", "dead")
        )
        old = os.path.join(directory, "hisparse-ssd-old-dp0-tp0.bin")
        other = os.path.join(directory, "other.bin")
        live_fd = create_hisparse_ssd_file(live, 2**30)
        # A writer that died: its lock went with its descriptors.
        os.close(create_hisparse_ssd_file(dead, 2**30))
        # A file of a version without the lock, and a file that is not the tier's.
        for path in (old, other):
            with open(path, "wb") as f:
                f.write(b"x" * 4096)
        remove_stale_hisparse_ssd_files(directory)
        exists = [os.path.exists(p) for p in (live, dead, old, other)]
        assert exists == [True, False, False, True]
        os.close(live_fd)
        remove_stale_hisparse_ssd_files(directory)
        assert os.listdir(directory) == ["other.bin"]


def test_writers_of_other_pp_or_pcp_ranks_get_their_own_file():
    # With TP=1 every PP and PCP rank of a DP rank is a writer.
    names = [
        hisparse_ssd_file_name("id", 0, pp, pcp, 0)
        for pp, pcp in ((0, 0), (1, 0), (0, 1))
    ]
    assert len(set(names)) == 3
    with tempfile.TemporaryDirectory(dir=_test_dir()) as directory:
        paths = [os.path.join(directory, name) for name in names]
        fds = [create_hisparse_ssd_file(path, 2**30) for path in paths]
        # A second live writer with the same name fails; it never shares a file.
        with pytest.raises(FileExistsError, match=names[0]):
            create_hisparse_ssd_file(paths[0], 2**30)
        for fd in fds:
            os.close(fd)


def _capture_config(mode, enforce_eager=False):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
    )


def test_capture_check_fails_without_ssd_reads_in_full_decode_graphs():
    tier = SimpleNamespace(captured_plans=0)
    for mode in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY):
        with pytest.raises(RuntimeError, match="without SSD reads"):
            HiSparseSSDTier.check_capture(tier, _capture_config(mode))
    # No full decode graphs: decode runs eagerly and reads SSD.
    HiSparseSSDTier.check_capture(tier, _capture_config(CUDAGraphMode.PIECEWISE))
    HiSparseSSDTier.check_capture(tier, _capture_config(CUDAGraphMode.NONE))
    HiSparseSSDTier.check_capture(
        tier, _capture_config(CUDAGraphMode.FULL_AND_PIECEWISE, enforce_eager=True)
    )
    tier.captured_plans = 22
    HiSparseSSDTier.check_capture(
        tier, _capture_config(CUDAGraphMode.FULL_AND_PIECEWISE)
    )


@pytest.mark.skipif(
    not os.environ.get("VLLM_HISPARSE_SSD_TEST_LIB"),
    reason="needs VLLM_HISPARSE_SSD_TEST_LIB (built csrc/hisparse_ssd_io.cu)",
)
@pytest.mark.parametrize("io_mode", ["threads", "aio", "aio_spin"])
@pytest.mark.parametrize("alignment", [512, 4096])
def test_engine_serves_planned_reads(alignment, io_mode):
    from vllm.v1.hisparse.ssd_io import SSDIOEngine

    library = os.environ["VLLM_HISPARSE_SSD_TEST_LIB"]
    with tempfile.TemporaryDirectory(dir=_test_dir()) as tmp_path:
        pool = _Pool(tmp_path, num_layers=2, num_blocks=16, alignment=alignment)
        generator = np.random.default_rng(7)
        num_rows, top_k = 4, 64
        host, device, counts = _swap_plan(
            generator, num_rows, top_k, 16 * BLOCK_SIZE, np.arange(70, 90)
        )
        resident = (generator.random(16) < 0.7).astype(np.uint8)
        plan = HiSparseSSDReadPlan(
            pool.geometry,
            max_rows=num_rows,
            top_k=top_k,
            staging_slots=1024,
            read_window_rows=16,
            device="cpu",
        )
        host_t = torch.from_numpy(host.copy())
        device_t = torch.from_numpy(device.copy())
        counts_t = torch.from_numpy(counts.copy())
        plan.plan(host_t, device_t, counts_t, pool.extent_of(resident))
        count = int(plan.io_count.item())
        assert count > 0
        staging_bytes = plan.staging_slots * pool.geometry.slot_bytes
        memory = mmap.mmap(-1, staging_bytes * pool.num_layers)
        staging = torch.frombuffer(memory, dtype=torch.uint8)
        engine = SSDIOEngine(
            library,
            [pool.path],
            num_threads=8,
            cuda_mapped=False,
            io_mode=io_mode,
            trace_entries=4096,
        )
        # The tier removes the file's name once every rank has it open.
        os.unlink(pool.path)
        try:
            engine.add_region(staging)
            for layer in range(pool.num_layers):
                base = staging.data_ptr() + layer * staging_bytes
                requests = plan.build_requests(layer, base)[:count].numpy()
                assert engine.submit_host(requests, slot=layer) == 0
            for layer in range(pool.num_layers):
                assert engine.wait_host(layer) == 0
                assert engine.done(layer) == count
            assert engine.error() == 0
            # Every request is traced in order, with host times in order.
            trace = engine.trace(4096)
            assert trace.shape == (pool.num_layers * count, len(TRACE_COLUMNS))
            column = {name: i for i, name in enumerate(TRACE_COLUMNS)}
            assert (np.diff(trace[:, column["pos"]]) == 1).all()
            assert (trace[:, column["result"]] == 0).all()
            stamp, take = trace[:, column["stamp"]], trace[:, column["take"]]
            start, end = trace[:, column["start"]], trace[:, column["end"]]
            assert (stamp <= take).all() and (take <= start).all()
            assert (start <= end).all()
            view = staging.numpy().reshape(pool.num_layers, -1, ROW_BYTES)
            ssd_rows = plan.ssd_rows(num_rows)
            ssd_device = plan.ssd_device_rows(num_rows)
            ssd_host = plan.ssd_host_rows(num_rows)
            served = 0
            for layer in range(pool.num_layers):
                for r in range(num_rows):
                    for i in range(int(plan.ssd_counts[r])):
                        # _swap_plan puts entry j of row r at hot row r * top_k + j.
                        row = host[r, int(ssd_device[r, i]) - r * top_k]
                        assert int(ssd_host[r, i]) == row
                        np.testing.assert_array_equal(
                            view[layer, ssd_rows[r, i]], pool.host[layer, row]
                        )
                        served += 1
            assert served > 0
            # A request outside the registered staging is refused (sticky).
            bad = np.array([[0, 4096, alignment]], dtype=np.int64)
            assert engine.submit_host(bad, slot=9) == 0
            engine.wait_host(9)
            assert engine.error() == 2
        finally:
            engine.close()
