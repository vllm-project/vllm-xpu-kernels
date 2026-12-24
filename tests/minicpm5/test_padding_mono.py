# SPDX-License-Identifier: Apache-2.0
"""Padded decode rows cannot influence live outputs or cache updates."""

import os
from functools import partial
from multiprocessing.reduction import recv_handle, send_handle

import test_mono as fixtures
import torch
import torch.multiprocessing as mp

from vllm_xpu_kernels.minicpm5_mono import library_info, load, workspace

pytestmark = fixtures.requires_extension


def _padding_worker(rank, connections, parent_pid, expected_library):
    torch.xpu.set_device(rank)
    device = f"xpu:{rank}"
    connection = connections[rank]
    connections[1 - rank].close()
    ops = load()
    assert library_info() == expected_library

    torch.manual_seed(42)
    weights = fixtures.shard_weights(
        fixtures.make_weights(False, "cpu"), rank, False, device
    )
    owner = torch.classes.minicpm5_mono.Region(ops.mailbox_bytes())
    info = owner.export_info()
    connection.send(info)
    send_handle(connection, int(info[2]), parent_pid)
    owner.open(connection.recv(), recv_handle(connection))
    scratch = workspace(2, device, torch.bfloat16)
    control = torch.zeros(ops.control_words(), dtype=torch.int32, device=device)

    for rows, active in (
        (4, ()),
        (4, (0, 2, 3)),
        (8, (0, 1, 7)),
        (8, (1, 3, 4, 5, 7)),
    ):
        hidden, cache, blocks, slots, positions, lengths = fixtures.inputs(
            rows, 129, "cpu"
        )
        live = torch.tensor(
            [row in active for row in range(rows)], device=device
        )
        x, blocks, slots, positions, lengths = [
            tensor.to(device)
            for tensor in (hidden, blocks, slots, positions, lengths)
        ]
        cache = cache[:, rank : rank + 1].contiguous().to(device)
        residual = torch.full_like(x, 0.125)
        out, res = torch.empty_like(x), torch.empty_like(x)
        slots[~live] = -1
        launch = partial(
            ops.decode,
            x,
            residual,
            positions,
            blocks,
            lengths,
            slots,
            out,
            res,
            scratch,
            control,
            weights,
            cache,
            owner,
            0,
            2,
            False,
            True,
        )
        connection.send("ready")
        assert connection.recv() == "go"
        launch()
        torch.xpu.synchronize()
        baseline = out[live].clone(), res[live].clone(), cache.clone()
        epoch = int(control[ops.health_offset() - 1])

        # Both host graph capture and replay see the same addresses. Poison
        # ignored metadata and activations without changing the padding slots.
        x[~live] = float("nan")
        residual[~live] = float("nan")
        positions[~live] = torch.iinfo(torch.int64).max
        lengths[~live] = torch.iinfo(torch.int32).max
        blocks[~live] = -1
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph, stream=torch.xpu.current_stream()):
            launch()
        graph.replay()
        torch.xpu.synchronize()
        assert int(control[ops.health_offset() - 1]) == epoch + 1
        assert int(control[ops.health_offset()]) == 0
        assert int(owner.health()[0]) == 0
        for actual, expected in zip(
            (out[live], res[live], cache), baseline, strict=True
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    connection.send("done")
    connection.close()


def test_tp2_padding_does_not_read_poisoned_rows():
    fixtures.require_supported_devices(2)
    parents, children = zip(*(mp.Pipe() for _ in range(2)))
    workers = mp.spawn(
        _padding_worker,
        args=(children, os.getpid(), library_info()),
        nprocs=2,
        join=False,
    )
    handles = []
    try:
        for child in children:
            child.close()
        infos = [parent.recv() for parent in parents]
        handles = [recv_handle(parent) for parent in parents]
        for rank, parent in enumerate(parents):
            parent.send(infos[1 - rank])
            send_handle(parent, handles[1 - rank], workers.processes[rank].pid)
        for _ in range(4):
            assert all(parent.recv() == "ready" for parent in parents)
            for parent in parents:
                parent.send("go")
        assert all(parent.recv() == "done" for parent in parents)
        while not workers.join():
            pass
    except EOFError:
        workers.join(timeout=10)
        raise
    finally:
        for parent in parents:
            parent.close()
        for handle in handles:
            os.close(handle)
        for process in workers.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
