# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import builtins
import faulthandler
import types
from typing import Any, Iterator, List, Tuple

import asc
from asc.experimental import asctile
from asc.experimental.asctile.interpreter import interpreter_enabled
from asc.experimental.asctile.interpreter import function as interpreter_function
from asc.experimental.asctile.interpreter import patch as interpreter_patch
from asc.experimental.asctile.interpreter.patch import make_asc_module
import numpy as np
import pytest
import torch

REAL_ASC = asc
REAL_ASCTILE = asctile

pytestmark = pytest.mark.skipif(not interpreter_enabled(), reason="interpreter is not enabled")

events: List[Tuple[str, int]] = []


@pytest.fixture(autouse=True)
def clear_events() -> None:
    events.clear()


@pytest.fixture
def watchdog() -> Iterator[None]:
    faulthandler.dump_traceback_later(5, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture
def greenlet() -> types.ModuleType:
    return pytest.importorskip("greenlet")


def record_event(phase: str, unit: int) -> None:
    if isinstance(unit, int):
        events.append((phase, unit))


def assert_names_restored() -> None:
    assert globals()["asc"] is REAL_ASC
    assert globals()["asctile"] is REAL_ASCTILE
    assert "range" not in globals()


@asctile.jit(always_compile=True)
def order_kernel(out_ptr: asctile.GlobalAddress, BLOCKS: asctile.ConstExpr[int]) -> None:
    out_gm = asctile.global_tensor(out_ptr, [BLOCKS])
    block = asctile.block_idx()
    record_event("run", block)
    asctile.copy_out(block, out_gm, [block])


def exchange_body(src_ptr: asctile.GlobalAddress, partial_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                  UNITS: asctile.ConstExpr[int], TILE: asctile.ConstExpr[int]) -> None:
    src_gm = asctile.global_tensor(src_ptr, [UNITS * TILE])
    partial_gm = asctile.global_tensor(partial_ptr, [UNITS, TILE])
    out_gm = asctile.global_tensor(out_ptr, [UNITS, UNITS * TILE])
    unit = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    own = asctile.copy_in(src_gm, [unit * TILE], [TILE])
    asctile.copy_out(own, partial_gm, [unit, 0])
    record_event("before", unit)
    asc.sync_all()
    record_event("after", unit)
    parts = asctile.copy_in(partial_gm, [0, 0], [UNITS, TILE])
    asctile.copy_out(parts.ravel(), out_gm, [unit, 0])


exchange_kernel = asctile.jit(always_compile=True)(exchange_body)
exchange_cv_kernel = asctile.jit(always_compile=True, cv_ratio=2)(exchange_body)


@asctile.jit(always_compile=True)
def generations_kernel(src_ptr: asctile.GlobalAddress, partial_ptr: asctile.GlobalAddress,
                       out_ptr: asctile.GlobalAddress, UNITS: asctile.ConstExpr[int], TILE: asctile.ConstExpr[int],
                       ROUNDS: asctile.ConstExpr[int]) -> None:
    src_gm = asctile.global_tensor(src_ptr, [UNITS * TILE])
    partial_gm = asctile.global_tensor(partial_ptr, [UNITS, TILE])
    out_gm = asctile.global_tensor(out_ptr, [UNITS * ROUNDS, UNITS * TILE])
    unit = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    own = asctile.copy_in(src_gm, [unit * TILE], [TILE])
    for round_idx in asctile.range(ROUNDS):
        asctile.copy_out(own + round_idx * 100, partial_gm, [unit, 0])
        asc.sync_all()
        parts = asctile.copy_in(partial_gm, [0, 0], [UNITS, TILE])
        asctile.copy_out(parts.ravel(), out_gm, [unit * ROUNDS + round_idx, 0])
        asc.sync_all()


@asctile.jit(always_compile=True, cv_ratio=2)
def masked_kernel(src_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress, BLOCKS: asctile.ConstExpr[int],
                  LENGTH: asctile.ConstExpr[int]) -> None:
    src_gm = asctile.global_tensor(src_ptr, [BLOCKS, LENGTH])
    out_gm = asctile.global_tensor(out_ptr, [BLOCKS * 2, LENGTH])
    block = asctile.block_idx()
    sub_block = asctile.sub_block_idx()
    unit = block * 2 + sub_block
    tile = asctile.copy_in(src_gm, [block, 0], [1, LENGTH])
    with asctile.mask(count=unit + 1, other=-100 * (unit + 1)):
        asc.sync_all()
        block_after = asctile.block_idx()
        sub_block_after = asctile.sub_block_idx()
        asctile.copy_out(tile + 1, out_gm, [block_after * 2 + sub_block_after, 0])


@asctile.jit(always_compile=True)
def divergent_kernel(out_ptr: asctile.GlobalAddress, BLOCKS: asctile.ConstExpr[int]) -> None:
    out_gm = asctile.global_tensor(out_ptr, [BLOCKS])
    block = asctile.block_idx()
    if block == 0:
        asc.sync_all()
    asctile.copy_out(block, out_gm, [block])


@asctile.jit(always_compile=True)
def nested_sync_helper() -> None:
    asc.sync_all()


@asctile.jit(always_compile=True)
def nested_helper_kernel(out_ptr: asctile.GlobalAddress) -> None:
    out_gm = asctile.global_tensor(out_ptr, [1])
    nested_sync_helper()
    asctile.copy_out(1.0, out_gm, [0])


@asctile.jit(always_compile=True)
def inner_kernel(out_ptr: asctile.GlobalAddress) -> None:
    out_gm = asctile.global_tensor(out_ptr, [1])
    asctile.copy_out(1.0, out_gm, [0])


def test_sync_all_accepts_only_supported_hard_forms():
    calls = []

    with interpreter_patch.barrier_scope(lambda: calls.append(None)):
        module = make_asc_module()
        module.sync_all()
        module.sync_all(True)
        module.sync_all(is_aiv_only=True)

    assert len(calls) == 3


def test_sync_all_rejects_every_other_call_shape_without_calling_barrier():
    calls = []
    rejected = (
        ((False, ), {}),
        ((np.bool_(True), ), {}),
        ((1, ), {}),
        ((object(), object()), {}),
        ((), {"used_cores": 1}),
        ((), {"is_aiv_only": False}),
        ((), {"is_aiv_only": np.bool_(True)}),
        ((), {"unknown": True}),
        ((True, ), {"is_aiv_only": True}),
    )

    with interpreter_patch.barrier_scope(lambda: calls.append(None)):
        module = make_asc_module()
        for args, kwargs in rejected:
            with pytest.raises(NotImplementedError):
                module.sync_all(*args, **kwargs)

    assert calls == []


def test_sync_all_outside_launch_raises():
    with pytest.raises(RuntimeError, match="active interpreted kernel launch"):
        make_asc_module().sync_all()


@pytest.mark.usefixtures("greenlet")
def test_no_sync_launch_preserves_block_major_order():
    out = torch.zeros(4, dtype=torch.float32)

    order_kernel[4](out, 4)

    assert events == [("run", 0), ("run", 1), ("run", 2), ("run", 3)]
    torch.testing.assert_close(out, torch.arange(4, dtype=torch.float32))
    assert_names_restored()


@pytest.mark.parametrize("kernel, blocks", ((exchange_kernel, 4), (exchange_cv_kernel, 2)))
@pytest.mark.usefixtures("greenlet")
def test_barrier_exchange_waits_for_all_units(kernel, blocks):
    units, tile = 4, 8
    src = torch.arange(units * tile, dtype=torch.float32)
    partial = torch.zeros(units, tile, dtype=torch.float32)
    out = torch.zeros(units, units * tile, dtype=torch.float32)

    kernel[blocks](src, partial, out, units, tile)

    expected = src.reshape(units, tile)
    torch.testing.assert_close(partial, expected)
    torch.testing.assert_close(out, expected.reshape(1, units * tile).expand(units, units * tile))
    assert events[:units] == [("before", unit) for unit in range(units)]
    assert events[units:] == [("after", unit) for unit in range(units)]


@pytest.mark.usefixtures("greenlet")
def test_repeated_barriers_do_not_mix_rounds():
    units, tile, rounds = 4, 8, 2
    src = torch.arange(units * tile, dtype=torch.float32)
    partial = torch.zeros(units, tile, dtype=torch.float32)
    out = torch.zeros(units * rounds, units * tile, dtype=torch.float32)

    generations_kernel[4](src, partial, out, units, tile, rounds)

    expected = torch.stack([src.reshape(units, tile) + round_idx * 100 for round_idx in range(rounds)])
    expected = expected.unsqueeze(0).expand(units, rounds, units, tile).reshape(units * rounds, units * tile)
    torch.testing.assert_close(out, expected)


@pytest.mark.usefixtures("greenlet")
def test_barrier_preserves_block_and_mask_state():
    blocks, length = 2, 64
    src = torch.arange(blocks * length, dtype=torch.float32).reshape(blocks, length)
    out = torch.zeros(blocks * 2, length, dtype=torch.float32)

    masked_kernel[blocks](src, out, blocks, length)

    expected = torch.zeros_like(out)
    for block in range(blocks):
        for sub_block in range(2):
            unit = block * 2 + sub_block
            count = unit + 1
            expected[unit, :count] = src[block, :count] + 1
            expected[unit, count:] = -100 * count
    torch.testing.assert_close(out, expected)


@pytest.mark.usefixtures("greenlet", "watchdog")
def test_missing_barrier_participant_raises_instead_of_hanging():
    out = torch.zeros(2, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="barrier deadlock"):
        divergent_kernel[2](out, 2)

    assert_names_restored()


@pytest.mark.usefixtures("greenlet", "watchdog")
def test_worker_exception_preserves_error_and_cleans_up(greenlet, monkeypatch):
    units = [(0, 0), (1, 0), (2, 0)]
    started: List[int] = []
    cleanup: List[int] = []
    late: List[int] = []

    class ParentProxy:

        def __init__(self, actual: Any) -> None:
            self.actual = actual
            self.switch_calls = 0

        def switch(self) -> None:
            self.switch_calls += 1
            self.actual.switch()

    module = greenlet
    parent = ParentProxy(module.getcurrent())

    class GreenletProxy:
        GreenletExit = module.GreenletExit

        def getcurrent(self) -> ParentProxy:
            return parent

        def greenlet(self, run: Any, parent: ParentProxy) -> Any:
            return module.greenlet(run, parent=parent.actual)

    original_import = builtins.__import__

    def import_greenlet(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "greenlet":
            return GreenletProxy()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_greenlet)

    def run_unit(block_idx: int, sub_block_idx: int) -> None:
        del sub_block_idx
        started.append(block_idx)
        if block_idx == 0:
            try:
                barrier()
            finally:
                cleanup.append(block_idx)
                barrier()
        elif block_idx == 1:
            raise ValueError("kernel boom")
        else:
            late.append(block_idx)

    barrier, run = interpreter_function.make_launch(run_unit, units)
    with pytest.raises(ValueError, match="kernel boom"):
        run()

    assert started == [0, 1]
    assert cleanup == [0]
    assert late == []
    assert parent.switch_calls == 1


@pytest.mark.usefixtures("greenlet")
def test_nested_jit_helper_barrier_is_rejected():
    out = torch.zeros(1, dtype=torch.float32)

    with pytest.raises(NotImplementedError, match="nested @asctile.jit helper"):
        nested_helper_kernel[2](out)

    assert_names_restored()


def test_nested_launch_is_rejected():
    out = torch.zeros(1, dtype=torch.float32)

    with interpreter_patch.barrier_scope(lambda: None):
        with pytest.raises(RuntimeError, match="nested interpreted kernel launches"):
            inner_kernel[1](out)

    assert_names_restored()


@pytest.mark.parametrize("error_type, expected_type, message", (
    (ImportError, ImportError, "python3 -m pip install greenlet"),
    (OSError, OSError, "greenlet is unavailable"),
))
def test_greenlet_import_failure(monkeypatch, error_type, expected_type, message):
    original_import = builtins.__import__

    def import_without_greenlet(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "greenlet":
            raise error_type("greenlet is unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_greenlet)
    out = torch.zeros(1, dtype=torch.float32)

    with pytest.raises(expected_type, match=message):
        order_kernel[1](out, 1)

    assert_names_restored()
