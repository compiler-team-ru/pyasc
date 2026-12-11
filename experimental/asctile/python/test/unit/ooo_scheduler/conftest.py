# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fixtures of the out-of-order scheduler unit tests."""

from asc._C.libpyasc import asctile, ir
import pytest


@pytest.fixture
def builder():
    """A builder over a private context, used to create the task element types."""
    context = ir.Context()
    builder = ir.Builder(context)
    # Types reference the context without owning it: keep it alive with the builder.
    builder.context = context
    return builder


@pytest.fixture
def context():
    """An MLIR context with the Asc and AscTile dialects loaded."""
    loaded = ir.Context()
    loaded.disable_multithreading()
    ir.load_dialects(loaded)
    asctile.ir.load_dialects(loaded)
    return loaded
