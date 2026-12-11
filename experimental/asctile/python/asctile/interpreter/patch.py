# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from contextlib import contextmanager
import types
from typing import Any, Callable, Dict, Generator, Optional, Tuple, Union

current_barrier: Optional[Callable[[], None]] = None

overrides: Dict[str, Any] = {}


def override(obj: Union[Any, str], name: Optional[str] = None) -> Any:
    if isinstance(obj, str):
        return lambda target: override(target, obj)
    key = name or obj.__name__
    if overrides.setdefault(key, obj) is not obj:
        raise RuntimeError(f"'{key}' is already overridden")
    return obj


def make_module() -> types.ModuleType:
    import asc.experimental.asctile as asctile
    module = types.ModuleType("asctile")
    for name in asctile.__all__:
        value = getattr(asctile, name)
        if hasattr(value, "__wrapped__"):
            continue
        setattr(module, name, value)
    for name, value in overrides.items():
        setattr(module, name, value)
    return module


overrides_by_function: Dict[Any, Any] = {}


def has_barrier() -> bool:
    return current_barrier is not None


@contextmanager
def barrier_scope(barrier: Optional[Callable[[], None]]) -> Generator[None, None, None]:
    global current_barrier
    previous = current_barrier
    current_barrier = barrier
    try:
        yield
    finally:
        current_barrier = previous


def nested_helper_barrier() -> None:
    raise NotImplementedError("'sync_all' inside a nested @asctile.jit helper is not supported by the interpreter")


def validate_sync_all(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
    if not args and not kwargs:
        return
    if len(args) == 1 and not kwargs and args[0] is True:
        return
    if not args and kwargs.keys() == {"is_aiv_only"} and kwargs["is_aiv_only"] is True:
        return
    raise NotImplementedError("the interpreter supports only 'sync_all()', 'sync_all(True)', and "
                              "'sync_all(is_aiv_only=True)'")


def to_interpreted(value: Any) -> Any:
    if not isinstance(value, types.FunctionType):
        return value
    if not overrides_by_function:
        import asc.experimental.asctile as asctile
        for name in asctile.__all__:
            if name in overrides:
                overrides_by_function[getattr(asctile, name)] = overrides[name]
    return overrides_by_function.get(value, value)


def make_asc_module() -> types.ModuleType:
    import asc
    module = types.ModuleType("asc")

    def __getattr__(name: str) -> Any:
        return getattr(asc, name)

    def sync_all(*args: Any, **kwargs: Any) -> None:
        validate_sync_all(args, kwargs)
        barrier = current_barrier
        if barrier is None:
            raise RuntimeError("'sync_all' requires an active interpreted kernel launch")
        barrier()

    module.__getattr__ = __getattr__
    module.sync_all = sync_all
    return module
