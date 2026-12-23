# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Project-wide closed dtype registry.

``DataType`` is the hardware element-type list: every spelling Ascend can carry,
not a record of which programming interface accepts it. ``asc.language`` and
extensions such as ``asc.experimental.te`` re-export the same interned
instances. Each API decides which names it can lower and raises its own error
for the rest::

    >>> import asc
    >>> from asc.experimental import te
    >>> asc.float16 is te.f16 is te.T.half
    True

A ``DataType`` carries every spelling a backend needs: ``name`` (canonical
Pythonic spelling, e.g. ``"float16"``), ``mlir`` (MLIR element-type spelling,
e.g. ``"f16"``), ``cpp`` (AscendC C++ spelling, e.g. ``"half"``), and
``c0_element`` (default DATA-layout C0). Construction is closed:
``DataType(name)`` interns any accepted spelling and unknown names raise
``ValueError``.

This module is pure Python and imports no MLIR bindings at module import time
(``to_ir`` / ``from_ir`` resolve them lazily).

Out of scope: ``asc.lib.host.DataType`` (``DT_FLOAT16`` …) is CANN's pybind11
tiling enum — an external ABI that maps to, but cannot be replaced by, this
registry.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional


class DataType:
    """One interned element type from the hardware dtype list.

    ``name`` is the canonical Pythonic spelling (``"float16"``); ``cpp`` is the
    AscendC C++ spelling (``"half"``); ``mlir`` is the MLIR element-type
    spelling (``"f16"``). ``width_bits`` / ``kind`` describe the value;
    ``c0_element`` is the default DATA-layout C0 (``None`` when the type has
    no fractal layout). Which API may use the type is not stored here.

    Construction is closed: ``DataType("f16") is DataType("float16")`` and unknown
    names raise ``ValueError``. Instances are read-only.
    """

    __slots__ = ("_name", "_width_bits", "_kind", "_mlir", "_cpp", "_c0_element", "_aliases", "_type_builder",
                 "_value_builder")

    class Kind(Enum):
        Any = ""
        Int = "int"
        Float = "float"
        UInt = "uint"

    # Slot types (assigned once by _register at registry bootstrap).
    _name: str
    _width_bits: Optional[int]
    _kind: Kind
    _mlir: Optional[str]
    _cpp: Optional[str]
    _c0_element: Optional[int]
    _aliases: tuple[str, ...]
    _type_builder: Optional[str]
    _value_builder: Optional[str]

    def __new__(cls, name: str) -> "DataType":
        if not isinstance(name, str):
            raise TypeError(f"dtype name must be a string, got {type(name).__name__}")
        found = _REGISTRY.get(name)
        if found is None:
            raise ValueError(f"unknown dtype {name!r}")
        return found

    def __init__(self, name: str) -> None:
        """No-op: instances are initialized once at registry bootstrap."""

    # -- Identity and spellings ------------------------------------------------

    @property
    def name(self) -> str:
        """Canonical Pythonic spelling (e.g. ``"float16"``)."""
        return self._name

    @property
    def mlir(self) -> Optional[str]:
        """MLIR element-type spelling (e.g. ``"f16"``); ``None`` when no MLIR type carries the format.

        The spelling is the upstream builtin when one exists, or a pyasc
        dialect type for formats upstream MLIR does not represent
        (``"!te.hif8"`` for Huawei HiFloat8) — never a look-alike builtin
        standing in for a semantically different format.
        """
        return self._mlir

    @property
    def mlir_min_version(self) -> Optional[tuple[int, int]]:
        """Minimum upstream MLIR/LLVM version whose builtin type parser accepts ``mlir``.

        ``None`` when the running bindings already parse the spelling. The
        spelling declared in ``mlir`` is always the *real* upstream one — the
        registry never substitutes a look-alike type. When the running
        ``asc._C`` / libpyasc toolchain is older, tracing fails with an
        explicit version error instead of silently emitting the wrong type.
        """
        return None

    @property
    def cpp(self) -> Optional[str]:
        """AscendC C++ spelling (e.g. ``"half"``); ``None`` when not a C++ element type."""
        return self._cpp

    @property
    def aliases(self) -> tuple[str, ...]:
        """Extra accepted spellings beyond ``name`` and ``cpp``."""
        return self._aliases

    @property
    def keys(self) -> tuple[str, ...]:
        """Every accepted spelling: canonical name, C++ spelling, then aliases."""
        out = [self._name]
        if self._cpp is not None and self._cpp != self._name:
            out.append(self._cpp)
        out.extend(a for a in self._aliases if a not in out)
        return tuple(out)

    # -- Properties --------------------------------------------------------------

    @property
    def width_bits(self) -> Optional[int]:
        return self._width_bits

    @property
    def bitwidth(self) -> Optional[int]:
        """Backward-compatible alias of ``width_bits`` (``asc.language`` spelling)."""
        return self._width_bits

    @property
    def kind(self) -> "DataType.Kind":
        return self._kind

    @property
    def c0_element(self) -> Optional[int]:
        """Default DATA-layout C0 in elements; ``None`` when not applicable."""
        return self._c0_element

    # -- Queries (asc.language DataType contract) --------------------------------

    def is_int(self) -> bool:
        return self.is_signed() or self.is_unsigned()

    def is_float(self) -> bool:
        return self._kind is DataType.Kind.Float

    def is_numeric(self) -> bool:
        return self.is_int() or self.is_float()

    def is_signed(self) -> bool:
        return self._kind is DataType.Kind.Int

    def is_unsigned(self) -> bool:
        return self._kind is DataType.Kind.UInt

    def is_void(self) -> bool:
        return self._name == "void"

    def sizeof(self) -> int:
        if self._width_bits is None:
            raise ValueError(f"DataType does not have a bitwidth: {self.name}")
        div, mod = divmod(self._width_bits, 8)
        if mod != 0:
            raise ValueError(f"DataType bitwidth does not fit an integer number of bytes: {self.name}")
        return div

    # -- MLIR bridge (lazy: no MLIR import at module load) -----------------------

    def to_ir(self):
        """MLIR type via the official builders (``asc._C``), imported lazily."""
        from .utils import global_builder

        builder = global_builder.get_ir_builder()
        return getattr(builder, self._type_builder)()

    @classmethod
    def from_ir(cls, ir_type) -> "DataType":
        name = ir_type.get_py_name()
        if name:
            return cls(name)
        raise ValueError(f"IR type doesn't have a Pythonic name: {ir_type}")

    # -- Dunder --------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"DataType({self.name!r})"

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DataType) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __reduce__(self):
        return (DataType, (self._name, ))


_K = DataType.Kind

# (canonical name, width_bits, kind, mlir, cpp, c0_element, aliases, mlir_min_version).
# The C++ spelling is always an accepted key, so it is not repeated in aliases.
# C0_ELEMENT mirrors asc-devkit C0_SIZE / sizeof(T): 2-byte → 16, 4-byte → 8,
# 8-byte → 4, 1-byte → 32, 4-bit packed IsB4Type → 64.
# ``mlir`` is always the *real* MLIR spelling of the format: the upstream
# builtin when one exists (``f16``, ``f8E4M3FN``), or the pyasc dialect type
# that honestly carries it when no builtin does (``!te.hif8``) — never a
# look-alike substitution. ``mlir_min_version`` marks upstream spellings the
# running bindings (LLVM/MLIR 19) cannot parse yet — tracing them fails with an
# explicit version error.
_Spec = tuple[str, Optional[int], "DataType.Kind", Optional[str], Optional[str], Optional[int], tuple[str, ...],
              Optional[tuple[int, int]]]
_SPECS: tuple[_Spec, ...] = (
    ("void", None, _K.Any, None, "void", None, (), "get_none_type", None),
    ("int1", 1, _K.Int, "i1", None, None, ("bit", ), "get_i1_type", "get_i1"),
    ("int8", 8, _K.Int, "i8", "int8_t", 32, ("i8", "bool_"), "get_i8_type", "get_i8"),
    ("int16", 16, _K.Int, "i16", "int16_t", 16, ("i16", ), "get_i16_type", "get_i16"),
    ("int32", 32, _K.Int, "i32", "int32_t", 8, ("i32", "int_"), "get_i32_type", "get_i32"),
    ("int64", 64, _K.Int, "i64", "int64_t", 4, ("i64", ), "get_i64_type", "get_i64"),
    ("uint8", 8, _K.UInt, "ui8", "uint8_t", 32, ("u8", ), "get_ui8_type", "get_ui8"),
    ("uint16", 16, _K.UInt, "ui16", "uint16_t", 16, ("u16", ), "get_ui16_type", "get_ui16"),
    ("uint32", 32, _K.UInt, "ui32", "uint32_t", 8, ("u32", ), "get_ui32_type", "get_ui32"),
    ("uint64", 64, _K.UInt, "ui64", "uint64_t", 4, ("u64", ), "get_ui64_type", "get_ui64"),
    ("float16", 16, _K.Float, "f16", "half", 16, ("f16", ), "get_f16_type", "get_f16"),
    ("bfloat16", 16, _K.Float, "bf16", "bfloat16_t", 16, ("bf16", ), "get_bf16_type", "get_bf16"),
    ("float32", 32, _K.Float, "f32", "float", 8, ("f32", "float_"), "get_f32_type", "get_f32"),
    ("float64", 64, _K.Float, "f64", "double", None, ("f64", ), "get_f64_type", "get_f64"),
    ("int4", 4, _K.Int, "i4", "int4b_t", 32, ("i4", ), "", None),
    ("float8_e4m3fn", 8, _K.Float, "f8E4M3FN", "fp8_e4m3fn_t", 32, ("float8_e4m3fn", "float8_e4m3fn_t", "float8_e4m3_t",
                                                                    "fp8_e4m3fn"), "get_f8e4m3fn_type", "get_f8e4m3fn"),
    ("float8_e5m2", 8, _K.Float, "f8E5M2", "fp8_e5m2_t", 32, ("fp8_e5m2", "float8_e5m2_t"), "get_f8e5m2_type",
     "get_f8e5m2"),
    ("float8_e8m0fnu", 8, _K.Float, "!te.fp8_e8m0", "fp8_e8m0_t", 32, ("fp8", "float8_e8m0_t", "fp8_e8m0"),
     "get_f8e8m0fnu_type", None),
    ("hifloat8", 8, _K.Float, "!te.hif8", "hifloat8_t", 32, ("hif8", ), None, None),
    ("float4_e2m1fn_x2", 4, _K.Float, "f4E2M1FN", "fp4x2_e2m1_t", 64, ("f4", "fp4", "fp4x2_e2m1", "float4_e2m1x2_t"),
     "get_f4e2m1fn_x2_type", None),
    ("float4_e1m2fn_x2", 4, _K.Float, None, "fp4x2_e1m2_t", 64, ("float4_e1m2x2_t", "fp4x2_e1m2"),
     "get_f4e1m2fn_x2_type", None),
)

_REGISTRY: dict[str, DataType] = {}
_CANONICAL: dict[str, DataType] = {}


def _register(name: str, width_bits: Optional[int], kind: DataType.Kind, mlir: Optional[str], cpp: Optional[str],
              c0_element: Optional[int], aliases: tuple[str, ...], type_builder: Optional[str],
              value_builder: Optional[str]) -> DataType:
    dt = object.__new__(DataType)
    dt._name = name
    dt._width_bits = width_bits
    dt._kind = kind
    dt._mlir = mlir
    dt._cpp = cpp
    dt._c0_element = c0_element
    dt._aliases = aliases
    dt._type_builder = type_builder
    dt._value_builder = value_builder
    _CANONICAL[name] = dt
    for key in dt.keys:
        existing = _REGISTRY.get(key)
        if existing is not None:
            # Registry invariant, not an assert: it must hold even under `python -O`.
            raise RuntimeError(f"dtype spelling {key!r} claimed by both {existing.name!r} and {name!r}")
        _REGISTRY[key] = dt
    return dt


for _spec in _SPECS:
    _register(*_spec)

# Canonical instances (module-level, importable).
void = _CANONICAL["void"]
int1 = _CANONICAL["int1"]
int8 = _CANONICAL["int8"]
int16 = _CANONICAL["int16"]
int32 = _CANONICAL["int32"]
int64 = _CANONICAL["int64"]
uint8 = _CANONICAL["uint8"]
uint16 = _CANONICAL["uint16"]
uint32 = _CANONICAL["uint32"]
uint64 = _CANONICAL["uint64"]
float16 = _CANONICAL["float16"]
bfloat16 = _CANONICAL["bfloat16"]
float32 = _CANONICAL["float32"]
float64 = _CANONICAL["float64"]
int4 = _CANONICAL["int4"]
float4_e2m1fn_x2 = _CANONICAL["float4_e2m1fn_x2"]
float4_e1m2fn_x2 = _CANONICAL["float4_e1m2fn_x2"]
float8_e4m3fn = _CANONICAL["float8_e4m3fn"]
float8_e5m2 = _CANONICAL["float8_e5m2"]
float8_e8m0fnu = _CANONICAL["float8_e8m0fnu"]
hifloat8 = _CANONICAL["hifloat8"]

# Historical alias references (same instances).
bit = int1
bool_ = int8
int_ = int32
half = float16
float_ = float32
double = float64
fp8_e4m3fn = float8_e4m3fn
fp8_e5m2 = float8_e5m2
fp4 = float4_e2m1fn_x2
fp4x2_e1m2 = float4_e1m2fn_x2
fp8_e8m0 = float8_e8m0fnu


class KnownTypes:
    """Namespace wrapper over the registry instances (``KnownTypes.float32``)."""

    void = void
    int1 = int1
    int8 = int8
    int16 = int16
    int32 = int32
    int64 = int64
    float16 = float16
    bfloat16 = bfloat16
    float32 = float32
    float64 = float64
    uint8 = uint8
    uint16 = uint16
    uint32 = uint32
    uint64 = uint64
    bit = bit
    bool_ = bool_
    int_ = int_
    half = half
    float_ = float_
    double = double
    float8_e4m3fn = float8_e4m3fn
    float8_e5m2 = float8_e5m2
    float8_e8m0fnu = float8_e8m0fnu
    float4_e2m1fn_x2 = float4_e2m1fn_x2
    float4_e1m2fn_x2 = float4_e1m2fn_x2


_MLIR_PARSE_CACHE: dict[str, tuple[int, bool]] = {}


def mlir_supports(dtype: Any) -> bool:
    """Whether the running libpyasc toolchain parses this dtype's MLIR spelling.

    Capability probe (not a version check): the registry always declares the
    *real* spelling, so a type gated by ``mlir_min_version`` simply fails to
    parse on older toolchains and starts working the day the toolchain is
    upgraded — no registry edit needed. Dialect-carried spellings parse through
    loaders registered by optional extensions in the same probe. Types with
    ``mlir=None`` (no MLIR representation at all, e.g. ``fp4x2_e1m2``) always
    return ``False``.

    Lazy: ``asc._C`` and extension loaders are imported on first call, never at
    module import time.
    """
    dt = as_dtype(dtype)
    if dt.mlir is None:
        return False
    from ...common import dialect_loader

    generation = dialect_loader.dialect_loader_generation()
    cached = _MLIR_PARSE_CACHE.get(dt.mlir)
    if cached is not None and cached[0] == generation:
        return cached[1]
    try:
        from ..._C import ir as _cir

        ctx = _cir.Context()
        _cir.load_dialects(ctx)
        dialect_loader.load_dialects(ctx)
        _cir.Type.parse(dt.mlir, ctx)
        ok = True
    except Exception:
        ok = False
    _MLIR_PARSE_CACHE[dt.mlir] = (generation, ok)
    return ok


def as_dtype(dtype: Any) -> DataType:
    """Intern *dtype* to the registry instance.

    Accepts a ``DataType`` (re-interned by ``name`` so a forged instance cannot
    smuggle an unknown spelling), an accepted spelling (canonical name, C++
    spelling, or alias), or any object carrying a string ``.name``. Unknown
    names raise ``ValueError``.
    """
    if isinstance(dtype, DataType):
        found = _CANONICAL.get(dtype.name)
        if found is None:
            raise ValueError(f"unknown dtype {dtype!r}")
        return found
    key: Any = dtype
    if not isinstance(key, str):
        name = getattr(dtype, "name", None)
        key = name if isinstance(name, str) else str(dtype)
    found = _REGISTRY.get(key)
    if found is None:
        raise ValueError(f"unknown dtype {dtype!r}")
    return found


__all__ = [
    "DataType",
    "KnownTypes",
    "as_dtype",
    "mlir_supports",
    "void",
    "int1",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "int4",
    "fp4",
    "fp4x2_e1m2",
    "fp8_e4m3fn",
    "fp8_e5m2",
    "float8_e4m3fn",
    "float8_e5m2",
    "fp8_e8m0",
    "hifloat8",
    "bit",
    "bool_",
    "int_",
    "half",
    "float_",
    "double",
]
