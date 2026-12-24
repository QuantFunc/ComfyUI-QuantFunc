"""L0 C-ABI marshaling primitives isolating raw `ctypes` strictly inside `qf_internal/capi/`."""
from __future__ import annotations

import ctypes as _ctypes
from typing import Any

Array = _ctypes.Array
CDLL = _ctypes.CDLL
CFUNCTYPE = _ctypes.CFUNCTYPE
_CFuncPtr = _ctypes._CFuncPtr
POINTER = _ctypes.POINTER
Structure = _ctypes.Structure
addressof = _ctypes.addressof
byref = _ctypes.byref
c_bool = _ctypes.c_bool
c_char = _ctypes.c_char
c_char_p = _ctypes.c_char_p
c_double = _ctypes.c_double
c_float = _ctypes.c_float
c_int = _ctypes.c_int
c_int32 = _ctypes.c_int32
c_int64 = _ctypes.c_int64
c_size_t = _ctypes.c_size_t
c_uint8 = _ctypes.c_uint8
c_uint32 = _ctypes.c_uint32
c_uint64 = _ctypes.c_uint64
c_void_p = _ctypes.c_void_p
cast = _ctypes.cast
create_string_buffer = _ctypes.create_string_buffer
memset = _ctypes.memset
pointer = _ctypes.pointer
sizeof = _ctypes.sizeof
string_at = _ctypes.string_at
DIM3 = _ctypes.c_int32 * len((0, 0, 0))
DIM5 = _ctypes.c_int32 * len((0, 0, 0, 0, 0))


def zero_init_struct(struct_obj: Any) -> Any:
    """Zero-initialize a C-ABI struct and populate its `struct_size` header field."""
    memset(byref(struct_obj), 0, sizeof(struct_obj))
    if hasattr(struct_obj, "struct_size"):
        struct_obj.struct_size = sizeof(struct_obj)
    return struct_obj
