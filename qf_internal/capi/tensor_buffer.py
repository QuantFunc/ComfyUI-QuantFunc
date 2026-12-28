"""L1 C-ABI/ctypes buffer bridge for readonly CPU tensor views without NumPy."""
from __future__ import annotations

import ctypes
import sys
from typing import Any


class _TensorBytesOwner:
    """Zero-copy PEP 688 readonly byte buffer owner keeping the backing CPU tensor alive."""

    __slots__ = ("_tensor", "_arr")

    def __init__(self, tensor: Any, arr: Any) -> None:
        self._tensor = tensor
        self._arr = arr

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._arr).cast("B").toreadonly()


def tensor_to_buffer_readonly(tensor: Any) -> memoryview:
    """Return a readonly 1D bytes memoryview over a tensor without NumPy or SDK imports."""
    cpu_contig = tensor.detach().to(device="cpu").contiguous()
    nbytes = int(cpu_contig.numel()) * int(cpu_contig.element_size())
    if nbytes == 0:
        return memoryview(b"").toreadonly()
    if sys.version_info >= (3, 12):
        arr = (ctypes.c_ubyte * nbytes).from_address(int(cpu_contig.data_ptr()))
        return memoryview(_TensorBytesOwner(cpu_contig, arr))
    return memoryview(ctypes.string_at(int(cpu_contig.data_ptr()), nbytes)).toreadonly()
