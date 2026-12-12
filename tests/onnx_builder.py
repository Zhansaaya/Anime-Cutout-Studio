"""Builds tiny ONNX models by hand (protobuf wire format) for tests.

The test model mimics ISNet-Anime's interface (input N×3×S×S float, output
N×1×S×S in [0,1]) with a trivial graph: mask = mean over RGB channels.
So a white shape on black gives a mask exactly where the shape is — enough to
verify letterboxing, cropping, resizing and the whole pipeline without the
176 MB real model.
"""
from __future__ import annotations

from pathlib import Path


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int(field: int, v: int) -> bytes:
    return _key(field, 0) + _varint(v)


def _bytes(field: int, data: bytes) -> bytes:
    return _key(field, 2) + _varint(len(data)) + data


def _str(field: int, s: str) -> bytes:
    return _bytes(field, s.encode())


def _dim(d) -> bytes:
    return _bytes(1, _int(1, d) if isinstance(d, int) else _str(2, d))


def _value_info(name: str, dims) -> bytes:
    shape = b"".join(_dim(d) for d in dims)
    tensor = _int(1, 1) + _bytes(2, shape)          # elem_type FLOAT=1, shape
    return _str(1, name) + _bytes(2, _bytes(1, tensor))


def mean_rgb_model(path: Path, size: int | str = 64, batch: int | str = 1) -> Path:
    attr_axes = _str(1, "axes") + _int(20, 7) + _int(8, 1)        # INTS [1]
    attr_keep = _str(1, "keepdims") + _int(20, 2) + _int(3, 1)   # INT 1
    node = (_str(1, "img") + _str(2, "mask") + _str(3, "mean") + _str(4, "ReduceMean")
            + _bytes(5, attr_axes) + _bytes(5, attr_keep))
    graph = (_bytes(1, node) + _str(2, "test")
             + _bytes(11, _value_info("img", [batch, 3, size, size]))
             + _bytes(12, _value_info("mask", [batch, 1, size, size])))
    model = _int(1, 8) + _str(2, "acs-test") + _bytes(7, graph) + _bytes(8, _str(1, "") + _int(2, 13))
    path.write_bytes(model)
    return path
