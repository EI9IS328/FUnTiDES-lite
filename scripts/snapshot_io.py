"""Read native SEM mesh, raw pressure and quantized pressure files."""

from pathlib import Path
import struct

import numpy as np


def load_mesh(path, *, check_finite=True):
    """Read one (x, y, z) triplet per node, in snapshot pressure order."""
    path = Path(path)
    size = path.stat().st_size
    if size == 0 or size % 12 != 0:
        raise ValueError(f"Expected nonempty mesh.bin, 12 bytes/node: {path}")
    coordinates = np.fromfile(path, dtype="=f4")
    if coordinates.size != size // 4:
        raise ValueError(f"Incomplete mesh: {path}")
    coordinates = coordinates.reshape(-1, 3)
    if check_finite and not np.all(np.isfinite(coordinates)):
        raise ValueError(f"Nonfinite mesh coordinates: {path}")
    return coordinates


def load_snapshot(path, node_count, *, check_finite=True):
    """Read pressures and require exactly one value per mesh node."""
    path = Path(path)
    if path.suffix == ".qbin":
        return load_quantized_snapshot(path, node_count)
    if node_count <= 0 or path.stat().st_size != 4 * node_count:
        raise ValueError(f"Expected one float32 pressure per mesh node: {path}")
    pressures = np.fromfile(path, dtype="=f4")
    if pressures.size != node_count:
        raise ValueError(f"Incomplete snapshot: {path}")
    if check_finite and not np.all(np.isfinite(pressures)):
        raise ValueError(f"Nonfinite snapshot pressures: {path}")
    return pressures


def load_quantized_snapshot(path, node_count):
    """Reconstruct float32 pressures from the bounds and unsigned codes."""
    header = struct.Struct("=BBff")  # Bits, encoding (0 raw, 1 RLE), min, max.
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as source:
        metadata = source.read(header.size)
        if node_count <= 0 or len(metadata) != header.size:
            raise ValueError(f"Invalid quantized snapshot header: {path}")
        bits, encoding, minimum, maximum = header.unpack(metadata)
        if bits not in (8, 16) or encoding not in (0, 1):
            raise ValueError(f"Invalid quantized snapshot bits or encoding: {path}")
        if not np.isfinite([minimum, maximum]).all() or minimum > maximum:
            raise ValueError(f"Invalid quantized snapshot bounds: {path}")
        code_type = np.dtype(f"=u{bits // 8}")
        if encoding == 0:
            if size != header.size + node_count * code_type.itemsize:
                raise ValueError(f"Invalid quantized snapshot size: {path}")
            codes = np.fromfile(source, dtype=code_type, count=node_count)
        else:
            codes = _read_quantized_runs(source, size - header.size, code_type, node_count, path)
    if codes.size != node_count:
        raise ValueError(f"Incomplete quantized snapshot: {path}")
    if minimum == maximum:
        return np.full(node_count, minimum, dtype=np.float32)
    pressures = codes.astype(np.float64)
    pressures /= (1 << bits) - 1
    pressures *= maximum - minimum
    pressures += minimum
    # Avoid cancellation at the endpoints when the bounds differ by many orders of magnitude.
    pressures[codes == 0] = minimum
    pressures[codes == (1 << bits) - 1] = maximum
    return pressures.astype(np.float32)


def _read_quantized_runs(source, size, code_type, node_count, path):
    count_field = struct.Struct("=Q")
    count_bytes = source.read(count_field.size)
    if len(count_bytes) != count_field.size:
        raise ValueError(f"Missing RLE run count: {path}")
    (run_count,) = count_field.unpack(count_bytes)
    run_type = np.dtype([("code", code_type), ("count", "=u4")])
    if not 0 < run_count <= node_count or size != count_field.size + run_count * run_type.itemsize:
        raise ValueError(f"Invalid quantized RLE payload size: {path}")
    runs = np.fromfile(source, dtype=run_type, count=run_count)
    counts = runs["count"]
    if runs.size != run_count or np.any(counts == 0) or counts.sum(dtype=np.uint64) != node_count:
        raise ValueError(f"Invalid quantized RLE run lengths: {path}")
    return np.repeat(runs["code"], counts)
