import gzip
from pathlib import Path

import numpy as np
import pytest
import zstandard

from adamixture.compat import is_torch_available
from adamixture.src import utils

# Genotype value as returned by the reader -> PLINK 2-bit code.
_CODE = {2: 0b00, 3: 0b01, 1: 0b10, 0: 0b11}


def _pack(values: np.ndarray) -> bytes:
    out = bytearray((len(values) + 3) // 4)
    for i, v in enumerate(values):
        out[i // 4] |= _CODE[int(v)] << (2 * (i % 4))
    return bytes(out)


def _genotypes(M: int, N: int) -> np.ndarray:
    # Mean allele frequency well below 0.5, so the reader does not flip the coding.
    rng = np.random.default_rng(0)
    return rng.choice([0, 1, 2, 3], size=(M, N), p=[0.6, 0.25, 0.1, 0.05]).astype(np.uint8)


def _write_fileset(tmp_path: Path, G: np.ndarray, header: bytes, individual_major: bool = False,
                   bed_bytes: bytes | None = None, compress: str | None = None) -> Path:
    M, N = G.shape
    if bed_bytes is None:
        rows = (G[:, i] for i in range(N)) if individual_major else (G[j] for j in range(M))
        bed_bytes = b"".join(_pack(r) for r in rows)
    data = header + bed_bytes
    bed = tmp_path / ("t.bed" if compress is None else f"t.bed.{compress}")
    if compress == "gz":
        data = gzip.compress(data)
    elif compress == "zst":
        data = zstandard.ZstdCompressor().compress(data)
    bed.write_bytes(data)
    (tmp_path / "t.fam").write_text("".join(f"F{i} I{i} 0 0 0 -9\n" for i in range(N)))
    (tmp_path / "t.bim").write_text("".join(f"1 rs{j} 0 {j + 1} A C\n" for j in range(M)))
    return bed


def _read(bed: Path, packed: bool | str = False) -> np.ndarray:
    G, _, _ = utils.read_data(str(bed), packed=packed, chrom_mode="all", verbose=False)
    return G


PACKED_MODES = [
    False,
    "cpu",
    pytest.param(True, marks=pytest.mark.skipif(not is_torch_available(), reason="requires torch")),
]


SNP_MAJOR = bytes([0x6C, 0x1B, 0x01])
IND_MAJOR = bytes([0x6C, 0x1B, 0x00])


@pytest.mark.parametrize(("M", "N"), [(8, 8), (9, 7)])
def test_snp_major_reads_correctly(tmp_path: Path, M: int, N: int) -> None:
    G = _genotypes(M, N)
    assert np.array_equal(_read(_write_fileset(tmp_path, G, SNP_MAJOR)), G)


@pytest.mark.parametrize(("M", "N"), [(8, 8), (9, 8), (8, 7)])
@pytest.mark.parametrize("compress", [None, "gz", "zst"])
@pytest.mark.parametrize("packed", PACKED_MODES)
def test_individual_major_is_rejected(tmp_path: Path, M: int, N: int, compress: str | None,
                                      packed: bool | str) -> None:
    # (8, 8) used to pass the size checks and be decoded as SNP-major without any error.
    bed = _write_fileset(tmp_path, _genotypes(M, N), IND_MAJOR, individual_major=True, compress=compress)
    with pytest.raises(ValueError, match="individual-major"):
        _read(bed, packed)


def test_bad_magic_is_rejected(tmp_path: Path) -> None:
    bed = _write_fileset(tmp_path, _genotypes(8, 8), bytes([0x00, 0x00, 0x01]))
    with pytest.raises(ValueError, match="magic bytes"):
        _read(bed)


def test_short_file_is_rejected(tmp_path: Path) -> None:
    bed = _write_fileset(tmp_path, _genotypes(8, 8), b"", bed_bytes=b"\x6c")
    with pytest.raises(ValueError, match="magic bytes"):
        _read(bed)


def test_unknown_mode_byte_is_rejected(tmp_path: Path) -> None:
    bed = _write_fileset(tmp_path, _genotypes(8, 8), bytes([0x6C, 0x1B, 0x02]))
    with pytest.raises(ValueError, match="unknown BED mode byte 0x02"):
        _read(bed)


@pytest.mark.parametrize("delta", [-1, 1])
def test_size_mismatch_is_rejected(tmp_path: Path, delta: int) -> None:
    G = _genotypes(8, 8)
    data = b"".join(_pack(G[j]) for j in range(8))
    data = data[:delta] if delta < 0 else data + b"\x00" * delta
    bed = _write_fileset(tmp_path, G, SNP_MAJOR, bed_bytes=data)
    with pytest.raises(ValueError, match="does not match the .fam/.bim"):
        _read(bed)
