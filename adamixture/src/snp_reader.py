from __future__ import annotations

import gzip
import logging
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from typing import Iterator

import numpy as np

from .compat import require_torch

from .utils_c import (
    flip_packed,
    flip_unpacked,
    get_mean_packed,
    get_mean_unpacked,
    pack_genotypes,
    read_bcf_file,
    read_bcf_file_packed,
    read_bed,
    read_bed_packed,
    read_pgen_file,
    read_pgen_file_packed,
    read_vcf_file,
    read_vcf_file_packed,
)

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


class SNPReader:
    """
    Wrapper to read genotype data from several formats.
    """
    _COMPRESSION_EXTENSIONS = (".gz", ".zst")
    _GENOTYPE_EXTENSIONS = (".bed", ".vcf", ".pgen", ".psam", ".pvar", ".fam", ".bim", ".bcf")
    _BED_MAGIC = b"\x6c\x1b"
    _BED_SNP_MAJOR = 0x01
    _BED_INDIVIDUAL_MAJOR = 0x00

    def _open_zst(self, path: Path, mode: str):
        try:
            import zstandard as zstd
        except ImportError as exc:
            raise ImportError(
                "Reading .zst-compressed genotype files requires the 'zstandard' package."
            ) from exc
        return zstd.open(path, mode, encoding="utf-8" if "t" in mode else None)

    def _read_bgzf_or_gzip(self, filename: str | Path) -> bytes:
        """
        Description:
        Reads a BGZF-compressed file, falling back to generic gzip.

        Args:
            filename (str | Path): Input file path.

        Returns:
            bytes: Decompressed bytes stream.
        """
        import zlib
        chunks = []
        with open(filename, "rb") as handle:
            while True:
                header = handle.read(12)
                if not header:
                    return b"".join(chunks)
                if len(header) < 12 or header[:3] != b"\x1f\x8b\x08" or not (header[3] & 4):
                    break

                xlen = int.from_bytes(header[10:12], "little")
                extra = handle.read(xlen)
                if len(extra) != xlen:
                    raise EOFError("Unexpected end of BGZF extra header.")

                extra_offset = 0
                block_size = None
                while extra_offset + 4 <= xlen:
                    subfield_len = int.from_bytes(extra[extra_offset + 2:extra_offset + 4], "little")
                    if extra_offset + 4 + subfield_len > xlen:
                        raise ValueError("Malformed BGZF extra header: subfield length extends beyond XLEN.")
                    if extra[extra_offset:extra_offset + 2] == b"BC" and subfield_len == 2:
                        block_size = int.from_bytes(extra[extra_offset + 4:extra_offset + 6], "little") + 1
                        break
                    extra_offset += 4 + subfield_len

                if block_size is None:
                    break

                remaining = block_size - 12 - xlen
                if remaining < 8:
                    raise ValueError("Malformed BGZF block: block size is too small.")

                block_tail = handle.read(remaining)
                if len(block_tail) != remaining:
                    raise EOFError("Unexpected end of BGZF block.")

                compressed = block_tail[:-8]
                if compressed:
                    chunk = zlib.decompress(compressed, -15)
                    if chunk:
                        chunks.append(chunk)

        with gzip.open(filename, "rb") as handle:
            return handle.read()

    def _open_text(self, path: Path):
        if path.suffix == ".gz":
            return gzip.open(path, "rt")
        if path.suffix == ".zst":
            return self._open_zst(path, "rt")
        return open(path)

    @contextmanager
    def _materialize_binary(self, path: Path) -> Iterator[Path]:
        if path.suffix not in self._COMPRESSION_EXTENSIONS:
            yield path
            return

        inner_suffix = path.suffixes[-2] if len(path.suffixes) >= 2 else ""
        tmp = tempfile.NamedTemporaryFile(suffix=inner_suffix, delete=False)
        tmp_path = Path(tmp.name)
        try:
            with tmp:
                if path.suffix == ".gz":
                    source = gzip.open(path, "rb")
                elif path.suffix == ".zst":
                    source = self._open_zst(path, "rb")
                else:
                    source = open(path, "rb")
                with source:
                    shutil.copyfileobj(source, tmp)
            yield tmp_path
        finally:
            tmp_path.unlink(missing_ok=True)

    def _compressed_variants(self, extension: str) -> tuple[str, ...]:
        return (extension, *(extension + compression for compression in self._COMPRESSION_EXTENSIONS))

    def _known_extensions(self, extensions: list[str] | tuple[str, ...]) -> tuple[str, ...]:
        expanded = []
        for extension in extensions:
            if extension.endswith(self._COMPRESSION_EXTENSIONS):
                expanded.append(extension)
            else:
                expanded.extend(self._compressed_variants(extension))
        return tuple(dict.fromkeys(expanded))

    def _resolve_existing(
        self,
        base_path: str,
        extensions: list[str] | tuple[str, ...],
        requested_file: str | None = None,
    ) -> Path | None:
        known_extensions = self._known_extensions(extensions)

        if requested_file is not None:
            requested_path = Path(requested_file)
            requested_str = str(requested_path)
            if requested_path.exists() and any(requested_str.endswith(extension) for extension in known_extensions):
                return requested_path

        for extension in known_extensions:
            candidate = Path(base_path + extension)
            if candidate.exists():
                return candidate
        return None

    def _parse_chromosome_number(self, chrom: str) -> int | None:
        """
        Description:
        Parses plain numeric chromosome labels and common chr-prefixed labels.

        Args:
            chrom (str): Chromosome label from the variant metadata.

        Returns:
            int | None: Parsed chromosome number, or None if the label is non-numeric.
        """
        chrom = chrom.strip()
        if chrom.lower().startswith("chr"):
            chrom = chrom[3:]
        if not chrom.isdigit():
            return None
        return int(chrom)

    @staticmethod
    def _normalize_specific_chrom(
        specific_chrom: list | tuple | str | int | set | None
    ) -> list[int | str] | None:
        """
        Description:
        Normalizes specific_chrom parameter into a cleaned list of chromosome identifiers.

        Args:
            specific_chrom: Input chromosomes specification.

        Returns:
            list[int | str] | None: Cleaned list of chromosome identifiers or None.
        """
        if specific_chrom is None:
            return None

        if isinstance(specific_chrom, (int, str)):
            raw_items = [str(specific_chrom)]
        elif isinstance(specific_chrom, (list, tuple, set)):
            raw_items = [str(item) for item in specific_chrom]
        else:
            return None

        cleaned_items = []
        for item in raw_items:
            parts = [p.strip() for p in item.replace(",", " ").split() if p.strip()]
            for p in parts:
                p_clean = p[3:] if p.lower().startswith("chr") and p[3:].isdigit() else p
                if p_clean.isdigit():
                    val = int(p_clean)
                    if val not in cleaned_items:
                        cleaned_items.append(val)
                else:
                    if p not in cleaned_items:
                        cleaned_items.append(p)

        return cleaned_items if len(cleaned_items) > 0 else None

    @classmethod
    def _prepare_specific_chrom(
        cls, specific_chrom: list | tuple | str | int | set | None
    ) -> tuple[set[int], set[str]] | None:
        norm = cls._normalize_specific_chrom(specific_chrom)
        if norm is None:
            return None

        allowed_nums: set[int] = set()
        allowed_strs: set[str] = set()

        for item in norm:
            if isinstance(item, int):
                allowed_nums.add(item)
                allowed_strs.add(str(item))
                allowed_strs.add(f"chr{item}")
            else:
                s_lower = str(item).strip().lower()
                allowed_strs.add(s_lower)
                if s_lower.startswith("chr"):
                    bare = s_lower[3:]
                    allowed_strs.add(bare)
                    if bare.isdigit():
                        allowed_nums.add(int(bare))
                else:
                    allowed_strs.add(f"chr{s_lower}")
                    if s_lower.isdigit():
                        allowed_nums.add(int(s_lower))

        return allowed_nums, allowed_strs

    def _keep_chromosome(
        self,
        chrom: str,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
    ) -> bool:
        """
        Description:
        Decides whether a variant should be kept under the configured chromosome filter.

        Args:
            chrom (str): Chromosome label from the variant metadata.
            chrom_mode (str): Chromosome filter mode ("all" or "autosomes").
            autosomes (int): Number of autosomes kept when chrom_mode is "autosomes".
            specific_chrom: Specific chromosomes to keep when chrom_mode is "autosomes".

        Returns:
            bool: True if the variant should be kept, otherwise False.
        """
        if chrom_mode == "all":
            return True
        if chrom_mode != "autosomes":
            raise ValueError("chrom_mode must be 'all' or 'autosomes'")

        prepared = self._prepare_specific_chrom(specific_chrom)
        if prepared is not None:
            allowed_nums, allowed_strs = prepared
            chrom_num = self._parse_chromosome_number(chrom)
            if chrom_num is not None and chrom_num in allowed_nums:
                return True
            chrom_lower = chrom.strip().lower()
            if chrom_lower in allowed_strs:
                return True
            return False

        if autosomes < 1:
            raise ValueError("autosomes must be at least 1")

        chrom_num = self._parse_chromosome_number(chrom)
        return chrom_num is not None and 1 <= chrom_num <= autosomes

    def _chromosome_keep_mask(
        self,
        lines,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
        skip_comments: bool = False,
    ) -> np.ndarray:
        """
        Description:
        Builds the per-variant keep mask from variant metadata lines (.bim/.pvar),
        evaluating the chromosome filter once per distinct chromosome label.

        Args:
            lines: Iterable of variant metadata lines; the first column is the chromosome.
            chrom_mode (str): Chromosome filter mode ("all" or "autosomes").
            autosomes (int): Number of autosomes kept when chrom_mode is "autosomes".
            specific_chrom: Specific chromosomes to keep when chrom_mode is "autosomes".
            skip_comments (bool): If True, ignore lines starting with '#'.

        Returns:
            np.ndarray: Boolean keep mask, one entry per variant.
        """
        decisions: dict[str, bool] = {}
        keep_mask = []
        for line in lines:
            if skip_comments and line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if not parts:
                continue
            chrom = parts[0]
            keep = decisions.get(chrom)
            if keep is None:
                keep = self._keep_chromosome(chrom, chrom_mode, autosomes, specific_chrom)
                decisions[chrom] = keep
            keep_mask.append(keep)
        return np.array(keep_mask, dtype=bool)

    def _log_chromosome_filter(
        self,
        skipped: int,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
    ) -> None:
        """
        Description:
        Logs a warning when variants are skipped by the chromosome filter.

        Args:
            skipped (int): Number of skipped variants.
            chrom_mode (str): Chromosome filter mode ("all" or "autosomes").
            autosomes (int): Number of autosomes kept when chrom_mode is "autosomes".
            specific_chrom: Specific chromosomes filter list.

        Returns:
            None
        """
        if skipped <= 0:
            return
        if chrom_mode == "autosomes":
            norm = self._normalize_specific_chrom(specific_chrom)
            if norm is not None:
                log.warning(
                    f"        Warning: Skipped {skipped} SNPs outside specific chromosomes {norm}."
                )
            else:
                log.warning(
                    f"        Warning: Skipped {skipped} SNPs outside autosomes 1..{autosomes}."
                )
        else:
            log.warning(f"        Warning: Skipped {skipped} SNPs excluded by chromosome filter.")

    def _get_base_path(self, file: str) -> str:
        """
        Description:
        Determines the base path by stripping known genotype extensions.

        Args:
            file (str): Input genotype file path.

        Returns:
            str: Base path without a known genotype extension.
        """
        file_str = str(file)
        for ext in self._known_extensions(self._GENOTYPE_EXTENSIONS):
            if file_str.endswith(ext):
                return file_str[:-len(ext)]
        return str(Path(file).with_suffix(''))

    def _check_bed_header(self, readable_bed_file: Path, bed_file: Path) -> None:
        """
        Description:
        Checks the 3-byte PLINK 1 BED header: the magic bytes 0x6c 0x1b and the
        SNP-major mode byte 0x01. Raises ValueError for anything else, including
        individual-major files (mode byte 0x00), which this reader cannot decode.

        Args:
            readable_bed_file (Path): Uncompressed BED file to read the header from.
            bed_file (Path): BED file as given by the user, used in error messages.

        Returns:
            None
        """
        with open(readable_bed_file, "rb") as bed:
            header = bed.read(3)
        if len(header) < 3 or header[:2] != self._BED_MAGIC:
            msg = (
                f"{bed_file} is not a PLINK 1 BED file: it does not start with the magic bytes 0x6c 0x1b."
            )
        elif header[2] == self._BED_INDIVIDUAL_MAJOR:
            msg = (
                f"{bed_file} is in individual-major mode, which is not supported. "
                "Convert it to SNP-major with: plink --bfile <prefix> --make-bed --out <new_prefix>"
            )
        elif header[2] != self._BED_SNP_MAJOR:
            msg = f"{bed_file} has an unknown BED mode byte 0x{header[2]:02x} (expected 0x01, SNP-major)."
        else:
            return
        log.error(f"    Error: {msg}")
        raise ValueError(msg)

    def _read_bed(
        self,
        file: str,
        packed: bool | str,
        chunk_size: int,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
    ) -> "tuple[torch.Tensor | np.ndarray, int, int]":
        """
        Description:
        Internal reader for PLINK BED files. Handles both regular (uint8) and
        packed (2-bit) formats for GPU acceleration.

        Args:
            file (str): Path to the BED file (without extension or with .bed).
            packed (bool): True returns a packed torch.Tensor; "cpu" returns a packed NumPy array. Defaults to False.

        Returns:
            tuple[torch.Tensor | np.ndarray, int, int]: (genotype matrix, N individuals, M SNPs)
        """
        log.info("    Input format is BED.")

        base_path = self._get_base_path(file)
        fam_file = self._resolve_existing(base_path, [".fam"])
        bed_file = self._resolve_existing(base_path, [".bed"], requested_file=file)
        bim_file = self._resolve_existing(base_path, [".bim"])
        if fam_file is None or bed_file is None or bim_file is None:
            missing = [ext for ext, f in [(".fam", fam_file), (".bed", bed_file), (".bim", bim_file)] if f is None]
            log.error(f"    Error: Required BED files missing for {base_path}: {', '.join(missing)}")
            raise FileNotFoundError(f"Required BED files missing for {base_path}: {', '.join(missing)}")

        with self._open_text(fam_file) as fam:
            N = sum(1 for _ in fam)
        N_bytes = ceil(N / 4)

        with self._open_text(bim_file) as bim:
            keep_mask = self._chromosome_keep_mask(bim, chrom_mode, autosomes, specific_chrom)
        keep_all = bool(keep_mask.all())

        with self._materialize_binary(bed_file) as readable_bed_file:
            from .utils import cap_cpu_chunk_size

            self._check_bed_header(readable_bed_file, bed_file)

            M_total = len(keep_mask)
            file_size = readable_bed_file.stat().st_size
            expected_size = 3 + M_total * N_bytes
            if file_size != expected_size:
                msg = (
                    f"BED file size does not match the .fam/.bim files: {bed_file} holds {file_size} bytes uncompressed, "
                    f"but {N} samples and {M_total} variants need {expected_size} bytes."
                )
                log.error(f"    Error: {msg}")
                raise ValueError(msg)

            M = int(keep_mask.sum())
            skipped = M_total - M
            self._log_chromosome_filter(skipped, chrom_mode, autosomes, specific_chrom)

            if M == 0:
                if not packed:
                    return np.empty((0, N), dtype=np.uint8), N, 0
                if packed == "cpu":
                    return np.empty((0, N), dtype=np.uint8), N, 0
                torch = require_torch()
                return torch.empty((0, N), dtype=torch.uint8), N, 0

            M_bytes = (M + 3) // 4
            out_bytes = (M_bytes if packed else M) * N
            req_chunk = max(4, ((max(chunk_size, 4096) + 3) // 4) * 4)
            row_chunk = cap_cpu_chunk_size(req_chunk, max(1, N_bytes * 2), reserve_bytes=out_bytes)
            row_chunk = max(4, (row_chunk // 4) * 4)
            row_chunk = min(row_chunk, max(4, ((M_total + 3) // 4) * 4))

            if packed:
                log.info("        Reading BED in packed 2-bit format for computation.")
                if packed == "cpu":
                    G = np.empty((M_bytes, N), dtype=np.uint8)
                    g_base_ptr = G.ctypes.data
                else:
                    torch = require_torch()
                    G = torch.empty((M_bytes, N), dtype=torch.uint8)
                    g_base_ptr = G.data_ptr()
            else:
                G = np.empty((M, N), dtype=np.uint8)

            raw_buf = bytearray(row_chunk * N_bytes)
            raw_view = memoryview(raw_buf)
            raw_np = np.frombuffer(raw_buf, dtype=np.uint8)
            stage = None if (keep_all or not packed) else np.empty((row_chunk, N_bytes), dtype=np.uint8)
            stage_filled = 0
            out_snp = 0

            with open(readable_bed_file, "rb") as bed:
                bed.seek(3)
                pos = 0
                while pos < M_total:
                    n_rows = min(row_chunk, M_total - pos)
                    n_bytes = n_rows * N_bytes
                    offset = 0
                    while offset < n_bytes:
                        n_read = bed.readinto(raw_view[offset:n_bytes])
                        if not n_read:
                            raise EOFError(
                                f"Unexpected EOF reading BED file: expected {n_bytes} bytes, got {offset}."
                            )
                        offset += n_read

                    if keep_all:
                        if packed:
                            read_bed_packed(
                                raw_np.ctypes.data,
                                g_base_ptr + (pos // 4) * N,
                                n_rows,
                                N_bytes,
                                N,
                                (n_rows + 3) // 4,
                            )
                        else:
                            chunk_2d = raw_np[:n_bytes].reshape(n_rows, N_bytes)
                            read_bed(chunk_2d, G[pos : pos + n_rows])
                    else:
                        sub_mask = keep_mask[pos : pos + n_rows]
                        if np.any(sub_mask):
                            kept_2d = np.ascontiguousarray(
                                raw_np[:n_bytes].reshape(n_rows, N_bytes)[sub_mask]
                            )
                            if packed:
                                k_off = 0
                                k_len = kept_2d.shape[0]
                                while k_off < k_len:
                                    take = min(row_chunk - stage_filled, k_len - k_off)
                                    stage[stage_filled : stage_filled + take] = kept_2d[k_off : k_off + take]
                                    stage_filled += take
                                    k_off += take
                                    if stage_filled == row_chunk:
                                        read_bed_packed(
                                            stage.ctypes.data,
                                            g_base_ptr + (out_snp // 4) * N,
                                            row_chunk,
                                            N_bytes,
                                            N,
                                            row_chunk // 4,
                                        )
                                        out_snp += row_chunk
                                        stage_filled = 0
                            else:
                                n_kept = kept_2d.shape[0]
                                read_bed(kept_2d, G[out_snp : out_snp + n_kept])
                                out_snp += n_kept
                    pos += n_rows

                if packed and not keep_all and stage_filled > 0:
                    read_bed_packed(
                        stage.ctypes.data,
                        g_base_ptr + (out_snp // 4) * N,
                        stage_filled,
                        N_bytes,
                        N,
                        (stage_filled + 3) // 4,
                    )

            del stage, raw_np, raw_view, raw_buf
            return G, N, M

    def _read_vcf(
        self,
        file: str,
        packed: bool | str,
        chunk_size: int,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
    ) -> "tuple[torch.Tensor | np.ndarray, int, int]":
        """
        Description:
        Internal reader for VCF files using Cython-based parser.
        Handles both regular (uint8) and packed (2-bit) formats for GPU acceleration.

        Args:
            file (str): Path to the VCF file.
            packed (bool): True returns a packed torch.Tensor; "cpu" returns a packed NumPy array. Defaults to False.
            chunk_size (int): Size of chunks to read for VCF files. Defaults to 4096.

        Returns:
            tuple[torch.Tensor | np.ndarray, int, int]: (genotype matrix, N individuals, M SNPs)
        """
        log.info("    Input format is VCF.")

        base_path = self._get_base_path(file)
        vcf_file = self._resolve_existing(base_path, [".vcf"], requested_file=file)
        if vcf_file is None:
            log.error(f"    Error: VCF file not found for {base_path}")
            raise FileNotFoundError(f"VCF file not found for {base_path}")

        norm_spec = self._normalize_specific_chrom(specific_chrom)

        try:
            if not packed:
                G, N, M = read_vcf_file(
                    str(vcf_file),
                    chunk_size=chunk_size,
                    chrom_mode=chrom_mode,
                    autosomes=autosomes,
                    specific_chrom=norm_spec,
                )
                return np.ascontiguousarray(G), N, M
            else:
                log.info("        Reading VCF in packed 2-bit format for computation.")
                G_packed_np, N, M = read_vcf_file_packed(
                    str(vcf_file),
                    chunk_size=chunk_size,
                    chrom_mode=chrom_mode,
                    autosomes=autosomes,
                    specific_chrom=norm_spec,
                )
                if packed == "cpu":
                    return G_packed_np, N, M
                torch = require_torch()
                G_packed = torch.from_numpy(G_packed_np)
                return G_packed, N, M
        except ValueError as err:
            log.error(
                f"    Error: {err}\n"
                "    Please check if your chromosome filter (--chrom_mode, --specific_chrom, --autosomes) "
                "excluded all variants, or if the input dataset has no variants."
            )
            raise

    def _read_pgen(
        self,
        file: str,
        packed: bool | str,
        chunk_size: int,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
    ) -> "tuple[torch.Tensor | np.ndarray, int, int]":
        """
        Description:
        Internal reader for PLINK PGEN files.

        Args:
            file (str): Path to the PGEN file (without extension or with .pgen).
            packed (bool): True returns a packed torch.Tensor; "cpu" returns a packed NumPy array. Defaults to False.

        Returns:
            tuple[torch.Tensor | np.ndarray, int, int]: (genotype matrix, N individuals, M SNPs)
        """
        log.info("    Input format is PGEN.")

        base_path = self._get_base_path(file)
        pgen_file = self._resolve_existing(base_path, [".pgen"], requested_file=file)
        var_file = self._resolve_existing(base_path, [".pvar", ".bim"])
        if pgen_file is None:
            log.error(f"    Error: PGEN file not found for {base_path}")
            raise FileNotFoundError(f"PGEN file not found for {base_path}")
        if var_file is None:
            log.error(f"    Error: Variant file (.pvar or .bim) not found for {base_path}")
            raise FileNotFoundError(f"Variant file (.pvar or .bim) not found for {base_path}")

        with self._open_text(var_file) as vf:
            keep_mask = self._chromosome_keep_mask(
                vf, chrom_mode, autosomes, specific_chrom, skip_comments=True
            )

        with self._materialize_binary(pgen_file) as readable_pgen_file:
            if packed:
                log.info("        Reading PGEN in packed 2-bit format for computation.")
                if np.all(keep_mask):
                    G_packed, N, M = read_pgen_file_packed(
                        str(readable_pgen_file),
                        chunk_size,
                        chrom_mode,
                        autosomes,
                        orig_filepath=str(pgen_file),
                    )
                else:
                    # Packed rows hold 4 SNPs each, so filter before packing.
                    G_np, N, _ = read_pgen_file(
                        str(readable_pgen_file),
                        chunk_size,
                        chrom_mode,
                        autosomes,
                        orig_filepath=str(pgen_file),
                    )
                    G_np = np.ascontiguousarray(G_np[keep_mask])
                    M = G_np.shape[0]
                    G_packed = np.zeros(((M + 3) // 4, N), dtype=np.uint8)
                    if M > 0:
                        pack_genotypes(G_np.ctypes.data, G_packed.ctypes.data, M, N, G_packed.shape[0])
                    del G_np
                if M == 0:
                    log.error(
                        "    Error: No variants found in dataset matching chromosome filters.\n"
                        "    Please check if your chromosome filter (--chrom_mode, --specific_chrom, --autosomes) "
                        "excluded all variants, or if the input dataset has no variants."
                    )
                    raise ValueError("No variants found in dataset matching chromosome filters.")
                if packed == "cpu":
                    return G_packed, N, M
                torch = require_torch()
                return torch.from_numpy(G_packed), N, M

            G_np, N, M = read_pgen_file(
                str(readable_pgen_file),
                chunk_size,
                chrom_mode,
                autosomes,
                orig_filepath=str(pgen_file),
            )
            if not np.all(keep_mask):
                G_np = G_np[keep_mask]
                M = G_np.shape[0]
            if M == 0:
                log.error(
                    "    Error: No variants found in dataset matching chromosome filters.\n"
                    "    Please check if your chromosome filter (--chrom_mode, --specific_chrom, --autosomes) "
                    "excluded all variants, or if the input dataset has no variants."
                )
                raise ValueError("No variants found in dataset matching chromosome filters.")
            return G_np, N, M

    def _read_bcf(
        self,
        file: str,
        packed: bool | str,
        chunk_size: int,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
    ) -> "tuple[torch.Tensor | np.ndarray, int, int]":
        """
        Description:
        Internal reader for BCF files using Cython-based parser.
        Handles both regular (uint8) and packed (2-bit) formats for GPU acceleration.

        Args:
            file (str): Path to the BCF file.
            packed (bool): True returns a packed torch.Tensor; "cpu" returns a packed NumPy array. Defaults to False.
            chunk_size (int): Size of chunks to read.
            chrom_mode (str): Chromosome filter mode ("all" or "autosomes").
            autosomes (int): Number of autosomes kept when chrom_mode is "autosomes".
            specific_chrom (list): Specific chromosomes filter list.

        Returns:
            tuple[torch.Tensor | np.ndarray, int, int]: (genotype matrix, N individuals, M SNPs)
        """
        log.info("    Input format is BCF.")

        base_path = self._get_base_path(file)
        bcf_file = self._resolve_existing(base_path, [".bcf"], requested_file=file)
        if bcf_file is None:
            log.error(f"    Error: BCF file not found for {base_path}")
            raise FileNotFoundError(f"BCF file not found for {base_path}")

        norm_spec = self._normalize_specific_chrom(specific_chrom)
        with self._materialize_binary(bcf_file) as readable_bcf:
            bcf_bytes = self._read_bgzf_or_gzip(readable_bcf)

        try:
            if not packed:
                G, N, M = read_bcf_file(
                    bcf_bytes,
                    chrom_mode=chrom_mode,
                    autosomes=autosomes,
                    specific_chrom=norm_spec,
                )
                return np.ascontiguousarray(G), N, M
            else:
                log.info("        Reading BCF in packed 2-bit format for computation.")
                G_packed_np, N, M = read_bcf_file_packed(
                    bcf_bytes,
                    chrom_mode=chrom_mode,
                    autosomes=autosomes,
                    specific_chrom=norm_spec,
                )
                if packed == "cpu":
                    return G_packed_np, N, M
                torch = require_torch()
                G_packed = torch.from_numpy(G_packed_np)
                return G_packed, N, M
        except ValueError as err:
            log.error(
                f"    Error: {err}\n"
                "    Please check if your chromosome filter (--chrom_mode, --specific_chrom, --autosomes) "
                "excluded all variants, or if the input dataset has no variants."
            )
            raise

    def _check_files_exist(self, file: str, extensions: list[str], match_any: bool = False):
        """
        Description:
        Check if required files exist.

        Args:
            file (str): Path to the genotype file.
            extensions (list[str]): List of extensions to check for.
            match_any (bool): If True, check if any of the extensions exist. Defaults to False.

        Returns:
            None
        """
        base_path = self._get_base_path(file)

        if match_any:
            if self._resolve_existing(base_path, extensions, requested_file=file) is None:
                log.error(f"    Error: Could not find any of these files: {extensions} for {base_path}")
                raise FileNotFoundError(f"Could not find any of these files: {extensions} for {base_path}")
        else:
            missing = [
                base_path + ext
                for ext in extensions
                if self._resolve_existing(base_path, [ext], requested_file=file) is None
            ]
            if missing:
                log.error(f"    Error: Required files missing: {', '.join(missing)}")
                raise FileNotFoundError(f"Required files missing: {', '.join(missing)}")

    def read_data(
        self,
        file: str,
        packed: bool | str,
        chunk_size: int,
        chrom_mode: str,
        autosomes: int,
        specific_chrom: list | tuple | str | int | set | None = None,
    ) -> "tuple[torch.Tensor | np.ndarray, int, int]":
        """
        Description:
        Public wrapper to read genotype data from various formats (BED, VCF).
        Automatically detects format based on file extension.

        Args:
            file (str): Path to the genotype file.
            packed (bool): True returns a packed torch.Tensor; "cpu" returns a packed NumPy array (BED, PGEN, VCF). Defaults to False.
            chunk_size (int): Size of chunks to read for VCF files. Defaults to 4096.
            chrom_mode (str): "all" to keep all chromosomes or "autosomes" to keep 1..autosomes.
            autosomes (int): Number of autosomes when chrom_mode is "autosomes".
            specific_chrom: List of specific chromosomes to analyze when chrom_mode is "autosomes".

        Returns:
            tuple[torch.Tensor | np.ndarray, int, int]: (genotype matrix, N individuals, M SNPs)
        """
        file_path = Path(file)
        file_extensions = file_path.suffixes

        if not file_extensions:
            for ext in ('.bed', '.pgen', '.vcf', '.bcf', '.vcf.gz'):
                cand = Path(str(file) + ext)
                if cand.exists():
                    file = str(cand)
                    file_path = cand
                    file_extensions = file_path.suffixes
                    break

        start = time.time()

        if chrom_mode not in {"all", "autosomes"}:
            raise ValueError("chrom_mode must be 'all' or 'autosomes'")

        norm_spec = self._normalize_specific_chrom(specific_chrom)
        if chrom_mode == "autosomes" and norm_spec is None:
            if autosomes < 1:
                raise ValueError("autosomes must be at least 1")

        if '.bed' in file_extensions:
            self._check_files_exist(file, ['.bed', '.fam', '.bim'])
            G, N, M = self._read_bed(
                file, packed, chunk_size, chrom_mode, autosomes, specific_chrom=specific_chrom
            )
        elif '.vcf' in file_extensions:
            self._check_files_exist(file, ['.vcf'], match_any=True)
            G, N, M = self._read_vcf(
                file, packed, chunk_size, chrom_mode, autosomes, specific_chrom=specific_chrom
            )
        elif '.pgen' in file_extensions:
            self._check_files_exist(file, ['.pgen', '.psam'])
            self._check_files_exist(file, ['.pvar', '.bim'], match_any=True)
            G, N, M = self._read_pgen(
                file, packed, chunk_size, chrom_mode, autosomes, specific_chrom=specific_chrom
            )
        elif '.bcf' in file_extensions:
            self._check_files_exist(file, ['.bcf'], match_any=True)
            G, N, M = self._read_bcf(
                file, packed, chunk_size, chrom_mode, autosomes, specific_chrom=specific_chrom
            )
        else:
            log.error(f"    Invalid format for '{file}'. Unrecognized file format. Make sure file ends with .bed, .pgen, .vcf or .bcf .")
            raise ValueError(f"Invalid format for '{file}'. Unrecognized file format. Make sure file ends with .bed, .pgen, .vcf or .bcf.")

        if not packed:
            mean_val = get_mean_unpacked(G) if M > 0 else 0.0
            if mean_val >= 0.5:
                log.info("    Flipping genotype encoding (unpacked).")
                flip_unpacked(G)
        else:
            M_bytes = G.shape[0]
            pointer = G.ctypes.data if isinstance(G, np.ndarray) else G.data_ptr()
            mean_val = get_mean_packed(pointer, M, N, M_bytes) if M > 0 else 0.0
            if mean_val >= 0.5:
                log.info("    Flipping genotype encoding (packed).")
                flip_packed(pointer, M, N, M_bytes)

        end = time.time()
        log.info(f"        Total time for reading={end - start:.3f}s")

        if M == 0:
            log.error(
                "    Error: Genotype data contains 0 SNPs after filtering.\n"
                "    Please check if your chromosome filter (--chrom_mode, --specific_chrom, --autosomes) "
                "excluded all variants, or if the input dataset has no variants."
            )
            raise ValueError("Genotype data contains 0 SNPs after filtering.")
        if N == 0:
            log.error(
                "    Error: Genotype data contains 0 samples.\n"
                "    Please check if the input dataset is empty or corrupted."
            )
            raise ValueError("Genotype data contains 0 samples.")

        return G, N, M
