from __future__ import annotations

import ctypes
import logging
import os
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .compat import is_torch_available, is_torch_loaded, require_torch
from .snp_reader import SNPReader

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

MIN_GPU_CHUNK_SIZE = 2
MIN_CPU_CHUNK_SIZE = 2

_THREAD_ENV_VARS = (
    "MKL_NUM_THREADS",
    "MKL_MAX_THREADS",
    "OMP_NUM_THREADS",
    "OMP_MAX_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_MAX_THREADS",
)
_THREAD_LIB_MARKERS = ("openblas", "libgomp", "libomp", "libiomp", "mkl_rt", "mkl_core", "vcomp")
_THREAD_SYMBOLS = (
    "omp_set_num_threads",
    "openblas_set_num_threads",
    "scipy_openblas_set_num_threads64_",
    "mkl_set_num_threads",
    "MKL_Set_Num_Threads",
)


def set_cpu_threads(n_threads: int) -> None:
    """
    Description:
    Limits the CPU threads used by OpenMP and BLAS. The environment variables
    are set for libraries that have not started yet, and the same limit is
    applied to the copies already loaded: importing this package loads them
    before ``-t`` or ``threads`` is known, and they ignore the variables after that.

    Args:
        n_threads (int): Number of threads. Must be at least 1.

    Returns:
        None
    """
    n_threads = int(n_threads)
    if n_threads < 1:
        raise ValueError("n_threads must be at least 1")
    for var in _THREAD_ENV_VARS:
        os.environ[var] = str(n_threads)
    for path in _loaded_thread_libraries():
        _limit_loaded_library(path, n_threads)
    if sys.platform != "win32":
        _limit_loaded_library(None, n_threads)
    numexpr = sys.modules.get("numexpr")
    if numexpr is not None:
        numexpr.set_num_threads(n_threads)
    if is_torch_loaded():
        require_torch().set_num_threads(n_threads)


def _loaded_thread_libraries() -> list[str]:
    """Paths of loaded BLAS and OpenMP libraries."""
    paths: list[str] = []
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/maps") as fh:
                text = fh.read()
        except OSError:
            text = ""
        for line in text.splitlines():
            parts = line.split()
            if parts and ".so" in parts[-1]:
                paths.append(parts[-1])
    elif sys.platform == "darwin":
        try:
            dyld = ctypes.CDLL("/usr/lib/system/libdyld.dylib")
            dyld._dyld_image_count.restype = ctypes.c_uint32
            dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
            dyld._dyld_get_image_name.restype = ctypes.c_char_p
            for i in range(dyld._dyld_image_count()):
                name = dyld._dyld_get_image_name(i)
                if name:
                    paths.append(name.decode())
        except OSError:
            pass
    elif sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel32.GetModuleHandleW.restype = ctypes.c_void_p
            kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
            kernel32.GetModuleFileNameW.restype = ctypes.c_uint32
            cands = [
                "vcomp140.dll",
                "vcomp.dll",
                "libomp.dll",
                "libgomp-1.dll",
                "libiomp5md.dll",
                "openblas.dll",
                "libopenblas.dll",
                "mkl_rt.dll",
                "mkl_rt.2.dll",
            ]
            np_libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
            if np_libs.is_dir():
                cands.extend(p.name for p in np_libs.glob("*.dll"))
            for cand in cands:
                h = kernel32.GetModuleHandleW(cand)
                if h:
                    buf = ctypes.create_unicode_buffer(1024)
                    if kernel32.GetModuleFileNameW(h, buf, 1024):
                        paths.append(buf.value)
                    else:
                        paths.append(cand)
        except Exception:
            pass
    found: list[str] = []
    seen: set[str] = set()
    for path in paths:
        low = path.lower()
        if path not in seen and any(marker in low for marker in _THREAD_LIB_MARKERS):
            seen.add(path)
            found.append(path)
    return found


def _limit_loaded_library(path: str | None, n_threads: int) -> None:
    """Calls the thread-limit symbols exported by one already loaded library."""
    if path is None and sys.platform == "win32":
        return
    try:
        lib = ctypes.CDLL(path) if path else ctypes.CDLL(None)
    except (OSError, TypeError, ValueError):
        return
    for name in _THREAD_SYMBOLS:
        try:
            fn = getattr(lib, name)
        except AttributeError:
            continue
        fn.argtypes = [ctypes.c_int]
        fn.restype = None
        fn(n_threads)
    try:
        dynamic = lib.omp_set_dynamic
    except AttributeError:
        return
    dynamic.argtypes = [ctypes.c_int]
    dynamic.restype = None
    dynamic(0)


def clear_device_cache(device_obj: Any = None) -> None:
    """Clear device memory cache for CUDA or MPS."""
    if is_torch_available():
        torch = require_torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass


def is_gpu_oom(exc: BaseException) -> bool:
    """
    Description:
    Returns True for CUDA/MPS out-of-memory exceptions raised by PyTorch or device kernels.

    Args:
        exc (BaseException): Exception to check.

    Returns:
        bool: True if the exception is a GPU out-of-memory error.
    """
    message = str(exc).lower()
    if is_torch_available():
        torch = require_torch()
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    return any(
        phrase in message
        for phrase in (
            "cuda out of memory",
            "cuda error: out of memory",
            "mps backend out of memory",
            "mps out of memory",
            "metal out of memory",
            "out of memory on mps",
            "out of memory on gpu",
            "out of memory",
        )
    )


def is_cuda_oom(exc: BaseException) -> bool:
    """
    Description:
    Backward-compatible alias for GPU out-of-memory detection.

    Args:
        exc (BaseException): Exception to check.

    Returns:
        bool: True if the exception is a GPU out-of-memory error.
    """
    return is_gpu_oom(exc)


def reduce_gpu_chunk_or_raise(chunk_size: int, exc: BaseException, context: str) -> int:
    """
    Description:
    Halves GPU chunk size after an OOM and clears CUDA/MPS allocator caches.

    Args:
        chunk_size (int): Current GPU chunk size.
        exc (BaseException): Out-of-memory exception.
        context (str): Description of the operation for logging.

    Returns:
        int: Halved chunk size.
    """
    if chunk_size <= MIN_GPU_CHUNK_SIZE:
        raise exc

    new_chunk_size = max(chunk_size // 2, MIN_GPU_CHUNK_SIZE)
    exc.__traceback__ = None
    import gc
    gc.collect()
    clear_device_cache()

    log.warning(f"    GPU out of memory while {context}: retrying with chunk_size={new_chunk_size}.")
    return new_chunk_size


_SUPPORTS_MPS_LINALG = None


def supports_mps_linalg() -> bool:
    """
    Description:
    Returns True if the current PyTorch installation supports native
    linear algebra operations (eigh, pinv, svd) on MPS (PyTorch >= 2.14).
    The probe is evaluated once on a tiny 2x2 test tensor and cached.

    Returns:
        bool: True if MPS linear algebra operations are supported.
    """
    global _SUPPORTS_MPS_LINALG
    if os.environ.get("ADAMIXTURE_FORCE_OLD_MPS") == "1":
        return False
    if _SUPPORTS_MPS_LINALG is not None:
        return _SUPPORTS_MPS_LINALG

    if not is_torch_available():
        _SUPPORTS_MPS_LINALG = False
        return False

    torch = require_torch()
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        _SUPPORTS_MPS_LINALG = False
        return False

    try:
        dummy = torch.eye(2, device="mps", dtype=torch.float32)
        torch.linalg.eigh(dummy)
        torch.linalg.pinv(dummy)
        _SUPPORTS_MPS_LINALG = True
    except (NotImplementedError, RuntimeError):
        _SUPPORTS_MPS_LINALG = False

    return _SUPPORTS_MPS_LINALG


def is_cpu_memory_error(exc: BaseException) -> bool:
    """
    Description:
    Returns True for CPU allocation failures raised by NumPy, PyTorch, or Cython.

    Args:
        exc (BaseException): Exception to check.

    Returns:
        bool: True if the exception is a CPU memory error.
    """
    message = str(exc).lower()
    return isinstance(exc, MemoryError) or any(
        phrase in message
        for phrase in (
            "unable to allocate",
            "cannot allocate memory",
            "out of memory",
            "bad allocation",
            "std::bad_alloc",
            "defaultcpuallocator",
        )
    )


def reduce_cpu_chunk_or_raise(chunk_size: int, exc: BaseException, context: str) -> int:
    """
    Description:
    Halves CPU chunk size after an allocation failure.

    Args:
        chunk_size (int): Current CPU chunk size.
        exc (BaseException): Memory exception.
        context (str): Description of the operation for logging.

    Returns:
        int: Halved chunk size.
    """
    if chunk_size <= MIN_CPU_CHUNK_SIZE:
        raise exc

    new_chunk_size = max(chunk_size // 2, MIN_CPU_CHUNK_SIZE)
    exc.__traceback__ = None
    log.warning(f"    CPU out of memory: retrying with chunk_size={new_chunk_size}.")
    return new_chunk_size


def _read_int_file(path: str) -> int | None:
    """Read a positive integer from a procfs/cgroup control file."""
    try:
        text = Path(path).read_text().strip()
        if not text or text == "max":
            return None
        return int(text)
    except (OSError, ValueError):
        return None


def _current_process_rss_bytes() -> int:
    """Best-effort current resident set size in bytes."""
    if sys.platform.startswith("linux"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            fields = Path("/proc/self/statm").read_text().split()
            if len(fields) >= 2:
                return int(fields[1]) * page_size
        except (OSError, ValueError):
            pass
    return 0


def get_available_cpu_memory_bytes() -> int:
    """
    Estimate currently available host/container RAM in bytes.
    Respects ADAMIXTURE_MAX_CPU_MEM_MB when set, SLURM/cgroup limits on Linux,
    and OS available memory APIs on Linux, macOS, and Windows.
    """
    env_mb = os.environ.get("ADAMIXTURE_MAX_CPU_MEM_MB")
    if env_mb:
        try:
            val = float(env_mb)
            if val > 0.0:
                return max(1, int(val * 1024 * 1024))
        except ValueError:
            pass

    limits: list[int] = []

    if sys.platform.startswith("linux"):
        rss = _current_process_rss_bytes()
        slurm_node = os.environ.get("SLURM_MEM_PER_NODE")
        if slurm_node:
            try:
                mb = int(slurm_node)
                if mb > 0:
                    limits.append(max(1, mb * 1024 * 1024 - rss))
            except ValueError:
                pass
        else:
            slurm_cpu = os.environ.get("SLURM_MEM_PER_CPU")
            slurm_cpus = os.environ.get("SLURM_CPUS_ON_NODE") or os.environ.get("SLURM_NTASKS")
            if slurm_cpu and slurm_cpus:
                try:
                    mb = int(slurm_cpu) * int(slurm_cpus)
                    if mb > 0:
                        limits.append(max(1, mb * 1024 * 1024 - rss))
                except ValueError:
                    pass

        cg2_max = _read_int_file("/sys/fs/cgroup/memory.max")
        cg2_cur = _read_int_file("/sys/fs/cgroup/memory.current")
        if cg2_max is not None and cg2_cur is not None:
            limits.append(max(1, cg2_max - cg2_cur))
        else:
            cg1_max = _read_int_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
            cg1_cur = _read_int_file("/sys/fs/cgroup/memory/memory.usage_in_bytes")
            if cg1_max is not None and cg1_cur is not None and cg1_max < (1 << 60):
                limits.append(max(1, cg1_max - cg1_cur))

        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        limits.append(max(1, kb * 1024))
                        break
        except (OSError, ValueError, IndexError):
            pass

    elif sys.platform == "darwin":
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_ram = os.sysconf("SC_PHYS_PAGES") * page_size
            try:
                libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                host = libc.mach_host_self()
                buf = (ctypes.c_uint32 * 64)()
                cnt = ctypes.c_uint32(62)
                rc = libc.host_statistics64(
                    ctypes.c_uint32(host),
                    ctypes.c_int(4),  # HOST_VM_INFO64
                    ctypes.byref(buf),
                    ctypes.byref(cnt),
                )
                if rc == 0:
                    free_c, inactive_c, wire_c = buf[0], buf[2], buf[3]
                    spec_c, comp_c = buf[23], buf[32]
                    reclaimable = (free_c + inactive_c + spec_c) * page_size
                    nonwired = phys_ram - (wire_c + comp_c) * page_size
                    limits.append(max(1, min(phys_ram, max(reclaimable, nonwired))))
                else:
                    limits.append(max(1, int(0.8 * phys_ram)))
            except Exception:
                limits.append(max(1, int(0.8 * phys_ram)))
        except (OSError, ValueError):
            pass

    elif sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                limits.append(max(1, int(stat.ullAvailPhys)))
        except Exception:
            pass

    return min(limits) if limits else 8 * (1024 ** 3)


def cap_cpu_chunk_size(
    chunk_size: int,
    bytes_per_row: int,
    reserve_bytes: int = 0,
    fraction: float = 0.5,
) -> int:
    """
    Cap a CPU row-chunk size so temporary working buffers fit within a safe
    fraction of currently available RAM after accounting for ``reserve_bytes``.
    """
    chunk_size = int(chunk_size)
    if chunk_size <= MIN_CPU_CHUNK_SIZE or bytes_per_row <= 0:
        return max(1, chunk_size)

    avail = get_available_cpu_memory_bytes()
    budget = max(0, int(avail * fraction) - max(0, int(reserve_bytes)))
    if chunk_size * bytes_per_row > budget:
        capped = max(MIN_CPU_CHUNK_SIZE, budget // bytes_per_row)
        if capped < chunk_size:
            log.info(f"    Capping CPU chunk_size from {chunk_size} to {capped} to fit available RAM.")
            return int(capped)
    return chunk_size


def set_cuda_arch_list_if_needed(device: "torch.device | Any") -> None:
    """
    Description:
    Sets TORCH_CUDA_ARCH_LIST from the active CUDA device to avoid compiling
    extensions for every visible GPU architecture.

    Args:
        device (torch.device): Target computation device.

    Returns:
        None
    """
    import os
    torch = require_torch()
    device = device.torch_device if hasattr(device, "torch_device") else device

    if "TORCH_CUDA_ARCH_LIST" in os.environ or device.type != "cuda":
        return

    device_index = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device_index)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def ensure_packed(G: np.ndarray, M: int) -> np.ndarray:
    """Convert a legacy M-row uint8 matrix once; reuse packed arrays as-is."""
    if G.shape[0] == M and M > 1:
        from .utils_c import pack_genotypes
        G = np.ascontiguousarray(G, dtype=np.uint8)
        packed = np.zeros(((M + 3) // 4, G.shape[1]), dtype=np.uint8)
        pack_genotypes(G.ctypes.data, packed.ctypes.data, M, G.shape[1], packed.shape[0])
        return packed
    return G


def read_data(tr_file: str | Path | np.ndarray, packed: bool | str = "cpu", chunk_size: int = 4096,
              chrom_mode: str = "autosomes", autosomes: int = 22,
              specific_chrom: list | tuple | str | int | set | None = None,
              verbose: bool = True, plink: bool = True,
              n_indiv: int | None = None,
              n_loci: int | None = None) -> "tuple[torch.Tensor | np.ndarray, int, int]":
    """
    Description:
    Reads SNP data from a file (BED, VCF, raw binary from tidypopgen) or directly from
    an in-memory NumPy array and returns the genotype matrix and dimensions.

    Args:
        tr_file (str | Path | np.ndarray): Path to the SNP data file or in-memory array (M x N).
        packed (bool): True returns a packed torch.Tensor; "cpu" returns a packed NumPy array.
        chunk_size (int): Size of chunks to read for VCF files.
        chrom_mode (str): "all" to keep all chromosomes or "autosomes" to keep 1..autosomes.
        autosomes (int): Number of autosomes when chrom_mode is "autosomes".
        specific_chrom: List of specific chromosomes to analyze when chrom_mode is "autosomes".
        verbose (bool): If True, log the number of samples and SNPs.
        plink (bool): If True, read standard formats (BED/VCF/PGEN). If False, read raw
                      uint8 binary genotype dump from tidypopgen using n_indiv and n_loci.
        n_indiv (int | None): Number of individuals (required when plink=False).
        n_loci (int | None): Number of SNPs/loci (required when plink=False).

    Returns:
        tuple[torch.Tensor | np.ndarray, int, int]: (genotype matrix, N samples, M SNPs)
    """
    from .utils_c import flip_unpacked, get_mean_unpacked

    # Case 1: In-memory NumPy array
    if isinstance(tr_file, np.ndarray):
        G = np.ascontiguousarray(tr_file, dtype=np.uint8)
        M, N = G.shape[0], G.shape[1]
        G[G >= 3] = 3
        non_missing = np.sum(G != 3, axis=0)
        if np.any(non_missing == 0):
            raise ValueError("Sample(s) with zero information (all genotypes missing)!")
        if not packed or packed == "cpu":
            mean_val = get_mean_unpacked(G) if M > 0 else 0.0
            if mean_val >= 0.5:
                if verbose:
                    log.info("    Flipping genotype encoding (unpacked).")
                flip_unpacked(G)
        if verbose:
            log.info(f"    Data contains {N} samples and {M} SNPs.")
        if packed == "cpu":
            G = ensure_packed(G, M)
        return G, N, M

    # Case 2: Raw uint8 binary file from tidypopgen (plink=False)
    if not plink:
        if n_indiv is None or n_loci is None:
            raise ValueError("n_indiv and n_loci must be provided when plink=False")
        N = int(n_indiv)
        M = int(n_loci)
        file_path = str(tr_file)
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Genotype binary file '{file_path}' does not exist!")
        G = np.fromfile(file_path, dtype=np.uint8)
        if G.size != M * N:
            raise ValueError(
                f"Binary file size mismatch: expected {M * N} bytes ({M} loci x {N} individuals), "
                f"got {G.size} bytes."
            )
        G = G.reshape(M, N)
        G = np.ascontiguousarray(G, dtype=np.uint8)
        G[G >= 3] = 3
        non_missing = np.sum(G != 3, axis=0)
        if np.any(non_missing == 0):
            raise ValueError("Sample(s) with zero information (all genotypes missing)!")
        if not packed or packed == "cpu":
            mean_val = get_mean_unpacked(G) if M > 0 else 0.0
            if mean_val >= 0.5:
                if verbose:
                    log.info("    Flipping genotype encoding (unpacked).")
                flip_unpacked(G)
        if verbose:
            log.info(f"    Data contains {N} samples and {M} SNPs.")
        if packed == "cpu":
            G = ensure_packed(G, M)
        return G, N, M

    # Case 3: Standard file formats (PLINK BED, VCF, PGEN, BCF)
    current_chunk_size = chunk_size
    while True:
        try:
            if current_chunk_size != chunk_size:
                log.warning(f"    Retrying data read with chunk_size={current_chunk_size}.")
            snp_reader = SNPReader()
            G, N, M = snp_reader.read_data(
                str(tr_file),
                packed=packed,
                chunk_size=current_chunk_size,
                chrom_mode=chrom_mode,
                autosomes=autosomes,
                specific_chrom=specific_chrom,
            )
            break
        except (MemoryError, RuntimeError) as exc:
            if not is_cpu_memory_error(exc) or current_chunk_size <= MIN_CPU_CHUNK_SIZE:
                raise
            current_chunk_size = reduce_cpu_chunk_or_raise(
                current_chunk_size, exc, "reading genotype data"
            )
    if verbose:
        log.info(f"    Data contains {N} samples and {M} SNPs.")

    return G, N, M

def get_tuning_params(device: Any) -> int:
    """
    Description:
    Returns optimal CUDA kernel parameters (threads_per_block) based on the device properties.

    Args:
        device (Any): The target computation device.

    Returns:
        int: Number of threads per block for CUDA operations.
    """
    dev_type = getattr(device, "type", str(device)).lower()
    if dev_type == "cpu":
        return 1
    elif dev_type == "cuda":
        torch = require_torch()
        dev_index = getattr(device, "index", None)
        major = torch.cuda.get_device_properties(dev_index).major
        if major >= 8:  # Ampere or newer
            return 512
        elif major >= 7:  # Volta / Turing
            return 256
        else:
            return 128
    elif dev_type == "mps":
        return 64
    else:
        return 128


def get_dtype(device: Any) -> Any:
    """
    Description:
    Returns the recommended floating point precision for the given device.
    MPS does not support float64, so float32 is returned. For other devices,
    float64 is preferred for precision.

    Args:
        device (Any): Target computation device.

    Returns:
        torch.dtype | type: Recommended dtype (float32 or float64).
    """
    dev_type = getattr(device, "type", str(device)).lower()
    if dev_type == "cpu":
        return np.float64
    torch = require_torch()
    if dev_type == "mps":
        return torch.float32
    return torch.float64


def clumppling_replicate_warning() -> str:
    """
    Description:
    Warning printed by adamixture-plot when a filemap repeats a K. Repeats of an
    SVD initialization land in the same solution, and mixing them with random
    initializations over-weights that solution, so clumppling does not explore
    ancestry modes.

    Returns:
        str: Warning text, already indented for the run log.
    """
    return (
        "    Warning: if these replicates were started with SVD (--init svd, the default), "
        "they repeat the same solution. Aligning those Q matrices with clumppling does not "
        "explore ancestry modes. Use --init random for those replicates, and do not "
        "mix SVD and random runs in the same alignment."
    )


def _as_matrix_f64(arr: np.ndarray) -> np.ndarray:
    mat = np.ascontiguousarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    elif mat.ndim != 2:
        raise ValueError(f"Expected 1D or 2D matrix, got shape {mat.shape}")
    return mat


def write_outputs(Q: np.ndarray, run_name: str, K: int, out_path: str | Path, P: np.ndarray = None) -> None:
    """
    Description:
    Saves the inferred ancestry proportions (Q) and optionally the allele frequencies (P).

    Args:
        Q (np.ndarray): Q matrix to be saved.
        run_name (str): Identifier for the run, used in file naming.
        K (int): Number of populations, included in the file name.
        out_path (str | Path): Directory where the output files should be saved.
        P (np.ndarray, optional): P matrix to be saved.

    Returns:
        None
    """
    from .utils_c import tools

    out_path = Path(out_path)
    tools.save_matrix_f6(_as_matrix_f64(Q), str(out_path / f"{run_name}.{K}.Q"))
    if P is not None:
        tools.save_matrix_f6(_as_matrix_f64(P), str(out_path / f"{run_name}.{K}.P"))
        log.info("    Q and P matrices saved.")
    else:
        log.info("    Q matrix saved.")


def set_seed(seed: int) -> None:
    """
    Description:
    Sets the random seed for NumPy, Python's random, and PyTorch (CPU and CUDA).

    Args:
        seed (int): The seed value to use.

    Returns:
        None
    """
    np.random.seed(seed)
    random.seed(seed)
    if is_torch_available():
        torch = require_torch()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def get_free_gpu_memory(device: Any) -> float:
    """
    Description:
    Calculates the currently available free GPU memory for tensor allocation.

    Args:
        device (Any): The target GPU device.

    Returns:
        float: Free memory in megabytes (MB).
    """
    torch = require_torch()
    dev_target = device.torch_device if hasattr(device, "torch_device") else device
    dev_target = torch.device(dev_target)
    torch.cuda.synchronize(dev_target)
    free_cuda, _ = torch.cuda.mem_get_info(dev_target)
    allocated = torch.cuda.memory_allocated(dev_target)
    reserved = torch.cuda.memory_reserved(dev_target)
    free_for_tensors = free_cuda + (reserved - allocated)
    return round(free_for_tensors/(1024 ** 2), 2)


# Bounded float64 temporaries of the GPU ZAL-QN Gram / step slices
# (mirrors ZAL_SLICE_BYTES in adamixture/model/br_qn_gpu.py).
ZAL_SLICE_BYTES = 48 << 20
# Upper bound of the tiled cuBLAS scratch used by the generic fused grad/Hess path
# (fused_kernel.cu: ~64-130 MB for any K).
GEMM_SCRATCH_BYTES = 160 << 20


def zal_history_bytes(dim: int, q_hist: int) -> int:
    """Float32 U/V history (dim x q each) plus the bounded float64 slice temporaries."""
    return 2 * dim * q_hist * 4 + ZAL_SLICE_BYTES


# Largest K of the specialized P grad/Hess kernel (FK_MAX_K_P in fused_kernel.cu; the Q kernel's
# limit, FK_MAX_K_Q, is higher), so larger K run at least one pass on the cuBLAS path.
FUSED_SPECIALIZED_MAX_K = 19


def gemm_scratch_bytes(K: int) -> int:
    """Scratch VRAM of the generic cuBLAS grad/Hess path (0 when both passes use specialized kernels)."""
    return GEMM_SCRATCH_BYTES if K > FUSED_SPECIALIZED_MAX_K else 0


def manage_gpu_memory(
    G: Any,
    device: Any,
    M: int,
    N: int,
    K: int,
    chunk_size: int,
    algorithm: str,
    q_hist: int = 3,
    include_initialization: bool = True,
) -> Any:
    """
    Description:
    Determines if the genotype matrix fits in GPU memory and moves it if possible.
    Otherwise, leaves it on the CPU for streaming. The estimate accounts for the
    selected optimizer because Adam-EM and SQP + ZAL-QN have different peak buffers.

    Args:
        G (Any): Packed or unpacked genotype matrix.
        device (Any): Target computation device.
        M (int): Number of SNPs.
        N (int): Number of individuals.
        K (int): Number of ancestral populations.
        chunk_size (int): Expected batch size for computations.
        algorithm (str): Optimizer name ("adamem", "brqn", or "sqpjump").
        q_hist (int): ZAL-QN history depth used by "brqn".
        include_initialization (bool): Whether to include SVD/ALS initialization buffers.

    Returns:
        Any: Genotype tensor on the selected device.
    """
    dev_type = getattr(device, "type", str(device)).lower()
    if dev_type == 'cpu':
        return G

    torch = require_torch()

    if dev_type == 'mps':
        # Always keep on CPU if MPS, but convert to torch tensor if it's numpy
        if isinstance(G, np.ndarray):
            return torch.from_numpy(G)
        return G

    if dev_type != 'cuda':
        return G

    if isinstance(G, np.ndarray):
        G = torch.from_numpy(G)

    memory_GPU = get_free_gpu_memory(device)

    bytes_per_float32 = 4
    bytes_per_float64 = 8

    L = max(K + 10, 20)

    # SVD Matrices (approx peak)
    # proj_basis (float32), accum_mat (float32), orth_matrix (float32)
    svd_total = (M * L * bytes_per_float32) + (2 * N * L * bytes_per_float32)

    # ALS peak memory (mostly float64)
    # P, Z, P_free, B_target_P, x_batch => ~5 matrices of (M x K) in float64
    # Q, Q0, V, I_q, B_target_Q => ~5 matrices of (N x K) in float64
    als_total = (5 * M * K * bytes_per_float64) + (5 * N * K * bytes_per_float64)

    dim = (M + N) * K
    chunk_rows = min(chunk_size, M)
    chunk_uint8 = chunk_rows * N
    # The fused packed-genotype kernels read the 2-bit matrix directly: no unpacked
    # float chunks or (chunk x N) float64 temporaries are allocated.
    fused = fused_enabled(G, K) and is_packed_genotype_tensor(G, M)

    if fused:
        if algorithm == 'adamem':
            # P/Q, Adam moments, EM targets, A/B/T accumulators, best P/Q, counts.
            optimizer_total = (8 * M * K + 8 * N * K + N) * bytes_per_float64
        elif algorithm == 'brqn':
            hessian_total = ((M + N) * K * K + (M + N) * K) * bytes_per_float64
            qn_history_total = zal_history_bytes(dim, q_hist)
            parameter_total = 9 * dim * bytes_per_float64
            # SQP outputs and the float32 copies of Q read by the kernels.
            optimizer_total = (hessian_total + qn_history_total + parameter_total
                               + 2 * dim * bytes_per_float64 + 4 * N * K * bytes_per_float32
                               + gemm_scratch_bytes(K))
        elif algorithm == 'sqpjump':
            hessian_total = ((M + N) * K * K + (M + N) * K) * bytes_per_float64
            # 5 flat iterates + 2 * depth (default 1) secant columns + SQP outputs + float32 Q copies
            parameter_total = 7 * dim * bytes_per_float64
            optimizer_total = (hessian_total + parameter_total
                               + 2 * dim * bytes_per_float64 + 4 * N * K * bytes_per_float32
                               + gemm_scratch_bytes(K))
        else:
            raise ValueError(f"Unknown algorithm for GPU memory estimate: {algorithm}")
    elif algorithm == 'adamem':
        # Adam-EM peak memory (float64 on CUDA):
        # current P/Q, optimizer moments, EM accumulation buffers, best P/Q,
        # plus the large per-chunk EM/log-likelihood temporaries.
        optimizer_total = (
            (8 * M * K * bytes_per_float64)
            + (7 * N * K * bytes_per_float64)
            + (1 * N * bytes_per_float64)
            + (6 * chunk_rows * N * bytes_per_float64)
            + chunk_uint8
        )
    elif algorithm in ('brqn', 'sqpjump'):
        # SQP + ZAL-QN peak memory (float64 on CUDA):
        # Hessian/gradient buffers, QN history, current/next/best parameter
        # vectors, and chunk temporaries from the P/Q SQP updates.
        hessian_total = ((M + N) * K * K + (M + N) * K) * bytes_per_float64
        qn_history_total = zal_history_bytes(dim, q_hist)
        parameter_total = 9 * dim * bytes_per_float64
        q_update_chunk_total = (
            (7 * chunk_rows * N + 2 * N * K * K + 2 * N * K + chunk_rows * K)
            * bytes_per_float64
        ) + chunk_uint8
        p_update_chunk_total = (
            (5 * chunk_rows * N + chunk_rows * K * K + chunk_rows * K)
            * bytes_per_float64
        ) + chunk_uint8
        optimizer_total = (
            hessian_total
            + qn_history_total
            + parameter_total
            + max(q_update_chunk_total, p_update_chunk_total)
        )
    else:
        raise ValueError(f"Unknown algorithm for GPU memory estimate: {algorithm}")

    if include_initialization:
        peak_memory = max(svd_total, als_total, optimizer_total)
    else:
        peak_memory = optimizer_total
    peak_memory_MB = peak_memory / (1024 ** 2)

    memory_data_MB = (G.numel() * G.element_size()) / (1024 ** 2)

    # Base chunk unpacking memory is already accounted for in svd/adam formulas but adding base unpack buffer:
    memory_chunk_MB = 0.0 if fused else chunk_size * N * bytes_per_float32 / (1024 ** 2)

    # Total required with some buffer
    total_required_MB = memory_data_MB + peak_memory_MB + memory_chunk_MB

    dev_target = device.torch_device if hasattr(device, "torch_device") else device
    if memory_GPU * 0.95 - total_required_MB > 0:
        log.info("    Moving genotype matrix to GPU...")
        G = G.to(dev_target)
    else:
        log.info("    Genotype matrix too large for GPU, keeping on CPU...")

    return G

def load_extensions(device: Any) -> None:
    """
    Description:
    Dynamically compiles and loads CUDA extensions using Ninja.

    Args:
        device (Any): The computation device. Triggered only if 'cuda'.

    Returns:
        None
    """
    dev_type = getattr(device, "type", str(device)).lower()
    if dev_type != "cuda":
        return

    import os
    torch = require_torch()

    set_cuda_arch_list_if_needed(device)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    cuda_dir = os.path.join(current_dir, "utils_c", "cuda")

    extensions = [
        "pack2bit",
        "bvls_kernel",
        "sqp_kernel",
    ]

    missing = [ext for ext in extensions if not os.path.exists(os.path.join(cuda_dir, f"{ext}.cu"))]
    if missing:
        log.error(f"CUDA source files not found: {', '.join(missing)}")
        return

    log.info("    Loading CUDA extensions...")

    dev_index = getattr(device, "index", None)
    device_index = dev_index if dev_index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device_index)
    arch_tag = f"sm{major}{minor}"

    cuda_flags = ["-O3", "--use_fast_math"]
    cpp_flags = ["-O3"]

    # (name, source, extra_cuda_cflags, optional)
    specs = [(f"{ext}_{arch_tag}", os.path.join(cuda_dir, f"{ext}.cu"), cuda_flags, False)
             for ext in extensions]
    # Fused packed-genotype kernels (float32 compute, float64 reductions). Built
    # without --use_fast_math so logf keeps full float32 accuracy for the
    # log-likelihood. Optional: callers fall back to the PyTorch path if absent.
    fused_src = os.path.join(cuda_dir, "fused_kernel.cu")
    want_fused = os.path.exists(fused_src) and os.environ.get("ADAMIXTURE_FUSED", "1") != "0"
    if want_fused:
        specs.append((f"fused_kernel_{arch_tag}", fused_src, ["-O3"], True))

    global _FUSED_AVAILABLE
    for name, src, cflags, optional in specs:
        try:
            _load_extension_cached(name, src, cflags, cpp_flags)
            if optional:
                _FUSED_AVAILABLE = True
        except Exception as exc:
            if not optional:
                raise
            log.warning(f"    Fused CUDA kernels unavailable ({exc}); using PyTorch path.")  # pragma: no cover
            _FUSED_AVAILABLE = False


_LOADED_EXTENSIONS: set = set()


def _extension_build_dir(name: str) -> str:
    """Build directory torch.utils.cpp_extension uses for ``name`` (same rules)."""
    import os
    import sys
    torch = require_torch()
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if root is None:
        cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        cu_str = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda.replace('.', '')}"
        py = f"py{sys.version_info.major}{sys.version_info.minor}{getattr(sys, 'abiflags', '')}"
        root = os.path.join(os.path.realpath(os.path.join(cache, "torch_extensions")), f"{py}_{cu_str}")
    return os.path.join(root, name)


def _extension_stamp(src: str, cuda_flags: list, cpp_flags: list) -> str:
    import hashlib
    torch = require_torch()
    h = hashlib.sha1()
    with open(src, "rb") as fh:
        h.update(fh.read())
    h.update(repr((cuda_flags, cpp_flags, torch.__version__, torch.version.cuda)).encode())
    return h.hexdigest()


def _load_extension_cached(name: str, src: str, cuda_flags: list, cpp_flags: list) -> None:
    """
    Description:
    Loads one JIT CUDA extension. When the library built by a previous run is
    still current (stamp of source contents, flags and torch version matches) it
    is loaded directly with ``torch.ops.load_library``. That skips importing
    ``torch.utils.cpp_extension`` (which probes PATH for ROCm/CUDA at import;
    ~1 s on WSL where PATH includes Windows mounts) and running ninja. Otherwise
    it falls back to ``torch.utils.cpp_extension.load`` and refreshes the stamp.
    """
    import os
    torch = require_torch()
    if name in _LOADED_EXTENSIONS:
        return
    stamp = _extension_stamp(src, cuda_flags, cpp_flags)
    build_dir = _extension_build_dir(name)
    so_path = os.path.join(build_dir, f"{name}.so")
    stamp_path = os.path.join(build_dir, "adamixture.stamp")
    try:
        with open(stamp_path) as fh:
            cached = fh.read().strip()
    except OSError:
        cached = None
    if cached == stamp and os.path.exists(so_path):
        try:
            torch.ops.load_library(so_path)
            _LOADED_EXTENSIONS.add(name)
            return
        except Exception:  # stale or incompatible library: rebuild below
            pass

    from torch.utils.cpp_extension import load
    load(name=name, sources=[src], verbose=False,
         extra_cuda_cflags=cuda_flags, extra_cflags=cpp_flags)
    _LOADED_EXTENSIONS.add(name)
    try:
        if os.path.exists(so_path):
            with open(stamp_path, "w") as fh:
                fh.write(stamp)
    except OSError:
        pass


_FUSED_AVAILABLE = False


def fused_enabled(G: Any, K: int) -> bool:
    """
    Description:
    True when the fused packed-genotype CUDA kernels can be used: the extension
    loaded, G is a 2-bit packed uint8 tensor (on CUDA, or on CPU for streaming)
    and K >= 1. Set ADAMIXTURE_FUSED=0 to disable.

    Args:
        G (Any): Genotype tensor.
        K (int): Number of ancestral populations.

    Returns:
        bool: Whether the fused kernels apply.
    """
    if not _FUSED_AVAILABLE or K < 1:
        return False
    if os.environ.get("ADAMIXTURE_FUSED", "1") == "0":
        return False
    torch = require_torch()
    return isinstance(G, torch.Tensor) and G.dtype == torch.uint8 and G.ndim == 2


def is_packed_genotype_tensor(G: Any, M: int) -> bool:
    """
    Description:
    Returns True when G is a 2-bit packed genotype matrix with ceil(M / 4) rows.

    Args:
        G (Any): Genotype tensor to check.
        M (int): Total number of SNPs.

    Returns:
        bool: True if tensor is 2-bit packed.
    """
    if not is_torch_available():
        return False
    torch = require_torch()
    return isinstance(G, torch.Tensor) and G.ndim == 2 and G.size(0) != M


def get_unpacker(device: Any, threads_per_block: int) -> Callable:
    """
    Description:
    Returns a specialized function for unpacking genotype chunks based on the device.
    CUDA inputs are expected to be packed 2-bit matrices.

    Args:
        device (Any): Target computation device.
        threads_per_block (int): Threads per block for CUDA operations.

    Returns:
        Callable: A function with signature (G, start_idx, actual_chunk_size, M) -> tensor/array.
    """
    dev_type = getattr(device, "type", str(device)).lower()
    if dev_type == 'cpu':
        return lambda G, start_idx, actual_chunk_size, M: G[start_idx:start_idx + actual_chunk_size]

    if dev_type == 'mps':
        from .utils_c import metal

        def unpack_mps(G: Any, start_idx: int, actual_chunk_size: int, M: int) -> Any:
            dev_target = device.torch_device if hasattr(device, "torch_device") else device
            if is_packed_genotype_tensor(G, M):
                byte_start = start_idx // 4
                byte_end = (start_idx + actual_chunk_size + 3) // 4
                G_sub = G[byte_start:byte_end, :].to(dev_target, non_blocking=True)
                return metal.unpack2bit_gpu_chunk_uint8_mps(
                    G_sub, start_idx, actual_chunk_size, M, byte_start
                )
            return G[start_idx:start_idx + actual_chunk_size, :].to(dev_target, non_blocking=True)
        return unpack_mps

    torch = require_torch()

    def unpack_cuda(G: Any, start_idx: int, actual_chunk_size: int, M: int) -> Any:
        dev_target = device.torch_device if hasattr(device, "torch_device") else device
        if G.device.type == 'cpu':
            byte_start = start_idx // 4
            byte_end = (start_idx + actual_chunk_size + 3) // 4
            G_sub = G[byte_start:byte_end, :].to(dev_target, non_blocking=True)
            return torch.ops.pack2bit.unpack2bit_gpu_chunk_uint8(G_sub, start_idx, actual_chunk_size, M, byte_start, threads_per_block)
        return torch.ops.pack2bit.unpack2bit_gpu_chunk_uint8(G, start_idx, actual_chunk_size, M, 0, threads_per_block)

    return unpack_cuda


def loglikelihood_cpu_chunked(
    G: Any,
    P: Any,
    Q: Any,
    M: int,
    batch_size: int,
) -> float:
    """
    Description:
    Computes log-likelihood on CPU in float64 for unpacked or 2-bit packed genotypes.

    Args:
        G (Any): Genotype matrix.
        P (Any): Allele-frequency matrix.
        Q (Any): Ancestry-proportion matrix.
        M (int): Number of SNPs.
        batch_size (int): Batch size parameter.

    Returns:
        float: Computed log-likelihood.
    """
    from .utils_c import tools

    del batch_size

    is_tensor = False
    if is_torch_available():
        torch = require_torch()
        is_tensor = isinstance(G, torch.Tensor)

    if is_tensor:
        G_cpu_tensor = G.detach().cpu()
        G_cpu = G_cpu_tensor.numpy()
        packed = is_packed_genotype_tensor(G, M)
        G_ptr = G_cpu_tensor.data_ptr() if packed else None
    else:
        G_cpu = G
        packed = G_cpu.shape[0] != M
        G_ptr = G_cpu.ctypes.data if packed else None

    P_raw = P.detach().cpu().numpy() if hasattr(P, "cpu") else P
    Q_raw = Q.detach().cpu().numpy() if hasattr(Q, "cpu") else Q
    P_cpu = np.ascontiguousarray(P_raw, dtype=np.float64)
    Q_cpu = np.ascontiguousarray(Q_raw, dtype=np.float64)

    if packed:
        return tools.loglikelihood_packed(G_ptr, M, Q_cpu.shape[0], P_cpu, Q_cpu)
    return tools.loglikelihood(np.ascontiguousarray(G_cpu), P_cpu, Q_cpu)


def get_logl_calculator(device: Any) -> Callable:
    """
    Description:
    Returns the optimal log-likelihood calculation function for the given device.
    Handles the high-precision requirements of log-likelihood by falling back to CPU for MPS.

    Args:
        device (Any): Target computation device.

    Returns:
        Callable: A function with signature (G, P, Q, M, N, batch_size, threads_per_block) -> float.
    """
    dev_type = getattr(device, "type", str(device)).lower()
    if dev_type == 'cpu':
        def logl_cpu(G: Any, P: Any, Q: Any, M: int, N: int, batch_size: int, threads_per_block: int) -> float:
            del N, threads_per_block
            return loglikelihood_cpu_chunked(G, P, Q, M, batch_size)
        return logl_cpu

    if dev_type == 'mps':
        def logl_mps(G: Any, P: Any, Q: Any, M: int, N: int, batch_size: int, threads_per_block: int) -> float:
            del N, threads_per_block
            return loglikelihood_cpu_chunked(G, P, Q, M, batch_size)
        return logl_mps

    from ..model.em_adam_gpu import loglikelihood_gpu
    def logl_gpu_wrapped(G: Any, P: Any, Q: Any, M: int, N: int, batch_size: int, threads_per_block: int) -> float:
        dev_target = device.torch_device if hasattr(device, "torch_device") else device
        return loglikelihood_gpu(G, P, Q, M, N, batch_size, dev_target, threads_per_block)
    return logl_gpu_wrapped


def _calculate_frequencies_cpu_once(G: np.ndarray, M: int, N: int, chunk_size: int) -> np.ndarray:
    """
    Description:
    Calculates allele frequencies on CPU directly from 2-bit packed genotypes.

    Args:
        G (np.ndarray): Genotype matrix.
        M (int): Number of SNPs.
        N (int): Number of samples.
        chunk_size (int): Unused SNP chunk size (retained for API compatibility).

    Returns:
        np.ndarray: Computed 1D allele frequency array.
    """
    from .utils_c import tools

    del chunk_size
    G = ensure_packed(G, M)
    f = np.zeros(M, dtype=np.float32)
    if M > 0 and N > 0:
        tools.alleleFrequency_packed(G, f, M, N)
    return f


def calculate_frequencies_cpu(G: np.ndarray, M: int, N: int, chunk_size: int) -> np.ndarray:
    """
    Description:
    Calculates allele frequencies on CPU, retrying with smaller chunks on memory errors.

    Args:
        G (np.ndarray): Genotype matrix.
        M (int): Number of SNPs.
        N (int): Number of samples.
        chunk_size (int): Initial SNP chunk size.

    Returns:
        np.ndarray: Computed 1D allele frequency array.
    """
    current_chunk_size = chunk_size

    while True:
        try:
            if current_chunk_size != chunk_size:
                log.warning(f"    Retrying frequency calculation with chunk_size={current_chunk_size}.")
            return _calculate_frequencies_cpu_once(G, M, N, current_chunk_size)
        except (MemoryError, RuntimeError) as exc:
            if not is_cpu_memory_error(exc) or current_chunk_size <= MIN_CPU_CHUNK_SIZE:
                raise
            current_chunk_size = reduce_cpu_chunk_or_raise(
                current_chunk_size, exc, "calculating allele frequencies"
            )


def get_centering_unpacker(device: "torch.device | Any", threads_per_block: int) -> Callable[["torch.Tensor", "torch.Tensor", int, int, int], "torch.Tensor"]:
    """
    Description:
    Returns a specialized function for unpacking and centering genotype chunks.
    CUDA inputs are expected to be packed 2-bit matrices.

    Args:
        device (torch.device): Target computation device.
        threads_per_block (int): Threads per block for CUDA operations.

    Returns:
        Callable: A function (G, f, start_idx, actual_chunk_size, M) -> centered_float32_chunk.
    """
    torch = require_torch()
    device_target = device.torch_device if hasattr(device, "torch_device") else device

    if device.type == 'mps':
        from .utils_c import metal

        def unpack_center_mps(G: "torch.Tensor", f: "torch.Tensor", start_idx: int, actual_chunk_size: int, M: int) -> "torch.Tensor":
            """
            Description:
            Slices and centers an unpacked genotype chunk, or unpacks and
            centers a 2-bit packed chunk using Metal.

            Args:
                G (torch.Tensor): Unpacked genotype tensor.
                f (torch.Tensor): Allele-frequency vector.
                start_idx (int): First SNP row in the chunk.
                actual_chunk_size (int): Number of SNP rows to slice.
                M (int): Total number of SNPs.

            Returns:
                torch.Tensor: Centered float32 genotype chunk on MPS.
            """
            if is_packed_genotype_tensor(G, M):
                byte_start = start_idx // 4
                byte_end = (start_idx + actual_chunk_size + 3) // 4
                G_sub = G[byte_start:byte_end, :].to(device_target, non_blocking=True)
                return metal.unpack2bit_gpu_chunk_center_mps(
                    G_sub, f, start_idx, actual_chunk_size, M, byte_start
                )
            G_chunk = G[start_idx:start_idx + actual_chunk_size, :].to(device_target, non_blocking=True)
            f_chunk = f[start_idx:start_idx + actual_chunk_size].unsqueeze(1)
            return G_chunk.float() - 2.0 * f_chunk
        return unpack_center_mps

    def unpack_center_cuda(G: "torch.Tensor", f: "torch.Tensor", start_idx: int, actual_chunk_size: int, M: int) -> "torch.Tensor":
        """
        Description:
        Unpacks and centers a packed 2-bit genotype chunk for CUDA SVD.

        Args:
            G (torch.Tensor): Packed genotype tensor on CPU or CUDA.
            f (torch.Tensor): Allele-frequency vector on CUDA.
            start_idx (int): First SNP row in the unpacked coordinate system.
            actual_chunk_size (int): Number of SNP rows to unpack.
            M (int): Total number of SNPs.

        Returns:
            torch.Tensor: Centered float32 genotype chunk on CUDA.
        """
        dev_target = device.torch_device if hasattr(device, "torch_device") else device
        if G.device.type == 'cpu':
            byte_start = start_idx // 4
            byte_end = (start_idx + actual_chunk_size + 3) // 4
            G_sub = G[byte_start:byte_end, :].to(dev_target, non_blocking=True)
            return torch.ops.pack2bit.unpack2bit_gpu_chunk_center(G_sub, f, start_idx, actual_chunk_size, M, byte_start, threads_per_block)
        return torch.ops.pack2bit.unpack2bit_gpu_chunk_center(G, f, start_idx, actual_chunk_size, M, 0, threads_per_block)

    return unpack_center_cuda

_freq_batch_compiled = None


def _get_freq_batch_compiled() -> Callable[[Any], tuple[Any, Any]]:
    global _freq_batch_compiled
    if _freq_batch_compiled is None:
        torch = require_torch()

        def freq_batch_math(G_chunk: Any) -> tuple[Any, Any]:
            mask = (G_chunk != 3)
            f_batch = (G_chunk.float() * mask.float()).sum(dim=1)
            denom_batch = mask.sum(dim=1, dtype=torch.float32)
            return f_batch, denom_batch

        if hasattr(torch, "compile"):
            try:
                _freq_batch_compiled = torch.compile(freq_batch_math)
            except Exception:
                _freq_batch_compiled = freq_batch_math
        else:
            _freq_batch_compiled = freq_batch_math
    return _freq_batch_compiled


def _calculate_frequencies_gpu_once(G_torch: "torch.Tensor", M: int, chunk_size: int, device_obj: "torch.device | Any", threads_per_block: int) -> "torch.Tensor":
    """
    Description:
    Calculates allele frequencies iteratively using GPU-accelerated chunks.

    Args:
        G_torch (torch.Tensor): Genotype matrix.
        M (int): Number of individuals.
        chunk_size (int): Batch size to process genotypes.
        device_obj (torch.device): GPU computation device.
        threads_per_block (int): CUDA thread scaling factor.

    Returns:
        torch.Tensor: Computed 1D allele frequencies (float32).
    """
    torch = require_torch()
    device_target = device_obj.torch_device if hasattr(device_obj, "torch_device") else device_obj
    f_torch = torch.zeros(M, dtype=torch.float32, device=device_target)
    denom_torch = torch.zeros(M, dtype=torch.float32, device=device_target)

    unpacker = get_unpacker(device_obj, threads_per_block)
    freq_fn = _get_freq_batch_compiled()

    for m in range(0, M, chunk_size):
        actual_chunk_size = min(chunk_size, M - m)
        G_chunk = unpacker(G_torch, m, actual_chunk_size, M)

        f_b, d_b = freq_fn(G_chunk)
        f_torch[m:m+actual_chunk_size] = f_b
        denom_torch[m:m+actual_chunk_size] = d_b

    valid = denom_torch > 0
    f_torch[valid] = f_torch[valid] / (2.0 * denom_torch[valid])
    return f_torch


def calculate_frequencies_gpu(G_torch: "torch.Tensor", M: int, chunk_size: int, device_obj: "torch.device | Any", threads_per_block: int) -> "torch.Tensor":
    """
    Description:
    Calculates allele frequencies on GPU, retrying with smaller chunks on CUDA OOM.

    Args:
        G_torch (torch.Tensor): Genotype tensor.
        M (int): Number of SNPs.
        chunk_size (int): Initial SNP chunk size.
        device_obj (torch.device): GPU computation device.
        threads_per_block (int): Threads per block for CUDA operations.

    Returns:
        torch.Tensor: Computed 1D allele frequency tensor.
    """
    dev_type = getattr(device_obj, "type", str(device_obj)).lower()
    if dev_type == "cuda" and is_packed_genotype_tensor(G_torch, M) and fused_enabled(G_torch, 1):
        # Fused kernel: exact integer counts, no torch.compile warm-up.
        from ..model import fused_gpu
        device_target = device_obj.torch_device if hasattr(device_obj, "torch_device") else device_obj
        return fused_gpu.frequencies(G_torch, M, chunk_size, device_target)

    current_chunk_size = chunk_size

    while True:
        try:
            if current_chunk_size != chunk_size:
                log.warning(f"    Retrying frequency calculation with chunk_size={current_chunk_size}.")
            return _calculate_frequencies_gpu_once(
                G_torch, M, current_chunk_size, device_obj, threads_per_block
            )
        except RuntimeError as exc:
            if not is_gpu_oom(exc) or current_chunk_size <= MIN_GPU_CHUNK_SIZE:
                raise
            current_chunk_size = reduce_gpu_chunk_or_raise(
                current_chunk_size, exc, "calculating allele frequencies"
            )


def lazy_compile(fn: Callable) -> Callable:
    """
    Description:
    Wraps ``fn`` so ``torch.compile`` runs on its first call instead of at import.
    Calling ``torch.compile`` at module import pulls in ``torch._dynamo`` (~0.5 s)
    even on code paths (e.g. the fused CUDA kernels) that never use the compiled
    function.

    Args:
        fn (Callable): Function to compile lazily.

    Returns:
        Callable: Wrapper that compiles ``fn`` on first use.
    """
    import functools

    compiled = None

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal compiled
        if compiled is None:
            torch = require_torch()
            compiled = torch.compile(fn) if hasattr(torch, "compile") else fn
        return compiled(*args, **kwargs)

    return wrapper
