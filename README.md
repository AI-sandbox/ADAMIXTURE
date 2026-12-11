<p align="center">
  <img src="assets/logo.png" alt="ADAMIXTURE logo" width="800">
</p>

<h3 align="center">
  Fast Biobank-Scale Population Genetics Clustering
</h3>

<p align="center">
  <img src="https://img.shields.io/pypi/pyversions/adamixture.svg" alt="Python Version">
  <img src="https://img.shields.io/pypi/v/adamixture" alt="PyPI Version">
  <img src="https://img.shields.io/pypi/l/adamixture" alt="License">
  <img src="https://img.shields.io/pypi/status/adamixture" alt="Status">
  <img src="https://img.shields.io/pypi/dm/adamixture" alt="Downloads">
</p>

---

**ADAMIXTURE** is a fast CPU/GPU implementation of ADMIXTURE for biobank-scale genetic clustering. `.P` and `.Q` outputs remain compatible with ADMIXTURE,
[published in Bioinformatics](https://academic.oup.com/bioinformatics/article/42/Supplement_1/btag236/8726296).

## System requirements

### Hardware & Platform compatibility
ADAMIXTURE runs cross-platform on **Linux**, **macOS**, and **Windows**, supporting CPU computation as well as GPU acceleration on **NVIDIA GPUs** (CUDA) and **Apple Silicon** (MPS).

### Software requirements

We recommend creating a fresh Python 3.10+ virtual environment. For a faster installation experience, we highly recommend using [uv](https://github.com/astral-sh/uv).

> [!IMPORTANT]  
> If you plan to use GPU acceleration, ensure that the CUDA toolkit is correctly loaded (e.g., `module load cuda`) **before** starting the installation. This ensures that the dependencies and internal components are correctly configured for your hardware.

As an example, using `uv` (recommended):
```console
$ uv venv --python 3.10
$ source .venv/bin/activate
$ uv pip install adamixture
```


## Installation Guide

The package can be installed using `pip`:

### Basic Installation (CPU default)
Uses the pre-compiled C/Cython wheel and does not install PyTorch:
```console
$ pip install adamixture
```

### GPU Installation (NVIDIA CUDA / Apple Silicon MPS)
Includes PyTorch and Ninja for hardware-accelerated execution:
```console
$ pip install "adamixture[gpu]"
```

### Bioconda Installation
```console
$ conda install -c conda-forge -c bioconda adamixture
```

The commands above use the binary wheel when one is available for the Python
version and platform. Installing directly from a source checkout (for example,
with `pip install -e .`) requires a local C/Cython build toolchain.


## Running ADAMIXTURE

To train a model, simply invoke the following commands from the root directory of the project. For more info about all the arguments, please run `adamixture --help`. Note that **BED**, **VCF**, **PGEN** and **BCF** are supported.

Supported input files include:

- PLINK BED: `.bed`, `.bed.gz`, `.bed.zst`, with `.bim`/`.fam` sidecars that may also be plain, `.gz` or `.zst`.
- PLINK PGEN: `.pgen` or `.pgen.zst`, with `.pvar`/`.psam` sidecars that may be plain, `.gz` or `.zst`.
- VCF: `.vcf`, `.vcf.gz` and `.vcf.zst`.
- BCF: `.bcf`, `.bcf.gz` and `.bcf.zst`.

As an example, the following ADMIXTURE call

```console
$ ./admixture snps_data.bed 8 -s 42
```

would be equivalent in ADAMIXTURE by running

```console
$ adamixture -k 8 --data_path snps_data.bed --save_dir SAVE_PATH --name snps_data -s 42
```

By default, the following files will be output to the `SAVE_PATH` directory (the `name` parameter will be used to create the full filenames):

- A `.P` file, similar to ADMIXTURE.
- A `.Q` file, similar to ADMIXTURE.
- A `.png` plot file containing the visualization of the inferred ancestry proportions (Q matrix).

Logs are printed to the `stdout` channel by default. If you want to save them to a file, you can use the command `tee` along with a pipe:

```console
$ adamixture -k 8 ... | tee run.log
```

### Running with multi-threading

To run ADAMIXTURE using multiple CPU threads, use the `-t` flag:

```console
$ adamixture -k 8 --data_path data.bed --save_dir out/ --name test -t 8
```

### Running with GPU acceleration

To leverage GPU acceleration (highly recommended for large datasets), use the `--device` flag:

- **NVIDIA GPU (CUDA)**:
  ```console
  $ adamixture -k 8 --data_path data.bed --save_dir out/ --name test --device gpu
  ```
- **macOS Apple Silicon (MPS)**:
  ```console
  $ adamixture -k 8 --data_path data.bed --save_dir out/ --name test --device mps
  ```

> [!TIP]
> **GPU Acceleration**: Using GPUs greatly speeds up processing and is highly recommended for large datasets. You can specify the hardware to use with the `--device` parameter:
> - For NVIDIA GPUs, use `--device gpu` (requires CUDA).
> - For macOS users with Apple Silicon (M1/M2/M3/M4/M5), use `--device mps` to enable Metal Performance Shaders (MPS) acceleration. 
> - Note that biobank-scale datasets are best handled on dedicated CUDA-capable GPUs due to high RAM requirements. 

For a step-by-step guide on how to run a complete analysis workflow, see the [1000 Genomes Tutorial](tutorials/1000_genomes.ipynb).

### Inference (Docker)

Alternatively to installing ADAMIXTURE locally, you can run CPU inference directly from a Docker container:

1) Pull the multi-architecture Docker image from GitHub Container Registry (`linux/amd64` and `linux/arm64`):
```console
$ docker pull ghcr.io/ai-sandbox/adamixture:main
```

2) Mount your local data folder to `/data` and run `adamixture` (or any ADAMIXTURE CLI such as `adamixture-project`, `adamixture-supervised`, `adamixture-plot`, `adamixture-eval`, `adamixture-stability`):
```console
$ docker run --rm -v /local/data/folder:/data ghcr.io/ai-sandbox/adamixture:main \
    adamixture -k 8 --data_path /data/snps_data.bed --save_dir /data/out --name snps_data -t 8
```

Where `-v` mounts `/local/data/folder` into `/data` inside the container (on Linux, you can pass `-u $(id -u):$(id -g)` so output files retain your user ownership). Note that the current Docker image supports CPU execution only.

## Multi-K Sweep

Instead of running ADAMIXTURE for a single K, you can automatically sweep over a range of K values using `--min_k` and `--max_k`. The data is loaded once, and each K is trained sequentially. `K=1` is the no-structure null model and is a valid start for a sweep or a CV baseline:

```console
$ adamixture --min_k 1 --max_k 10 --data_path snps_data.bed --save_dir SAVE_PATH --name snps_sweep
```

## Cross-validation

Use `--cv` to estimate the optimal K by masking a fraction of genotype entries and measuring prediction error. → [Full documentation](docs/cross_validation.md)

```console
$ adamixture -k 8 --cv --data_path data.bed --save_dir out/ --name test
```

## Plotting

By default, ADAMIXTURE automatically generates a `png` plot at `300` DPI without needing any additional flags. Following the method of [**Clumppling**](https://github.com/PopGenClustering/Clumppling), it automatically aligns clusters across runs and K values. → [Full documentation](docs/plotting.md)

Plots can include hierarchical population labels if you provide the arguments (`--labels`, `--labels2`, `--labels3`).

If you want to customize the format and resolution (e.g., to generate a PDF), use `--plot` (or `--plot_single` for individual per-K plots in multi-K sweeps):

- **Single K runs** (`-k`): Use `--plot`.
  ```console
  $ adamixture -k 8 --data_path data.bed --save_dir out/ --name test --plot pdf 300
  ```

- **Multi-K sweeps** (`--min_k` and `--max_k`): Use `--plot` to configure the combined sweep plot (or `--plot_single` for individual plots per K).
  ```console
  $ adamixture --min_k 2 --max_k 10 --data_path data.bed --save_dir out/ --name test --plot pdf 300
  ```

## Projection Mode

Estimate ancestry proportions for new samples using a pre-trained, fixed P matrix (Q-only optimisation). K is detected automatically from P. → [Full documentation](docs/projection.md)

```console
$ adamixture-project \
    --data_path new_samples.bed \
    --p_path trained_model/results.8.P \
    --save_dir projection_out/ \
    --name projected
```

## Supervised Mode

Anchor the model with known population labels for a subset of samples while estimating Q freely for unlabeled ones. Labels use the same format as `--labels` (population name or `-`). → [Full documentation](docs/supervised.md)

```console
$ adamixture-supervised \
    --data_path all_samples.bed \
    --labels labels.txt \
    --save_dir supervised_out/ \
    --name supervised_run
```

K is the number of distinct population names in the labels file, so `-k` is not passed.

## Other options

All hyperparameters and flags can be explored with:

```console
$ adamixture --help
```

The help groups the options by purpose (required arguments, number of populations, general, input filtering, optimization, initialization and plotting).

Key arguments:

| Argument &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default | Description |
|---|---|---|
| `--algorithm` | `brqn` | Solver: SQP + ZAL quasi-Newton (`brqn`), SQP + adaptive slow-mode jumps (`sqpjump`; faster on large GPU inputs, about even with `brqn` on CPU; the MPS path is untested) or Adam-EM (`adamem`). |
| `--init` | `svd` | Initialization: SVD+ALS (`svd`) or random EM priming (`random`). |
| `--tol` | `0.1` | BR-QN convergence tolerance on the log-likelihood change. Adam-EM uses `--tol_adam` (default `0.1`). |
| `--max_iter` | `10000` | Maximum solver iterations (BR-QN or Adam-EM). |
| `--patience` | `3` | Iterations without log-likelihood improvement before stopping. |
| `-t` | `1` | Number of CPU threads. |
| `-s` | `42` | Random seed. |
| `--device` | `cpu` | Device to use: `cpu`, `gpu`, or `mps`. |
| `--chunk_size` | `8192` | Number of SNPs in chunk operations. |
| `--n_inits` | `1` | Number of independent initializations (keeps run with best log-likelihood). Because the likelihood is highly multimodal, `1` (default) allows exploring different modes across independent runs with different seeds; if you only want the optimal solution, use `--n_inits > 1`. |
| `--als_starts` | `3` | ALS starts on the same SVD (keeps the one with the best log-likelihood). |
| `--chrom_mode` | `all` | Chromosome filter: `all` keeps every chromosome; `autosomes` keeps autosomes `1 to --autosomes`. |
| `--autosomes` | `22` | Number of autosomes kept when `--chrom_mode autosomes` (equivalent to `--specific_chrom 1 2 ... 22`). |
| `--specific_chrom` | `None` | List of specific chromosomes to analyze when `--chrom_mode autosomes` (overrides `--autosomes`). |
| `--no_freqs` | `False` | Do not save the `.P` allele-frequency matrix. |

## Memory requirements

For one default BR-QN fit, let **N** = individuals, **M** = SNPs, **K** = populations,
and **C** = `min(--chunk_size, M)` (default chunk size: 8192). Rough working-memory
estimates in **bytes** are:

| Device | Approximate memory |
|---|---|
| CPU RAM (x86\_64 AVX2) | `N*M/4 + 8*N*K² + 96*K*(M+N)` |
| CPU RAM (non-AVX2 / ARM) | `N*M/4 + max(4*C*N, 8*N*K² + 96*K*(M+N))` |
| CUDA GPU VRAM (`K <= 16`) | `8*(M+3*N)*K² + 160*K*(M+N)` *(+ `N*M/4` when GPU-resident)* |
| CUDA GPU VRAM (`K > 16`) | `8*(M+3*N)*K² + 160*K*(M+N) + 64*C*N` |

Divide by `2^30` for GiB and allow additional memory for runtime overhead, CV and
multi-K results. With fused packed-genotype kernels (default on x86\_64 AVX2 and on
CUDA for `K <= 16`), genotypes are never unpacked into float chunks—eliminating the
previous `64*C*N` GPU and `4*C*N` CPU SVD buffers. For GPU runs, packed genotypes
occupy `N*M/4` bytes in VRAM when GPU-resident (or in host RAM when streamed).
Apple MPS uses shared memory and mostly FP32 work buffers, so the CUDA estimate
does not directly apply.

## Algorithm note

The ADAMIXTURE [paper](https://doi.org/10.1093/bioinformatics/btag236) introduced Adam-EM as an adaptive first-order optimizer for admixture inference. The package still includes this solver via `--algorithm adamem`.

In the current implementation, the default is `--algorithm brqn`. Empirical benchmarking showed that block relaxation with ZAL quasi-Newton acceleration, when paired with our improved SVD+ALS initialization, reaches high-quality solutions in fewer iterations and better wall-clock time. For that reason, BR-QN is the default solver, while Adam-EM remains available for experimentation and reproducibility. Adam-EM tuning parameters are documented in [Troubleshooting and Tips](docs/troubleshooting.md).

`--algorithm sqpjump` runs the same SQP block sweeps as BR-QN but replaces the quasi-Newton step with an adaptive jump along the slow mode of the iteration. It estimates the per-sweep contraction rate rho from two successive increments and skips the remaining geometric tail rho / (1 - rho). The step multiplier adapts across iterations, Adam-style: it grows after gains and halves after misses. Most iterations need one log-likelihood evaluation instead of BR-QN's two to five. On GPU it is faster than BR-QN on large inputs (`3 <= K <= 16`) and reaches comparable or slightly higher log-likelihoods; at `K = 2`, over-specified `K`, or on CPU it is roughly even with BR-QN.


## Troubleshooting and Tips

Common issues and platform notes:
- **macOS**: Install `libomp` via Homebrew (`brew install libomp`) before compiling.
- **Windows**: Pre-compiled wheels are provided on PyPI (`pip install adamixture`). If compiling from source (`pip install -e .`), install [Build Tools for Visual Studio](https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022) with **Desktop development with C++**.
- **CUDA**: Set `CUDA_HOME` or install `nvcc` via Conda (`conda install -c nvidia nvcc`).
- **Adam-EM options**: only relevant with `--algorithm adamem`, so they are hidden from `--help`; list them with `adamixture --help-adam` (or `adamixture-supervised --help-adam`).

→ [Full documentation](docs/troubleshooting.md)

## License

This project is licensed under the BSD 3-Clause License - see the [LICENSE](LICENSE) file for details.

## Cite

When using this software, please cite the following paper:

```bibtex
@article{saurina2026adamixture,
  title={ADAMIXTURE: adaptive first-order optimization for biobank-scale genetic clustering},
  author={Saurina-i-Ricos, Joan and Mas Montserrat, Daniel and Ioannidis, Alexander G.},
  journal={Bioinformatics},
  volume={42},
  number={Supplement\_1},
  pages={btag236},
  year={2026},
  doi={10.1093/bioinformatics/btag236},
  url={https://doi.org/10.1093/bioinformatics/btag236}
}
```
