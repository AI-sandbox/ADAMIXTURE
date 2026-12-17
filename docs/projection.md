# Projection Mode

The `adamixture-project` command estimates ancestry proportions for a **new set of samples** using a **pre-trained, fixed allele-frequency matrix P**. P is never updated — only Q is optimized. This is useful for placing new individuals onto an existing ancestry model without re-training.

> [!NOTE]
> The target genotype data must have **exactly the same SNPs** (same order, same number of rows) as were used when training the original P matrix.

```console
$ adamixture-project \
    --data_path new_samples.bed \
    --p_path trained_model/results.8.P \
    --save_dir projection_out/ \
    --name projected
```

> [!NOTE]
> K is inferred automatically from the number of columns in the P matrix — no need to pass `-k`.

## Key arguments

| Argument &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Description |
|---|---|
| `--data_path` | Path to target genotype data (BED, VCF or PGEN). |
| `--p_path` | Path to pre-trained P matrix (M × K, whitespace-delimited). |
| `--save_dir` | Output directory. |
| `--name` | Run name prefix for output files. |
| `--device` | Computation device: `cpu`, `cuda`, or `mps` (default: `cpu`). |
| `--max_iter` | Maximum Newton iterations (default: 15). |
| `--tol` | Convergence tolerance on mean change in Q (default: `1e-4`). |

The output is a single `.Q` file (one row per sample, K columns). All `--plot`, `--labels`, `--labels2`, `--labels3`, and `--colors` flags work identically to the main `adamixture` command.

## Allele orientation

Each column of P gives the frequency of one allele per SNP. Which allele that is depends on the training run: the reader flips a whole genotype matrix when its mean dosage is at least 0.5, so a `.P` file can describe the A1 or the A2 allele from the `.bim`, and the choice can differ between runs. Projection does not rely on the orientation of P. It fits the target against both P and 1 − P and keeps the orientation that explains the genotypes better, so a `.P` in either orientation gives the same Q. The `align_orientation=False` argument of `adamixture.src.projection.optimize_projection_cpu` disables this and uses P exactly as given.

## Missing genotypes

Missing genotypes are left out of the fit: each sample is fitted only on the SNPs it has, as if its missing SNPs were absent from both the data and P. The result is the same as deleting those SNPs, so missing data cost precision but do not bias Q, whichever SNPs are missing. A sample with fewer observed genotypes than K cannot be estimated: its Q is set to 1/K and a warning is logged. When the data contain missing genotypes, this per-sample step runs on the CPU, also with `--device cuda` or `mps`.
