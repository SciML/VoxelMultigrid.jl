# Benchmarks

The solver of this package against [AlgebraicMultigrid.jl](https://github.com/JuliaLinearAlgebra/AlgebraicMultigrid.jl)
as the preconditioner of the same conjugate gradients, and against the sparse Cholesky factorization of CHOLMOD
(SparseArrays). The script is
`benchmark/run.jl` in the repository, with its own environment.

In short, on these problems and this machine:

  - **Memory.** The hierarchy of this package is 12 to 130 times smaller than smoothed aggregation with its matrices (16 to
    31 times without the rigid body modes), and 70 to 380 times smaller than the factor of CHOLMOD. It is what lets
    elasticity run at `n = 128` here at all.
  - **One right-hand side, 8 threads.** Where it converged, this package had the smallest setup plus solve: by a factor
    of 1.2 to 11 against the best of the others, and of 14 to 63 for elasticity at `n = 64`, where only AMG without the
    rigid body modes was left. The assembly that the others need is not counted.

Where it loses, or falls short:

  - **Elasticity with large jumps.** It does not converge in 1000 iterations for the layers of 3 at `n = 64`, nor for either
    layered property at `n = 128`, and takes 773 iterations for the layers of 4 at `n = 64`. See [Jumps in the property](@ref).
    At `n = 64` no other solver here did better: on the layers of 4 only this package converged, and on the layers of 3
    none did. CHOLMOD and AMG with the rigid body modes did not fit.
  - **Many right-hand sides.** A CHOLMOD solve after the factorization takes 0.01 to 0.16 s, against 0.02 to 4.7 s here on
    the same cases. Where the factor fits, CHOLMOD is ahead in total from somewhere between the second right-hand side
    (elasticity with jumps) and the 37th (smooth diffusion at `n = 64`).
  - **One thread.** With this package on one thread, as AlgebraicMultigrid.jl is, smoothed aggregation has the smaller setup
    plus solve on several diffusion cases with jumps, for example 2.1 s against 3.2 s on the layers of 3 at `n = 64`. Part
    of the lead in the tables below is threading.
  - **Iterations.** For elasticity at `n = 32`, smoothed aggregation with the modes takes fewer iterations on the random
    property (108 against 134) and on the layers of 3 (288 against 301). For diffusion on the layers of 3 at `n = 128` it
    takes 116 against 132.

## Problems and measures

The unit cube with `n^3` voxels, the face `x = 0` held and a load of `1/n^3` on every free dof; diffusion, and
elasticity with Poisson ratio 0.3. The property is

  - smooth: `1 + 0.9 sin(5i/n) cos(4j/n) sin(3l/n + 1)`;
  - random: 1 or 1e6 in every voxel with equal odds, from a seeded generator;
  - layers across `z`, 4 or 3 voxels thick, alternately 1 and 1e6.

The random property is another draw than the one behind [Jumps in the property](@ref), so its counts differ from those there.

Every solver gets the same operator, right-hand side and tolerance. The iterative ones stop when the residual of
conjugate gradients is below `1e-8` of the load, or after 1000 iterations. The residual in the tables is the true one of
the returned solution, relative to the load, computed with the assembled matrix, or with the matrix-free operator where
nothing was assembled. A run above `1e-7` is "not converged" and has no time.

  - **assembly** builds the sparse matrix that AlgebraicMultigrid.jl and CHOLMOD need, with [`assemble`](@ref). That
    function is written for checks, not for speed, so it is a column of its own and not part of the sum. This package
    needs no matrix.
  - **setup** is the hierarchy, the AMG levels, or the factorization. **solve** is one right-hand side.
  - **held** is what the solver keeps after its setup: `Base.summarysize` of the hierarchy or of the AMG levels with
    their matrices, and for CHOLMOD the memory of its factor plus the matrix. It leaves out the vectors of conjugate
    gradients and the extra memory a setup takes while it runs.
  - AlgebraicMultigrid.jl runs with its defaults. For elasticity smoothed aggregation gets the six rigid body modes as
    near-nullspace, and a second row without them. Ruge-Stuben is run for diffusion only, since it takes no
    near-nullspace.
  - AMG and CHOLMOD solve on the free dofs, numbered field by field. Numbering them node by node changed the AMG
    iterations by at most 5 at `n = 16` and `n = 32`.
  - For elasticity, the matrices AMG builds hold at most 1.3 times as many nonzeros as the fine one, several times less
    than its **held** memory would suggest. Where the rest goes was not investigated.

## Machine

AMD Ryzen AI MAX+ 395 (16 cores, 32 threads), 62 GiB of memory, Linux, Julia 1.12.1, AlgebraicMultigrid.jl 2.0.2.
8 Julia threads, 8 BLAS threads and `OMP_NUM_THREADS=8`. The threads are the same for every solver, but they are not used
alike: this package runs its kernels on the Julia threads, CHOLMOD factorizes with BLAS threads, and
AlgebraicMultigrid.jl and the sparse matrix products under it run on one thread. [A table](@ref "One thread") has this
package on one thread.

**The timings are noisy.** The machine was shared, with a load average between 11 and 26 while these ran. Each time is the
smallest of up to 3 runs: a case is not repeated once 2 minutes have been spent on it, and the AMG rows at
`n = 128` were run once. Compilation is left out. Differences of less than a
factor of about 1.5 say little; iteration counts and memory do not depend on the load.

Times are in seconds.

## Diffusion

### `n = 32` (36 thousand dofs)

| property | solver | assembly | setup | solve | setup + solve | iterations | residual | held |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| smooth | VoxelMultigrid | - | 0.001 | 0.02 | 0.02 | 5 | 3.5e-09 | 3 MB |
| smooth | AMG, smoothed aggregation | 0.08 | 0.02 | 0.03 | 0.05 | 9 | 7.1e-09 | 37 MB |
| smooth | AMG, Ruge-Stuben | 0.08 | 0.07 | 0.08 | 0.15 | 14 | 7.8e-09 | 125 MB |
| smooth | CHOLMOD | 0.08 | 0.18 | 0.01 | 0.20 | - | 3.0e-13 | 219 MB |
| random 1e6 | VoxelMultigrid | - | 0.001 | 0.04 | 0.04 | 11 | 1.8e-09 | 3 MB |
| random 1e6 | AMG, smoothed aggregation | 0.07 | 0.02 | 0.04 | 0.07 | 14 | 2.5e-09 | 37 MB |
| random 1e6 | AMG, Ruge-Stuben | 0.07 | 0.06 | 0.08 | 0.15 | 16 | 6.9e-09 | 55 MB |
| random 1e6 | CHOLMOD | 0.07 | 0.21 | 0.01 | 0.22 | - | 3.5e-13 | 219 MB |
| layers of 4, 1e6 | VoxelMultigrid | - | 0.001 | 0.03 | 0.04 | 10 | 6.6e-09 | 3 MB |
| layers of 4, 1e6 | AMG, smoothed aggregation | 0.07 | 0.02 | 0.07 | 0.09 | 22 | 3.1e-09 | 37 MB |
| layers of 4, 1e6 | AMG, Ruge-Stuben | 0.07 | 0.05 | 0.12 | 0.18 | 25 | 2.5e-09 | 110 MB |
| layers of 4, 1e6 | CHOLMOD | 0.07 | 0.21 | 0.01 | 0.22 | - | 4.0e-13 | 219 MB |
| layers of 3, 1e6 | VoxelMultigrid | - | 0.001 | 0.06 | 0.06 | 19 | 7.3e-10 | 3 MB |
| layers of 3, 1e6 | AMG, smoothed aggregation | 0.07 | 0.02 | 0.07 | 0.09 | 22 | 4.0e-09 | 37 MB |
| layers of 3, 1e6 | AMG, Ruge-Stuben | 0.07 | 0.04 | 0.15 | 0.19 | 31 | 5.7e-09 | 85 MB |
| layers of 3, 1e6 | CHOLMOD | 0.07 | 0.18 | 0.01 | 0.19 | - | 3.7e-13 | 219 MB |

### `n = 64` (275 thousand dofs)

| property | solver | assembly | setup | solve | setup + solve | iterations | residual | held |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| smooth | VoxelMultigrid | - | 0.008 | 0.28 | 0.29 | 5 | 7.1e-09 | 20 MB |
| smooth | AMG, smoothed aggregation | 0.74 | 0.21 | 0.34 | 0.55 | 12 | 5.9e-09 | 390 MB |
| smooth | AMG, Ruge-Stuben | 0.74 | 0.64 | 1.7 | 2.4 | 26 | 8.6e-09 | 1.2 GB |
| smooth | CHOLMOD | 0.74 | 4.9 | 0.15 | 5.0 | - | 1.2e-12 | 3.6 GB |
| random 1e6 | VoxelMultigrid | - | 0.004 | 0.44 | 0.44 | 18 | 3.2e-09 | 20 MB |
| random 1e6 | AMG, smoothed aggregation | 0.67 | 0.21 | 0.59 | 0.80 | 21 | 4.7e-09 | 390 MB |
| random 1e6 | AMG, Ruge-Stuben | 0.67 | 0.58 | 1.4 | 2.0 | 26 | 6.5e-09 | 470 MB |
| random 1e6 | CHOLMOD | 0.67 | 5.3 | 0.16 | 5.5 | - | 1.5e-12 | 3.6 GB |
| layers of 4, 1e6 | VoxelMultigrid | - | 0.005 | 0.69 | 0.70 | 28 | 2.9e-09 | 20 MB |
| layers of 4, 1e6 | AMG, smoothed aggregation | 0.75 | 0.20 | 1.4 | 1.6 | 49 | 4.7e-09 | 391 MB |
| layers of 4, 1e6 | AMG, Ruge-Stuben | 0.75 | 0.46 | 2.7 | 3.2 | 50 | 6.8e-09 | 974 MB |
| layers of 4, 1e6 | CHOLMOD | 0.75 | 4.8 | 0.14 | 4.9 | - | 1.8e-12 | 3.6 GB |
| layers of 3, 1e6 | VoxelMultigrid | - | 0.004 | 1.3 | 1.3 | 56 | 8.3e-09 | 20 MB |
| layers of 3, 1e6 | AMG, smoothed aggregation | 0.76 | 0.25 | 1.8 | 2.1 | 66 | 8.7e-09 | 391 MB |
| layers of 3, 1e6 | AMG, Ruge-Stuben | 0.76 | 0.42 | 4.1 | 4.6 | 81 | 8.7e-09 | 747 MB |
| layers of 3, 1e6 | CHOLMOD | 0.76 | 4.8 | 0.14 | 4.9 | - | 1.6e-12 | 3.6 GB |

### `n = 128` (2.1 million dofs)

| property | solver | assembly | setup | solve | setup + solve | iterations | residual | held |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| smooth | VoxelMultigrid | - | 0.02 | 1.1 | 1.1 | 5 | 9.4e-09 | 157 MB |
| smooth | AMG, smoothed aggregation | 5.7 | 1.7 | 3.5 | 5.2 | 15 | 6.5e-09 | 3.3 GB |
| smooth | AMG, Ruge-Stuben | 5.4 | 5.1 | 26.3 | 31.4 | 45 | 5.9e-09 | 10.4 GB |
| random 1e6 | VoxelMultigrid | - | 0.02 | 2.2 | 2.2 | 12 | 5.9e-09 | 157 MB |
| random 1e6 | AMG, smoothed aggregation | 7.2 | 1.7 | 4.4 | 6.1 | 18 | 3.9e-09 | 3.3 GB |
| random 1e6 | AMG, Ruge-Stuben | 5.6 | 5.3 | 24.7 | 30.0 | 46 | 7.5e-09 | 3.8 GB |
| layers of 4, 1e6 | VoxelMultigrid | - | 0.03 | 11.1 | 11.1 | 63 | 6.6e-09 | 157 MB |
| layers of 4, 1e6 | AMG, smoothed aggregation | 5.7 | 1.6 | 27.5 | 29.1 | 115 | 9.6e-09 | 3.3 GB |
| layers of 4, 1e6 | AMG, Ruge-Stuben | 6.0 | 3.8 | 40.2 | 44.1 | 81 | 8.2e-09 | 8.0 GB |
| layers of 3, 1e6 | VoxelMultigrid | - | 0.03 | 22.6 | 22.6 | 132 | 8.4e-09 | 157 MB |
| layers of 3, 1e6 | AMG, smoothed aggregation | 5.8 | 1.7 | 37.6 | 39.3 | 116 | 9.0e-09 | 3.3 GB |
| layers of 3, 1e6 | AMG, Ruge-Stuben | 5.6 | 3.1 | 74.1 | 77.2 | 161 | 8.4e-09 | 6.2 GB |

## Elasticity

### `n = 32` (108 thousand dofs)

| property | solver | assembly | setup | solve | setup + solve | iterations | residual | held |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| smooth | VoxelMultigrid | - | 0.006 | 0.19 | 0.19 | 11 | 9.2e-09 | 9 MB |
| smooth | AMG, smoothed aggregation | 0.68 | 1.2 | 0.91 | 2.1 | 16 | 4.1e-09 | 1.2 GB |
| smooth | AMG, smoothed aggregation, no modes | 0.86 | 0.21 | 5.3 | 5.5 | 105 | 7.1e-09 | 166 MB |
| smooth | CHOLMOD | 0.68 | 2.0 | 0.07 | 2.1 | - | 9.9e-13 | 1.8 GB |
| random 1e6 | VoxelMultigrid | - | 0.007 | 2.1 | 2.1 | 134 | 5.9e-09 | 9 MB |
| random 1e6 | AMG, smoothed aggregation | 0.86 | 1.6 | 8.7 | 10.4 | 108 | 8.0e-09 | 1.2 GB |
| random 1e6 | AMG, smoothed aggregation, no modes | 0.76 | 0.28 | 20.7 | 21.0 | 307 | 8.9e-09 | 155 MB |
| random 1e6 | CHOLMOD | 0.86 | 4.2 | 0.10 | 4.3 | - | 2.8e-12 | 3.0 GB |
| layers of 4, 1e6 | VoxelMultigrid | - | 0.007 | 2.1 | 2.1 | 138 | 4.5e-09 | 9 MB |
| layers of 4, 1e6 | AMG, smoothed aggregation | 0.79 | 1.1 | 9.0 | 10.1 | 179 | 5.8e-09 | 1.2 GB |
| layers of 4, 1e6 | AMG, smoothed aggregation, no modes | 0.82 | 0.24 | 17.5 | 17.8 | 437 | 9.5e-09 | 140 MB |
| layers of 4, 1e6 | CHOLMOD | 0.79 | 5.0 | 0.10 | 5.1 | - | 2.5e-11 | 3.2 GB |
| layers of 3, 1e6 | VoxelMultigrid | - | 0.006 | 4.7 | 4.7 | 301 | 8.0e-09 | 9 MB |
| layers of 3, 1e6 | AMG, smoothed aggregation | 0.78 | 1.2 | 16.0 | 17.2 | 288 | 7.4e-09 | 1.2 GB |
| layers of 3, 1e6 | AMG, smoothed aggregation, no modes | 0.84 | 0.23 | 26.0 | 26.2 | 625 | 8.6e-09 | 141 MB |
| layers of 3, 1e6 | CHOLMOD | 0.78 | 5.4 | 0.11 | 5.5 | - | 4.4e-11 | 3.4 GB |

### `n = 64` (824 thousand dofs)

| property | solver | assembly | setup | solve | setup + solve | iterations | residual | held |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| smooth | VoxelMultigrid | - | 0.01 | 1.5 | 1.5 | 12 | 2.6e-09 | 57 MB |
| smooth | AMG, smoothed aggregation, no modes | 8.1 | 1.9 | 92.2 | 94.1 | 205 | 9.8e-09 | 1.8 GB |
| random 1e6 | VoxelMultigrid | - | 0.01 | 35.2 | 35.3 | 301 | 9.3e-09 | 57 MB |
| random 1e6 | AMG, smoothed aggregation, no modes | 6.4 | 2.4 | 502 | 505 | 811 | 9.8e-09 | 1.8 GB |
| layers of 4, 1e6 | VoxelMultigrid | - | 0.01 | 91.0 | 91.0 | 773 | 7.4e-09 | 57 MB |
| layers of 4, 1e6 | AMG, smoothed aggregation, no modes | 8.1 | 1.7 | not converged | not converged | 1000 | 3.9e-04 | 1.7 GB |
| layers of 3, 1e6 | VoxelMultigrid | - | 0.01 | not converged | not converged | 1000 | 1.9e-03 | 57 MB |
| layers of 3, 1e6 | AMG, smoothed aggregation, no modes | 8.2 | 1.7 | not converged | not converged | 1000 | 3.4e-01 | 1.6 GB |

### `n = 128` (6.4 million dofs)

Only this package ran, see [Not run](@ref).

| property | solver | assembly | setup | solve | setup + solve | iterations | residual | held |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| smooth | VoxelMultigrid | - | 0.06 | 12.4 | 12.5 | 12 | 4.2e-09 | 435 MB |
| random 1e6 | VoxelMultigrid | - | 0.07 | 299 | 299 | 364 | 9.6e-09 | 435 MB |
| layers of 4, 1e6 | VoxelMultigrid | - | 0.06 | not converged | not converged | 1000 | 2.9e-03 | 435 MB |
| layers of 3, 1e6 | VoxelMultigrid | - | 0.06 | not converged | not converged | 1000 | 5.7e-02 | 435 MB |

## One thread

This package with 1 Julia thread and 1 BLAS thread.

| law | `n` | property | setup | solve | setup + solve | iterations | residual |
|:---|---:|:---|---:|---:|---:|---:|---:|
| diffusion | 32 | smooth | 0.001 | 0.04 | 0.04 | 5 | 3.5e-09 |
| diffusion | 32 | random 1e6 | 0.001 | 0.09 | 0.09 | 11 | 1.8e-09 |
| diffusion | 32 | layers of 4, 1e6 | 0.001 | 0.08 | 0.08 | 10 | 6.6e-09 |
| diffusion | 32 | layers of 3, 1e6 | 0.001 | 0.14 | 0.14 | 19 | 7.3e-10 |
| diffusion | 64 | smooth | 0.004 | 0.35 | 0.35 | 5 | 7.1e-09 |
| diffusion | 64 | random 1e6 | 0.004 | 1.1 | 1.1 | 18 | 3.2e-09 |
| diffusion | 64 | layers of 4, 1e6 | 0.004 | 1.6 | 1.6 | 28 | 2.9e-09 |
| diffusion | 64 | layers of 3, 1e6 | 0.004 | 3.2 | 3.2 | 56 | 8.3e-09 |
| elasticity | 32 | smooth | 0.007 | 0.64 | 0.64 | 11 | 9.2e-09 |
| elasticity | 32 | random 1e6 | 0.007 | 7.0 | 7.0 | 134 | 5.9e-09 |
| elasticity | 32 | layers of 4, 1e6 | 0.007 | 7.3 | 7.3 | 137 | 9.1e-09 |
| elasticity | 32 | layers of 3, 1e6 | 0.007 | 16.0 | 16.0 | 301 | 8.0e-09 |
| elasticity | 64 | smooth | 0.02 | 6.1 | 6.1 | 12 | 2.6e-09 |
| elasticity | 64 | random 1e6 | 0.02 | 144 | 144 | 302 | 7.6e-09 |
| elasticity | 64 | layers of 4, 1e6 | 0.02 | 333 | 333 | 773 | 7.6e-09 |
| elasticity | 64 | layers of 3, 1e6 | 0.02 | not converged | not converged | 1000 | 1.9e-03 |

## Not run

  - **cuDSS**, the sparse direct solver of NVIDIA: it needs an NVIDIA GPU, and this machine has none. Nothing here says
    how it compares, and the script has no section for it.
  - **The GPU** backend of this package, for the same reason.
  - **CHOLMOD** for diffusion at `n = 128` and elasticity at `n = 64`: its symbolic analysis predicts a factor of 8.6e9
    nonzeros for the first and 3.3e9 to 8.5e9 for the second, 26 GB or more of values alone.
  - **AMG with the rigid body modes** for elasticity at `n = 64`: with a limit of 20 GB it sat at the limit and swapped,
    and was stopped after more than 10 minutes without finishing its first case. At `n = 32` it holds 1.2 GB.
  - **Every matrix-based solver** for elasticity at `n = 128`: building the matrix with [`assemble`](@ref) needs about
    1.2e9 triplets, more than the 20 GB.

## Running it

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
OMP_NUM_THREADS=8 julia --project=benchmark -t 8 benchmark/run.jl 32 64 128
OMP_NUM_THREADS=1 julia --project=benchmark -t 1 benchmark/run.jl 32 64 --only=voxel
```

It prints one tab-separated row per problem and solver, as soon as that is measured. The recorded numbers were collected
in several processes that call the script's functions, each limited to 20 GB, so that a case that did not fit could not
take the others with it.
