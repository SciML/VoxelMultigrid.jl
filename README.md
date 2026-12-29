# VoxelMultigrid.jl

[![Join the chat at https://julialang.zulipchat.com #sciml-bridged](https://img.shields.io/static/v1?label=Zulip&message=chat&color=9558b2&labelColor=389826)](https://julialang.zulipchat.com/#narrow/stream/279055-sciml-bridged)
[![Dev Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://sciml.github.io/VoxelMultigrid.jl/dev/)

[![codecov](https://codecov.io/gh/SciML/VoxelMultigrid.jl/branch/main/graph/badge.svg)](https://app.codecov.io/gh/SciML/VoxelMultigrid.jl)
[![Build Status](https://github.com/SciML/VoxelMultigrid.jl/actions/workflows/Tests.yml/badge.svg)](https://github.com/SciML/VoxelMultigrid.jl/actions/workflows/Tests.yml)

[![ColPrac: Contributor's Guide on Collaborative Practices for Community Packages](https://img.shields.io/badge/ColPrac-Contributor%27s%20Guide-blueviolet)](https://github.com/SciML/ColPrac)
[![code style: Runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

<img src="docs/src/assets/logo.svg" alt="VoxelMultigrid.jl logo: a cube with 1, 2x2 and 4x4 cells on its faces" align="right" width="120">

Matrix-free geometric multigrid for large symmetric finite element problems on a box of equal voxels: diffusion, exchange
(mass) terms and linear elasticity, with a different property in every voxel. Conjugate gradients with one V-cycle as
preconditioner, on CPU threads or an NVIDIA GPU. No matrix is assembled except on the coarsest grid.

```julia
using VoxelMultigrid                    # and `using CUDA` to run on CuArrays

n = 64; h = (1 / n, 1 / n, 1 / n)       # voxels per side, their sides
k = [1 + 0.9 * sin(5i / n) for i in 1:n, j in 1:n, l in 1:n]                 # property per voxel
nodes = (n + 1, n + 1, n + 1, 1)        # the last index is the field; elasticity has 3
free = ones(nodes); free[1, :, :, :] .= 0                                    # 0 where the value is fixed at zero
w = [0.5; ones(n - 1); 0.5]             # a uniform source: half as much on a face node, a quarter on an edge
load = [w[i] * w[j] * w[l] / n^3 for i in 1:n+1, j in 1:n+1, l in 1:n+1] .* free
diag = zeros(nodes)                     # `diag` adds to the diagonal (films)

H = hierarchy([(DiffusionLaw(), [1], k)], h, diag, free)
u = zeros(nodes); iterations = solve!(u, load, H; tol = 1e-8)
```

- For elasticity use `(ElasticLaw(0.3), [1, 2, 3], E)`; sides without a fixed value are load-free. Several laws add up.
- On a GPU, make `k`, `diag`, `free`, `load` and `u` `CuArray`s.
- `solve!` starts from `u`, and throws `VoxelSolveError` when it does not reach `tol`.
- `solve!` runs Krylov.jl's conjugate gradients. The same solver works through LinearSolve.jl, which
  returns a retcode instead of throwing: `solve(LinearProblem(linear_operator(H), vec(load)), MultigridCG())`.
  `VCycle(H)` is a preconditioner for its other Krylov methods.
- `update_hierarchy!(H, [k_new])` changes the properties without building the levels again; the LinearSolve.jl operator and
  preconditioner made from `H` follow.
- With SciMLBase.jl loaded, `discretize(VoxelSystem(terms, load, free), VoxelDiscretization(cells, h))` gives that
  `LinearProblem`, with the properties as its parameters.
- `assemble` gives the same operator as a sparse matrix, for checks.
- A new symmetric physics is a `CellLaw` with `nfields` and `law_energy`.

Grid sizes need not be powers of two: each axis coarsens on its own while its cell count is even. An odd number of voxels on
every side leaves one grid, solved directly, so it only suits small problems. Shapes with strong random jumps in the
property take more iterations and may not converge.

The [documentation](https://sciml.github.io/VoxelMultigrid.jl/dev/) has diffusion and elasticity examples, the API
reference and how the package is tested.

## Related packages

- [AlgebraicMultigrid.jl](https://github.com/JuliaLinearAlgebra/AlgebraicMultigrid.jl) works on any sparse matrix, not only box
  grids. It needs the matrix assembled and runs on the CPU. For a small or an irregular problem, use it instead.
- [GeometricMultigrid.jl](https://github.com/WaterLily-jl/GeometricMultigrid.jl) solves the scalar Poisson equation on box grids, with
  a finite volume stencil.
