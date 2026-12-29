# VoxelMultigrid.jl

Matrix-free geometric multigrid for large symmetric finite element problems on a box of equal voxels: diffusion,
exchange (mass) terms and linear elasticity, with a different property in every voxel. Conjugate gradients with one
V-cycle as preconditioner, on CPU threads or an NVIDIA GPU. No matrix is assembled except on the coarsest grid.

## Installation

The package is not in the General registry yet, so install it from its repository:

```julia
using Pkg
Pkg.add(url = "https://github.com/SciML/VoxelMultigrid.jl")
```

## The problem a solve takes

  - Unknowns live on the nodes of the grid, in a 4D array `u[i, j, k, f]` whose last index is the field: one for
    diffusion, three displacements for elasticity.
  - A property (conductivity, Young's modulus) lives on the voxels, in a 3D array with one node fewer per axis.
  - `free` has the shape of `u` and is 0 where a value is fixed at zero, 1 elsewhere. Sides without a fixed value
    carry no flux or load.
  - `diag` has the shape of `u` and adds to the diagonal of the operator (films, springs to a reference).
  - `load` has the shape of `u` and is the right-hand side.

[`hierarchy`](@ref) builds the grid levels and [`solve!`](@ref) solves on them. Threads are Julia's: start it with
`julia -t auto`. On a GPU, load CUDA.jl and pass the property, `diag`, `free`, `load` and `u` as `CuArray`s.

Grid sizes need not be powers of two. Each level halves the even voxel counts above 2, and halves with them, rounding
up, an axis that was given with an odd count, unless its voxels are more than 1.5 times as long as those along another
axis. The coarsest grid is inverted densely: once no even count is left, a grid of up to 9000 dofs stays as it is, which
can take about a second and 1.3 GB, and a larger one is coarsened further by rounding up.
Strong jumps in the property can take many more iterations; see [the measured counts](@ref "Jumps in the property").
