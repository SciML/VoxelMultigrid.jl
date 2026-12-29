# Gradients

[`voxel_solve`](@ref) is the solve as a function of the properties and the load. With
[ChainRulesCore.jl](https://github.com/JuliaDiff/ChainRulesCore.jl) loaded it has a reverse rule, which Zygote and other
tools that read ChainRules use:

```julia
using Zygote
compliance(k) = dot(load, voxel_solve(H, [k], load; reltol = 1.0e-10))
dk, = Zygote.gradient(compliance, k)        # an array like `k`
```

The rule can also be called directly:

```@example gradients
using VoxelMultigrid, LinearAlgebra
using ChainRulesCore: rrule, unthunk

n = 16
h = (1 / n, 1 / n, 1 / n)
nodes = (n + 1, n + 1, n + 1, 1)
free = ones(nodes)
free[1, :, :, :] .= 0
load = free ./ n^3
k = ones(n, n, n)
H = hierarchy([(DiffusionLaw(), [1], k)], h, zeros(nodes), free)

u, pullback = rrule(voxel_solve, H, [k], load; reltol = 1.0e-10)
_, _, dks, dload = pullback(load)           # of the compliance `dot(load, u)`, `load` held fixed
dk = only(dks)
extrema(dk)                                 # more conductivity anywhere lowers it
```

There is one array in `dks` per term of the hierarchy, for any law, your own [`VoxelMultigrid.CellLaw`](@ref)s among them.
The nodal `diag`, the shifts, the voxel sides and `free` are constants: there are no derivatives with respect to them.
`solve!`, `linear_operator` and [`MultigridCG`](@ref) have no rule for the properties. LinearSolve.jl has one for `solve`,
but it forms the sensitivity of the operator as a dense matrix, which is not connected to the property arrays.

## Accuracy

The pullback solves `A λ = ū` with the same hierarchy, to the `reltol` given to `voxel_solve`, and the gradient is no more
accurate than the two solves. A solve that does not reach the tolerance, forward or adjoint, throws a
[`VoxelSolveError`](@ref). The default `reltol` is the square root of `eps`.

## Cost

A gradient is one more solve plus one pass over the cells. Between the solve and the pullback the rule keeps `u` and a copy
of each property array.
Measured on 4 CPU threads of a shared 32-thread machine, at `reltol = 1.0e-8`, the best of 5 runs:

| | diffusion, 64³ voxels (274 625 dofs) | elasticity, 32³ voxels (107 811 dofs) |
|:--|--:|--:|
| `voxel_solve` | 0.16 s, 4 iterations | 0.24 s, 9 iterations |
| pullback | 0.17 s, 5 iterations | 0.28 s, 11 iterations |
| allocated by the solve | 21 MiB | 8.5 MiB |
| allocated by the pullback | 25 MiB | 9.6 MiB |
| kept from the solve to the pullback | 4.1 MiB | 1.1 MiB |

The pullback's solve starts from zero and has another right-hand side, so its iteration count is its own: the one here is
for `ū = u`, and with `ū = b` it took as long as the solve.
