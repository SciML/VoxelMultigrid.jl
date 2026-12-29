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
