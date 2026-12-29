# SciML problems

With SciMLBase.jl loaded, a problem on voxels is built as other SciML discretizers build theirs: describe the physics
in a [`VoxelSystem`](@ref), the grid in a [`VoxelDiscretization`](@ref), and `discretize` the one on the other. The
result is a `LinearProblem` that [`MultigridCG`](@ref) solves. There is no symbolic input; the laws are those of
[`hierarchy`](@ref).

```@example discretize
using VoxelMultigrid
using SciMLBase: discretize
using LinearSolve: LinearSolve, init, solve
using SciMLOperators: update_coefficients!

n = 16
nodes = (n + 1, n + 1, n + 1, 1)
free = ones(nodes)
free[1, :, :, :] .= 0
load = free ./ n^3
k = [1 + i / n for i in 1:n, j in 1:n, l in 1:n]

system = VoxelSystem([(DiffusionLaw(), [1], k)], load, free)
prob = discretize(system, VoxelDiscretization((n, n, n), (1 / n, 1 / n, 1 / n)))
sol = solve(prob, MultigridCG(); reltol = 1.0e-8)
u = reshape(sol.u, nodes)
maximum(u)
```

A load on a fixed node has no equation to enter: `prob.b` is zero there, as are the weights of the rank-one shifts.

The parameters `prob.p` are the properties, one array per term. To solve again with other ones, update the operator of
the cache, which changes its hierarchy in place:

```@example discretize
cache = init(prob, MultigridCG(); reltol = 1.0e-8)
LinearSolve.solve!(cache)
update_coefficients!(cache.A, nothing, (10 .* k,), 0.0)
maximum(LinearSolve.solve!(cache).u)
```

!!! warning
    The coefficients live in the hierarchy behind `A`, and only `update_coefficients!` (or
    [`update_hierarchy!`](@ref) on `hierarchy(cache.A)`) changes them. `remake(prob; p = ...)` and
    `reinit!(cache; p = ...)` store the new `p` and leave the operator as it was, so the next solution is the old one.
    Problems that share an `A` share its coefficients; call `discretize` again for an independent one.
