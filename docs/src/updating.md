# Changing coefficients

A time step, a nonlinear iteration or an optimisation solves on the same grid many times with different properties.
[`update_hierarchy!`](@ref) puts the new values into an existing hierarchy and refreshes every level, so the result
is the one a new hierarchy would give, in the storage of the old one.

```@example updating
using VoxelMultigrid

n = 16
h = (1 / n, 1 / n, 1 / n)
nodes = (n + 1, n + 1, n + 1, 1)
free = ones(nodes)
free[1, :, :, :] .= 0
load = free ./ n^3
k = [1 + i / n for i in 1:n, j in 1:n, l in 1:n]

H = hierarchy([(DiffusionLaw(), [1], k)], h, zeros(nodes), free)
u = zeros(nodes)
solve!(u, load, H; tol = 1.0e-8)
before = maximum(u)

update_hierarchy!(H, [10 .* k])             # one array per term
solve!(u, load, H; tol = 1.0e-8)
before / maximum(u)
```

`diag` and the rank-one `shifts` change the same way, alone or together with the properties:
`update_hierarchy!(H; diag = film)`. The grid, the laws, the voxel sides and `free` are fixed; for those, build a new
hierarchy. The hierarchy copies what it is given, so writing into `k` afterwards has no effect until the next update.

## With a LinearSolve.jl cache

[`linear_operator`](@ref) and [`VCycle`](@ref) refer to the hierarchy, so one update reaches both the operator and the
preconditioner of a cache:

```@example updating
using LinearSolve: LinearSolve, LinearProblem, KrylovJL_CG, init

cache = init(LinearProblem(linear_operator(H), vec(load)), KrylovJL_CG(); Pl = VCycle(H), reltol = 1.0e-10, abstol = 0.0)
first_solve = copy(LinearSolve.solve!(cache).u)

update_hierarchy!(H, [k])
sol = LinearSolve.solve!(cache)
sol.retcode, maximum(sol.u) / maximum(first_solve)
```

Leave `A` aliased, which is the default for the Krylov methods. A cache made with a copy of the operator would not see the
update. LinearSolve.jl measures `reltol` in the norm of the preconditioner, [`solve!`](@ref) in the Euclidean norm of the
residual. Check `sol.retcode`: a solve that runs out of iterations says so there, and Krylov.jl throws an error when
the coefficients are not finite.

!!! warning
    The retcode is not enough when the new coefficients leave the problem singular, with every side insulated and no
    exchange, and the load does not balance. No solution exists then, but `KrylovJL_CG` judges by a residual it updates
    along the way, which can vanish while the solution grows without bound, and it may report success. If your
    coefficients can get there, check the residual of the solution as below, or use [`solve!`](@ref), which does and
    throws a [`VoxelSolveError`](@ref).

```@example updating
using LinearAlgebra: norm

norm(vec(load) - cache.A * sol.u) / norm(load)
```

## Through `update_coefficients!`

Code that takes a SciMLOperator, such as a time stepper, updates it with `update_coefficients!(L, u, p, t)`. Give
`linear_operator` the function that turns the parameters into coefficients, and a prototype of the parameters:

```@example updating
using SciMLOperators: update_coefficients!, isconstant

conductivity!(H, u, p, t) = update_hierarchy!(H, [p.scale .* k])
L = linear_operator(H; update_func! = conductivity!, p = (; scale = 1.0))
update_coefficients!(L, nothing, (; scale = 5.0), 0.0)
isconstant(L), isconstant(linear_operator(H))
```

Without an `update_func!` the operator counts as constant, like a `MatrixOperator` without one: `update_coefficients!`
leaves its coefficients alone, and only a call of `update_hierarchy!` changes them. SciMLOperators.jl still stores `u`,
`p` and `t` in the operator, so they need the types given to `linear_operator`, by default `nothing` for `u` and `p`;
parameters of another type throw a conversion error.
