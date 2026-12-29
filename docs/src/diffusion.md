# Diffusion

Steady heat conduction in a unit cube with an inclusion that conducts a hundred times better than its surroundings.
The west face is held at zero temperature, the other faces are insulated and heat is produced uniformly. A uniform
source puts `h^3` on an interior node and a half, a quarter or an eighth of that on a face, edge or corner node.

```@example diffusion
using VoxelMultigrid

n = 32
h = (1 / n, 1 / n, 1 / n)
center(i) = (i - 0.5) / n
k = [hypot(center(i) - 0.5, center(j) - 0.5, center(l) - 0.5) < 0.25 ? 100.0 : 1.0 for i in 1:n, j in 1:n, l in 1:n]

nodes = (n + 1, n + 1, n + 1, 1)
free = ones(nodes)
free[1, :, :, :] .= 0
w = [0.5; ones(n - 1); 0.5]                 # share of a node along one axis
source = [w[i] * w[j] * w[l] / n^3 for i in 1:(n + 1), j in 1:(n + 1), l in 1:(n + 1), f in 1:1]
load = source .* free

H = hierarchy([(DiffusionLaw(), [1], k)], h, zeros(nodes), free)
u = zeros(nodes)
iterations = solve!(u, load, H; tol = 1.0e-8)
```

That is the number of conjugate gradient iterations. The temperature along the line from the held face to the
opposite one, through the middle of the cube:

```@example diffusion
round.(u[1:4:end, n ÷ 2 + 1, n ÷ 2 + 1, 1]; digits = 3)
```

## Through LinearSolve.jl

[`linear_operator`](@ref) is the operator for a SciML `LinearProblem` on flat vectors, and [`MultigridCG`](@ref) runs the
solver of this package on it. LinearSolve.jl exports a `solve!` of its own, so import the names you need
from it; after `using LinearSolve` the unqualified `solve!` is ambiguous.

```@example diffusion
using LinearSolve: LinearProblem, solve

sol = solve(LinearProblem(linear_operator(H), vec(load)), MultigridCG(); reltol = 1.0e-10, abstol = 0.0)
sol.retcode, sol.iters, maximum(abs, sol.u .- vec(u))
```

A solve that misses the tolerance does not throw here; `sol.retcode` says so. To use the V-cycle in another Krylov method,
pass [`VCycle`](@ref) as its preconditioner:

```@example diffusion
using LinearSolve: KrylovJL_MINRES

sol = solve(LinearProblem(linear_operator(H), vec(load)), KrylovJL_MINRES(); Pl = VCycle(H), reltol = 1.0e-10, abstol = 0.0)
maximum(abs, sol.u .- vec(u))
```

## Films and several laws

`diag` carries exchange with a zero reference on single nodes, here a film on the east face in place of the held
west one. [`ExchangeLaw`](@ref) is the same thing spread over voxels, and several laws add up:

```@example diffusion
film = zeros(nodes)
film[end, :, :, 1] .= [w[j] * w[l] / n^2 for j in 1:(n + 1), l in 1:(n + 1)]
terms = [(DiffusionLaw(), [1], k), (ExchangeLaw(), [1], fill(0.1, n, n, n))]
v = zeros(nodes)
solve!(v, source, hierarchy(terms, h, film, ones(nodes)); tol = 1.0e-8)
```
