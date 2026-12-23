# Linear elasticity

A cantilever of 32 x 8 x 8 voxels, clamped at `x = 0` and pulled down at its free end. The lower half is ten times
stiffer than the upper half.

```@example elasticity
using VoxelMultigrid

n = (32, 8, 8)
h = (1 / 8, 1 / 8, 1 / 8)                                   # a beam 4 long, 1 wide, 1 high
E = [l <= 4 ? 10.0 : 1.0 for i in 1:n[1], j in 1:n[2], l in 1:n[3]]

nodes = (n .+ 1..., 3)                                      # displacements along x, y, z
free = ones(nodes)
free[1, :, :, :] .= 0
load = zeros(nodes)
load[end, :, :, 3] .= -1.0e-3 / ((n[2] + 1) * (n[3] + 1))   # a total force of -1e-3 along z

H = hierarchy([(ElasticLaw(0.3), [1, 2, 3], E)], h, zeros(nodes), free)
u = zeros(nodes)
iterations = solve!(u, load, H; tol = 1.0e-8)
```

The mean downward deflection of the free end:

```@example elasticity
sum(u[end, :, :, 3]) / length(u[end, :, :, 3])
```
