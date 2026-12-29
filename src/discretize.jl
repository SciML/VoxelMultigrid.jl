# The two arguments of `SciMLBase.discretize`, whose method is in the SciMLBase extension.

"""
    VoxelSystem(terms, load, free; diag = zero(free), shifts = [])

A problem on voxels, for `discretize(system, discretization)` of SciMLBase.jl, available once that package is loaded.
`terms`, `free`, `diag` and `shifts` are those of [`hierarchy`](@ref), and `load` is the right-hand side on the nodes.
`free` and `diag` have the shape `(nodes..., fields)`, and the number type and array type of `diag` are those the
hierarchy stores. The arrays are kept, not copied.
"""
struct VoxelSystem{T, L, F, D, S}
    terms::T
    load::L
    free::F
    diag::D
    shifts::S
end
VoxelSystem(terms, load, free; diag = zero(free), shifts = Shift{typeof(diag)}[]) = VoxelSystem(terms, load, free, diag, shifts)

"""
    VoxelDiscretization(cells, h)

A box of `cells` voxels per axis, each with sides `h`, to discretize a [`VoxelSystem`](@ref) on.

```julia
prob = discretize(VoxelSystem(terms, load, free), VoxelDiscretization((32, 32, 32), (1 / 32, 1 / 32, 1 / 32)))
sol = solve(prob, MultigridCG())
```

`prob` is a `LinearProblem(A, vec(load), p)`. `A` is the [`linear_operator`](@ref) of a new [`hierarchy`](@ref), which
`hierarchy(A)` returns, and `p` is the tuple of the properties, one array per term. `update_coefficients!(A, u, p, t)`
of SciMLOperators.jl puts new properties into that hierarchy. Changing `p` alone, by `remake` or `reinit!`, does not.
"""
struct VoxelDiscretization
    cells::NTuple{3, Int}
    h::NTuple{3, Float64}
end
