# The two arguments of `SciMLBase.discretize`, whose method is in the SciMLBase extension.

"""
    VoxelSystem(terms, load, free; diag = float.(zero(free)), shifts = [])

A problem on voxels, for `discretize(system, discretization)` of SciMLBase.jl, available once that package is loaded.
`terms`, `free`, `diag` and `shifts` are those of [`hierarchy`](@ref), and `load` is the right-hand side on the nodes.
`free` and `diag` have the shape `(nodes..., fields)`, and the number type and array type of `diag` are those the
hierarchy stores; by default it is zero, in floating point. `load` has the shape of `free` or is a vector. Each term
names as many fields as its law has, all different and all in `free`. The list of terms and their fields are copied into
tuples; the arrays are kept, not copied.
"""
struct VoxelSystem{T, L, F, D, S}
    terms::T
    load::L
    free::F
    diag::D
    shifts::S
    # `hierarchy` checks neither, and its kernels index by the fields without bounds checks
    function VoxelSystem(terms, load, free; diag = float.(zero(free)), shifts = Shift{typeof(diag)}[])
        ndims(free) == ndims(diag) == 4 || throw(DimensionMismatch("free and diag take the shape (nodes..., fields), got $(size(free)) and $(size(diag))"))
        terms = map(((law, fields, k),) -> (law, Tuple(fields), k), Tuple(terms))     # what is checked here cannot change later
        for (law, fields, _) in terms
            length(fields) == nfields(law) && allunique(fields) && all(in(1:size(free, 4)), fields) ||
                throw(ArgumentError("$law takes $(nfields(law)) different fields of the $(size(free, 4)) in `free`, got $fields"))
        end
        load isa AbstractVector && length(load) == length(free) || all(d -> size(load, d) == size(free, d), 1:max(ndims(load), ndims(free))) ||
            throw(DimensionMismatch("load of size $(size(load)) for free of size $(size(free))"))
        return new{typeof(terms), typeof(load), typeof(free), typeof(diag), typeof(shifts)}(terms, load, free, diag, shifts)
    end
end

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
