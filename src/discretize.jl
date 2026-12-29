# The two arguments of `SciMLBase.discretize`, whose method is in the SciMLBase extension.

"""
    VoxelSystem(terms, load, free; diag = float.(zero(free)), shifts = [])

A problem on voxels, for `discretize(system, discretization)` of SciMLBase.jl, available once that package is loaded.
`terms`, `free`, `diag` and `shifts` are those of [`hierarchy`](@ref), and `load` is the right-hand side on the nodes.
`free` and `diag` have the shape `(nodes..., fields)`, and the number type and array type of `diag` are those the
hierarchy stores; by default it is zero, in floating point. `load` and the weights of the `shifts` have the shape
of `free` or are vectors. Each term names as many fields as its law has, all different and all in `free`.

The list of terms and their fields, `load` and the shift weights are copied; the properties, `free` and `diag` are not.
`discretize` sets `load` and the shift weights to zero on the fixed nodes, so that loads there are dropped and the
residual of the returned problem holds for any solver.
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
        check_nodal("load", load, free)
        load = copy(load); shifts = map(((w, g),) -> (copy(w), g), collect(shifts))     # an iterator may give its items only once
        foreach(((w, _),) -> check_nodal("shift weight", w, free), shifts)
        return new{typeof(terms), typeof(load), typeof(free), typeof(diag), typeof(shifts)}(terms, load, free, diag, shifts)
    end
end

"Check that `x` is a vector over the dofs of `free` or has its shape."
function check_nodal(what, x, free)
    x isa AbstractVector && length(x) == length(free) || all(d -> size(x, d) == size(free, d), 1:max(ndims(x), ndims(free))) ||
        throw(DimensionMismatch("$what of size $(size(x)) for free of size $(size(free))"))
    return nothing
end

"""
    VoxelDiscretization(cells, h)

A box of `cells` voxels per axis, each with sides `h`, to discretize a [`VoxelSystem`](@ref) on.

```julia
prob = discretize(VoxelSystem(terms, load, free), VoxelDiscretization((32, 32, 32), (1 / 32, 1 / 32, 1 / 32)))
sol = solve(prob, MultigridCG())
```

`prob` is a `LinearProblem(A, b, p)`, where `b` is `vec(load)` with zeros on the fixed nodes. `A` is the [`linear_operator`](@ref) of a new [`hierarchy`](@ref), which
`hierarchy(A)` returns, and `p` is the tuple of the properties, one array per term. `update_coefficients!(A, nothing, p, t)`
of SciMLOperators.jl puts new properties into that hierarchy. A `b` or shift weights
given later, by `remake` or [`update_hierarchy!`](@ref), are not zeroed on the fixed nodes. Changing `p` alone, by `remake` or `reinit!`, does not.
"""
struct VoxelDiscretization
    cells::NTuple{3, Int}
    h::NTuple{3, Float64}
end
