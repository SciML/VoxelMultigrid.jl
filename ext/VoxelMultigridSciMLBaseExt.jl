module VoxelMultigridSciMLBaseExt

using VoxelMultigrid: VoxelSystem, VoxelDiscretization, hierarchy, update_hierarchy!, linear_operator
using SciMLBase: SciMLBase, LinearProblem

update_properties!(H, u, p, t) = update_hierarchy!(H, p)

function SciMLBase.discretize(system::VoxelSystem, discretization::VoxelDiscretization)
    (; terms, load, free, diag, shifts) = system
    (; cells, h) = discretization
    p = map(last, Tuple(terms))
    all(k -> size(k) == cells, p) || throw(DimensionMismatch("properties of size $(map(size, p)) on $cells voxels"))
    size(free) == size(diag) && size(free)[1:3] == cells .+ 1 ||
        throw(DimensionMismatch("free and diag of size $(size(free)) and $(size(diag)) on $cells voxels"))
    # the operator has no rows on the fixed dofs, so neither may the load nor the rank-one terms
    onto_free(x) = ifelse.(free .> 0, reshape(x, size(free)), zero(eltype(x)))
    H = hierarchy(terms, h, diag, free; shifts = map(((w, g),) -> (onto_free(w), g), shifts))
    return LinearProblem(linear_operator(H; update_func! = update_properties!, p), vec(onto_free(load)), p)
end

end
