# The reverse rule of `voxel_solve`, by the adjoint method: with `A λ = ū`, the gradient with respect to the load is `λ` and
# that with respect to the property of cell `c` under one law is `-λ_c' K_e u_c`. The operator is symmetric, so `λ` is one
# more solve with the same hierarchy.
module VoxelMultigridChainRulesCoreExt

using VoxelMultigrid: VoxelMultigrid, voxel_solve, converged_solve, as_field, element_row, run_kernel!, update_hierarchy!
using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, ProjectTo, Tangent, ZeroTangent, unthunk

@inline function cell_gradient!(c, dk, u, λ, Ke, fields)
    s = zero(eltype(dk))
    @inbounds for f in 1:length(fields), dz in 0:1, dy in 0:1, dx in 0:1
        s -= λ[c[1] + dx, c[2] + dy, c[3] + dz, fields[f]] * element_row(Ke, u, c, fields, 8 * (f - 1) + 1 + dx + 2dy + 4dz)
    end
    return @inbounds dk[c...] = s
end

function ChainRulesCore.rrule(::typeof(voxel_solve), H::VoxelMultigrid.Hierarchy, ks, b; reltol = sqrt(eps(real(eltype(H)))), maxiters = 400)
    u = voxel_solve(H, ks, b; reltol, maxiters)
    terms = first(H.levels).terms; kept = map(t -> copy(t.k), terms)
    function voxel_solve_pullback(ū)
        ū = unthunk(ū)
        ū isa AbstractZero && return NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent()
        all(map((t, k) -> t.k == k, terms, kept)) || update_hierarchy!(H, kept)
        rhs = similar(u); rhs .= ū      # `ū` may be lazy, as that of `sum`
        λ = converged_solve(H, rhs; reltol, maxiters)
        dks = map(terms) do t
            dk = similar(t.k, promote_type(eltype(u), eltype(λ)))
            run_kernel!(cell_gradient!, dk, size(dk), as_field(u, H), as_field(λ, H), t.Ke, t.fields)
        end
        dks = map((i, dk) -> ProjectTo(ks[i])(dk), ntuple(identity, Val(length(terms))), dks)     # as long as `terms`, for inference
        return NoTangent(), NoTangent(), ks isa Tuple ? Tangent{typeof(ks)}(dks...) : collect(dks), ProjectTo(b)(reshape(λ, size(b)))
    end
    return u, voxel_solve_pullback
end

end
