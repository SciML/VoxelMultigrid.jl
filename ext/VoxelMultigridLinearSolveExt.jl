# The solver as a LinearSolve.jl algorithm, through the interface its documentation gives under "Linear Solver Algorithm Interface".
module VoxelMultigridLinearSolveExt

using VoxelMultigrid: VoxelMultigrid, hierarchy
using LinearSolve: LinearSolve
using SciMLBase: SciMLBase, ReturnCode
using SciMLLogging: @SciMLMessage, verbosity_to_int
using Krylov: CgWorkspace

# The supertype gives the traits: no concrete matrix, and `A` and `b` are aliased, so that the cache sees updates of the hierarchy.
struct MultigridCGAlgorithm <: LinearSolve.AbstractKrylovSubspaceMethod end
VoxelMultigrid.MultigridCG() = MultigridCGAlgorithm()

function workspace(H, b, u)
    W = promote_type(eltype(H), eltype(b), eltype(u)); W <: Real || throw(ArgumentError(lazy"MultigridCG solves for real numbers, got a load of $(eltype(b)) and a solution of $(eltype(u))"))
    rhs = vec(similar(H.levels[1].diag)); x = similar(rhs, W)
    return (; krylov = CgWorkspace(H, rhs), rhs, x, load = similar(x), left = similar(x), u)
end
# The cache gets an array of its own for the solution. `cache.u` and `cache.b` keep the types they have here, so a view or integers
# would stay.
function SciMLBase.init(prob::LinearSolve.LinearProblem, alg::MultigridCGAlgorithm, args...; kwargs...)
    (; u0, b) = prob
    if b isa AbstractArray && float(eltype(b)) !== eltype(b)
        b = promote_type(float(eltype(b)), eltype(hierarchy(prob.A)), u0 === nothing ? Union{} : eltype(u0)).(b)     # rounded once
    end
    if u0 !== nothing
        E = eltype(u0); own = similar(u0, float(E) === E ? E : float(promote_type(E, eltype(b)))); own .= u0; u0 = own
    end
    prob = SciMLBase.remake(prob; prob.A, b, u0)     # it copies an `A` or `b` that it is not given
    return invoke(SciMLBase.init, Tuple{LinearSolve.LinearProblem, LinearSolve.AbstractKrylovSubspaceMethod, typeof.(args)...}, prob, alg, args...; kwargs...)
end
LinearSolve.init_cacheval(::MultigridCGAlgorithm, A, b, u, Pl, Pr, maxiters::Int, abstol, reltol, verbose, assumptions) = workspace(hierarchy(A), b, u)
LinearSolve.update_tolerances_internal!(cache, ::MultigridCGAlgorithm, abstol, reltol) = nothing     # read at every solve

# The operator is its own adjoint. LinearSolve.jl would solve in another cache and round the result into `cache.u` unchecked.
const MultigridCGCache = LinearSolve.LinearCache{<:Any, <:Any, <:Any, <:Any, MultigridCGAlgorithm}
SciMLBase.solve!(cache::MultigridCGCache; adjoint::Bool = false, kwargs...) = SciMLBase.solve!(cache, cache.alg; kwargs...)

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::MultigridCGAlgorithm; kwargs...)
    H = hierarchy(cache.A); (; abstol, reltol, maxiters, verbose) = cache
    cache.u === cache.cacheval.u || (cache.u = copy(cache.u))     # assigned by the caller
    if cache.isfresh
        length(cache.cacheval.x) == size(H, 1) || (cache.cacheval = workspace(H, cache.b, cache.u))
        cache.isfresh = false
    end
    (; u, iterations, residual, converged, failed) = VoxelMultigrid.solve!(
        cache.u, cache.b, H, cache.cacheval; abstol, reltol, maxiters, verbose = verbosity_to_int(verbose.KrylovJL_verbosity)
    )
    cache.u = u; cache.cacheval = merge(cache.cacheval, (; u))
    retcode = if converged
        ReturnCode.Success
    elseif failed
        @SciMLMessage(lazy"MultigridCG failed after $iterations iterations: the coefficients, `b` or the tolerance are not finite, or conjugate gradients broke down. Is the operator positive semidefinite?", verbose, :solver_failure)
        ReturnCode.Failure
    elseif iterations >= maxiters
        @SciMLMessage(lazy"MultigridCG reached the maximum of $iterations iterations at a residual norm of $residual", verbose, :max_iters)
        ReturnCode.MaxIters
    else
        @SciMLMessage(lazy"MultigridCG stalled at a residual norm of $residual after $iterations iterations. Is every field held somewhere, by a fixed value or an exchange, and the operator positive semidefinite?", verbose, :convergence_failure)
        ReturnCode.Stalled
    end
    return SciMLBase.build_linear_solution(alg, cache.u, Ref(residual), cache; retcode, iters = iterations)
end

end
