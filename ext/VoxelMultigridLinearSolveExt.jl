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
    float(eltype(u)) === eltype(u) || throw(ArgumentError(lazy"the solution is written into `u0`, which cannot hold it as $(eltype(u)): give `u0` a floating-point type"))
    rhs = vec(similar(H.levels[1].diag)); x = similar(rhs, W)
    return (; krylov = CgWorkspace(H, rhs), rhs, x, load = similar(x), left = similar(x))
end
LinearSolve.init_cacheval(::MultigridCGAlgorithm, A, b, u, Pl, Pr, maxiters::Int, abstol, reltol, verbose, assumptions) = workspace(hierarchy(A), b, u)
LinearSolve.update_tolerances_internal!(cache, ::MultigridCGAlgorithm, abstol, reltol) = nothing     # read at every solve

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::MultigridCGAlgorithm; kwargs...)
    H = hierarchy(cache.A); (; abstol, reltol, maxiters, verbose) = cache
    if cache.isfresh
        length(cache.cacheval.x) == size(H, 1) || (cache.cacheval = workspace(H, cache.b, cache.u))
        cache.isfresh = false
    end
    (; u, iterations, residual, converged, failed) = VoxelMultigrid.solve!(
        cache.u, cache.b, H, cache.cacheval; abstol, reltol, maxiters, verbose = verbosity_to_int(verbose.KrylovJL_verbosity)
    )
    cache.u = u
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
