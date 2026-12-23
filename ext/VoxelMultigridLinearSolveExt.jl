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

workspace(H) = (x = vec(similar(H.levels[1].diag)); (; krylov = CgWorkspace(H, x), x, load = similar(x), left = similar(x)))
LinearSolve.init_cacheval(::MultigridCGAlgorithm, A, b, u, Pl, Pr, maxiters::Int, abstol, reltol, verbose, assumptions) = workspace(hierarchy(A))
LinearSolve.update_tolerances_internal!(cache, ::MultigridCGAlgorithm, abstol, reltol) = nothing     # read at every solve

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::MultigridCGAlgorithm; kwargs...)
    H = hierarchy(cache.A); (; abstol, reltol, maxiters, verbose) = cache
    if cache.isfresh
        length(cache.cacheval.x) == size(H, 1) || (cache.cacheval = workspace(H))
        cache.isfresh = false
    end
    (; iterations, residual, converged, broke_down) = VoxelMultigrid.solve!(
        cache.u, cache.b, H, cache.cacheval; abstol, reltol, maxiters, verbose = verbosity_to_int(verbose.KrylovJL_verbosity)
    )
    retcode = if converged
        ReturnCode.Success
    elseif broke_down || !isfinite(residual)
        @SciMLMessage(lazy"MultigridCG failed after $iterations iterations: the coefficients or `b` are not finite, or the operator is not positive semidefinite", verbose, :solver_failure)
        ReturnCode.Failure
    elseif iterations >= maxiters
        @SciMLMessage(lazy"MultigridCG reached the maximum of $iterations iterations at a residual norm of $residual", verbose, :max_iters)
        ReturnCode.MaxIters
    else
        @SciMLMessage(lazy"MultigridCG stalled at a residual norm of $residual after $iterations iterations. Is every field held somewhere, by a fixed value or an exchange?", verbose, :convergence_failure)
        ReturnCode.Stalled
    end
    return SciMLBase.build_linear_solution(alg, cache.u, Ref(residual), cache; retcode, iters = iterations)
end

end
