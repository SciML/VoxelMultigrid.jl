using Test, LinearAlgebra, VoxelMultigrid
import LinearSolve, SciMLOperators
using LinearSolve: LinearProblem, ReturnCode, init, solve

wave(T, n, a) = T[1 + 0.9 * sin(a * i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + a) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
load(T, nodes) = T[sin(i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)]
clamped(T, nodes) = (free = ones(T, nodes); free[1, :, :, :] .= 0; free)
diffusion(k; free = clamped(eltype(k), (size(k) .+ 1..., 1))) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ size(k), zero(free), free)
"The norm of the residual, computed from the operator alone."
left(A, x, b) = norm(b - A * x)

@testset "same answer as a direct solve, $T, $(nameof(typeof(law)))" for T in (Float64, Float32), (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3))
    n = (12, 6, 10); h = (0.1, 0.1, 0.12); nodes = (n .+ 1..., F); free = clamped(T, nodes); k = wave(T, n, 5); terms = [(law, collect(1:F), k)]
    L = linear_operator(hierarchy(terms, h, zeros(T, nodes), free)); b = vec(load(T, nodes) .* free); reltol = T == Float64 ? 1.0e-10 : 1.0f-4
    sol = solve(LinearProblem(L, b), MultigridCG(); reltol, abstol = zero(T))
    @test sol.retcode == ReturnCode.Success && 0 < sol.iters < 25
    @test left(L, sol.u, b) <= reltol * norm(b) && isapprox(sol.resid[], left(L, sol.u, b); rtol = 0.1)
    @test sol.u ≈ Symmetric(Matrix(assemble(terms, h, zeros(nodes), free))) \ Float64.(b) rtol = 100reltol
    adjoint = LinearSolve.solve!(init(LinearProblem(L, b), MultigridCG(); reltol, abstol = zero(T)); adjoint = true)
    @test adjoint.retcode == ReturnCode.Success && isapprox(adjoint.u, sol.u; rtol = 100reltol)
end

@testset "a load that no solution balances, $T, $n cells per side" for T in (Float64, Float32), n in (8, 16, 32)
    nodes = (n + 1, n + 1, n + 1, 1); L = linear_operator(diffusion(ones(T, n, n, n); free = ones(T, nodes)))
    b = zeros(T, nodes); b[1, 1, 1, 1] = 1; b[end, end, end, 1] = -1; reltol = T == Float64 ? 1.0e-8 : 1.0f-4; b = vec(b)
    sol = solve(LinearProblem(L, b), MultigridCG(); reltol, abstol = zero(T))
    @test sol.retcode == ReturnCode.Success && left(L, sol.u, b) <= reltol * norm(b)
    b[1] = 2            # more goes in than comes out
    sol = solve(LinearProblem(L, b), MultigridCG(); reltol, abstol = zero(T), maxiters = 400, verbose = false)
    @test sol.retcode in (ReturnCode.Stalled, ReturnCode.MaxIters) && all(isfinite, sol.u)
    @test sol.resid[] > reltol * norm(b) && isapprox(sol.resid[], left(L, sol.u, b); rtol = 0.1)
end

@testset "tolerances and maxiters" begin
    n = (16, 16, 16); L = linear_operator(diffusion(wave(Float64, n, 5))); b = vec(load(Float64, (17, 17, 17, 1)) .* clamped(Float64, (17, 17, 17, 1)))
    run(; kwargs...) = solve(LinearProblem(L, b), MultigridCG(); verbose = false, kwargs...)
    loose, tight = run(reltol = 1.0e-2, abstol = 0.0), run(reltol = 1.0e-12, abstol = 0.0)
    @test loose.retcode == tight.retcode == ReturnCode.Success && loose.iters < tight.iters && left(L, tight.u, b) <= 1.0e-12 * norm(b)
    absolute = run(reltol = 0.0, abstol = 1.0e-6)
    @test absolute.retcode == ReturnCode.Success && left(L, absolute.u, b) <= 1.0e-6 && absolute.iters < tight.iters
    @test left(L, run().u, b) <= sqrt(eps()) * (1 + norm(b))      # LinearSolve.jl's defaults
    exact = run(reltol = 1.0e-12, abstol = 0.0, maxiters = tight.iters); @test exact.retcode == ReturnCode.Success && exact.iters == tight.iters
    for maxiters in (0, 1, tight.iters - 1)
        cut = run(; reltol = 1.0e-12, abstol = 0.0, maxiters); @test cut.retcode == ReturnCode.MaxIters && cut.iters == maxiters
    end
    beyond = run(reltol = 1.0e-20, abstol = 0.0); @test beyond.retcode == ReturnCode.Stalled && left(L, beyond.u, b) < 1.0e-12 * norm(b)
    @test run(maxiters = 0).resid[] == norm(b)
    # `u0` is where the solve starts, unless it is worse than zero
    from(u0) = solve(LinearProblem(L, b; u0), MultigridCG(); reltol = 1.0e-8, abstol = 0.0)
    @test from(copy(tight.u)).iters == 0
    for bad in (fill(NaN, length(b)), 1.0e12 .* b)
        sol = from(bad); @test sol.retcode == ReturnCode.Success && sol.iters == from(zero(b)).iters
    end
    empty = solve(LinearProblem(L, zero(b); u0 = copy(b)), MultigridCG()); @test empty.retcode == ReturnCode.Success && iszero(empty.u) && empty.iters == 0
end

@testset "messages follow `verbose`" begin
    n = (8, 8, 8); b = ones(9^3); L = linear_operator(diffusion(ones(n))); run(L; kwargs...) = solve(LinearProblem(L, b), MultigridCG(); kwargs...)
    singular = linear_operator(diffusion(ones(n); free = ones(9, 9, 9, 1)))
    @test_logs run(L)
    @test_logs (:warn, r"maximum of 1 iterations") run(L; maxiters = 1)
    @test_logs (:warn, r"stalled|maximum") run(singular; maxiters = 400)
    @test_logs (:warn, r"not finite") run(linear_operator(diffusion(fill(NaN, n))))
    @test_logs run(singular; verbose = false, maxiters = 400)
end

@testset "one cache, $T" for T in (Float64, Float32)
    n = (16, 16, 16); nodes = (n .+ 1..., 3); free = clamped(T, nodes); b = vec(load(T, nodes) .* free); k = wave(T, n, 5)
    build(k) = hierarchy([(ElasticLaw(0.3), [1, 2, 3], k)], 1 ./ n, zeros(T, nodes), free)
    H = build(k); L = linear_operator(H; update_func! = (H, u, p, t) -> update_hierarchy!(H, (p,)), p = k)
    reltol = T == Float64 ? 1.0e-10 : 1.0f-4
    cache = init(LinearProblem(L, copy(b)), MultigridCG(); reltol, abstol = zero(T), verbose = false); storage = cache.cacheval
    @test hierarchy(cache.A) === H
    # against a direct look at a new operator, which shares nothing with the cache
    function check(k, b)
        sol = LinearSolve.solve!(cache)
        return sol.retcode == ReturnCode.Success && left(linear_operator(build(k)), sol.u, b) <= 1.1f0 * reltol * norm(b)
    end
    @test check(k, b)
    @test LinearSolve.solve!(cache).iters == 0                       # nothing changed, and it starts from the solution
    cache.b = 2 .* reverse(b) .* vec(free); @test check(k, cache.b)
    cache.b = b; soft = [i <= 8 ? T(1.0e-3) : T(1) for i in 1:16, _ in 1:16, _ in 1:16]
    update_hierarchy!(H, (soft,)); @test check(soft, b) && LinearSolve.solve!(cache).iters == 0
    SciMLOperators.update_coefficients!(cache.A, nothing, T(7) .* k, zero(T)); @test check(T(7) .* k, b)
    cache.A = SciMLOperators.update_coefficients(L, nothing, soft, zero(T)); @test hierarchy(cache.A) !== H && check(soft, b)
    cache.A = L; @test check(T(7) .* k, b)
    # a failure does not reach the solves after it
    bad = copy(k); bad[3, 4, 5] = NaN; update_hierarchy!(H, (bad,))
    sol = LinearSolve.solve!(cache); @test sol.retcode == ReturnCode.Failure && !isfinite(sol.resid[])
    update_hierarchy!(H, (k,)); @test check(k, b)
    cache.b = fill(T(Inf), length(b)); @test LinearSolve.solve!(cache).retcode == ReturnCode.Failure
    cache.b = b; @test check(k, b) && cache.cacheval === storage
    LinearSolve.update_tolerances!(cache; reltol = T(1.0e-2)); fill!(cache.u, 0); loose = LinearSolve.solve!(cache)
    @test loose.retcode == ReturnCode.Success && reltol * norm(b) < loose.resid[] <= T(1.0e-2) * norm(b)
end

@testset "an operator of another size in the cache" begin
    cache = init(LinearProblem(linear_operator(diffusion(ones(8, 8, 8))), ones(9^3)), MultigridCG())
    @test LinearSolve.solve!(cache).retcode == ReturnCode.Success
    L = linear_operator(diffusion(ones(10, 8, 8))); b = vec(clamped(Float64, (11, 9, 9, 1)))
    cache.A = L; cache.b = b; cache.u = zero(b); sol = LinearSolve.solve!(cache)
    @test sol.retcode == ReturnCode.Success && left(L, sol.u, b) <= sqrt(eps()) * (1 + norm(b))
end

@testset "failures are reported, not thrown" begin
    n = (16, 16, 16); b = ones(17^3); run(L, b = b) = solve(LinearProblem(L, b), MultigridCG(); verbose = false, maxiters = 200)
    negative = run(linear_operator(diffusion(fill(-1.0, n)))); @test negative.retcode == ReturnCode.Failure && all(isfinite, negative.u)
    @test run(linear_operator(diffusion(fill(Inf, n)))).retcode == ReturnCode.Failure
    L = linear_operator(diffusion(ones(n))); @test run(L, [NaN; b[2:end]]).retcode == ReturnCode.Failure
    @test_throws ArgumentError run(Matrix(1.0I, 17^3, 17^3))
    @test_throws ArgumentError run(2.0 * L)             # not the operator of the hierarchy
    @test_throws ArgumentError hierarchy(2.0 * L)
end

@testset "fixed dofs take no part, as in `solve!`" begin
    n = (8, 8, 8); H = diffusion(wave(Float64, n, 5)); L = linear_operator(H); free = vec(clamped(Float64, (9, 9, 9, 1))); b = vec(load(Float64, (9, 9, 9, 1)))
    run(b) = solve(LinearProblem(L, b), MultigridCG(); reltol = 1.0e-10, abstol = 0.0)
    given = copy(b); sol = run(given); @test sol.retcode == ReturnCode.Success && sol.u == run(b .* free).u && given == b
    @test iszero(sol.u[free .== 0]); u = zeros(9, 9, 9, 1); solve!(u, reshape(b, 9, 9, 9, 1), H; tol = 1.0e-10); @test sol.u ≈ vec(u) rtol = 1.0e-8
end

@testset "a load, residual or tolerance that is not finite" begin
    n = (8, 8, 8); nodes = (9, 9, 9, 1); L = linear_operator(diffusion(ones(n))); b = vec(clamped(Float64, nodes))
    run(b; kwargs...) = solve(LinearProblem(L, b), MultigridCG(); verbose = false, kwargs...)
    for value in (Inf, -Inf, NaN, floatmax()), tolerances in ((; reltol = 1.0e-8), (; reltol = 0.0, abstol = 1.0), (; reltol = 1.0e-8, abstol = 0.0))
        bad = copy(b); bad[2:4] .= value       # on free dofs only, finite elsewhere; `norm` of the last overflows
        @test run(bad; tolerances...).retcode == ReturnCode.Failure
        @test_throws VoxelSolveError solve!(zeros(nodes), reshape(bad, nodes), hierarchy(L))
    end
    @test run(b; abstol = Inf).retcode == run(b; reltol = NaN).retcode == ReturnCode.Failure
end

@testset "number types of the load and the hierarchy differ" begin
    # the identity in Float32, and a load and a guess that agree once rounded to it
    H = hierarchy([(DiffusionLaw(), [1], zeros(Float32, 1, 1, 1))], (1, 1, 1), ones(Float32, 2, 2, 2, 1), ones(Float32, 2, 2, 2, 1))
    b = fill(1 + 2.0^-26, 8); sol = solve(LinearProblem(linear_operator(H), b; u0 = ones(8)), MultigridCG(); reltol = 1.0e-10, abstol = 0.0)
    @test sol.retcode == ReturnCode.Success && norm(b - sol.u) <= 1.0e-10 * norm(b)
    narrow = solve(LinearProblem(linear_operator(H), b; u0 = ones(Float32, 8)), MultigridCG(); reltol = 1.0e-10, abstol = 0.0, verbose = false)
    @test narrow.retcode == ReturnCode.Stalled && narrow.resid[] ≈ norm(b .- 1)      # Float32 cannot hold the solution
    n = (16, 16, 16); nodes = (17, 17, 17, 1)
    for (T, S, reltol) in ((Float64, Float32, 1.0e-4), (Float32, Float64, 1.0e-4), (Float32, Float64, 1.0e-10))
        L = linear_operator(diffusion(wave(T, n, 5))); b = vec(load(S, nodes) .* clamped(S, nodes))
        sol = solve(LinearProblem(L, b), MultigridCG(); reltol, abstol = 0.0)
        wide = mul!(zeros(length(b)), L, Float64.(sol.u))
        @test sol.retcode == ReturnCode.Success && eltype(sol.u) == S && norm(b - wide) <= reltol * norm(b) * (1 + 1.0e-6)
    end
end
