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
    L = linear_operator(diffusion(ones(n))); @test run(L, [b[1]; NaN; b[3:end]]).retcode == ReturnCode.Failure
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

"One voxel without diffusion, so the operator is `diag` and the shifts."
one_voxel(diag; free = one.(diag), shifts = Tuple{typeof(diag), Float64}[]) = hierarchy([(DiffusionLaw(), [1], zeros(eltype(diag), 1, 1, 1))], (1, 1, 1), diag, free; shifts)

@testset "lengths that do not match" begin
    L = linear_operator(diffusion(ones(8, 8, 8))); m = size(L, 1)
    for b in ([1.0], ones(m - 1), ones(m + 1))
        @test_throws DimensionMismatch solve(LinearProblem(L, b), MultigridCG())
    end
    @test_throws DimensionMismatch solve(LinearProblem(L, ones(m); u0 = [1.0]), MultigridCG())
    flat = solve(LinearProblem(L, ones(m)), MultigridCG()); @test solve(LinearProblem(L, ones(9, 9, 9, 1)), MultigridCG()).u == flat.u
    for b in (ones(m), ones(9, 9, 9, 1))         # a guess in the shape of the grid gives a solution in that shape
        grid = solve(LinearProblem(L, b; u0 = zeros(9, 9, 9, 1)), MultigridCG())
        @test grid.retcode == ReturnCode.Success && size(grid.u) == (9, 9, 9, 1) && vec(grid.u) == flat.u
    end
end

@testset "complex numbers are rejected" begin
    L = linear_operator(diffusion(ones(8, 8, 8))); b = ones(size(L, 1))
    for (b, u0) in ((b .+ 1im, nothing), (complex(b), nothing), (b, complex(b)))
        @test_throws ArgumentError solve(LinearProblem(L, b; u0), MultigridCG())
    end
end

@testset "arrays of the caller are not written into, $name" for (name, share) in (
        ("the same array", b -> (b, b)), ("a view", b -> (b, view(b, :))), ("both views", b -> (view(b, :), view(b, :))),
        ("the shape of the grid", b -> (b, reshape(b, 2, 2, 2, 1))), ("a wrapper", b -> (b, PermutedDimsArray(reshape(b, 2, 2, 2, 1), (1, 2, 3, 4)))),
        ("a view of one number", b -> (b, view(zeros(1), ones(Int, 8)))),
    )
    L = linear_operator(one_voxel(fill(2.0, 2, 2, 2, 1)))
    for kwargs in ((;), (; alias = false))
        b, u0 = share(ones(8)); guess = copy(u0)
        sol = solve(LinearProblem(L, b; u0), MultigridCG(); kwargs...); @test sol.retcode == ReturnCode.Success && vec(sol.u) ≈ fill(0.5, 8) && u0 == guess && all(==(1), b)
    end
    b, u0 = share(ones(8)); cache = init(LinearProblem(L, b; u0), MultigridCG()); own = cache.u; @test cache.A === L && cache.b === b
    for _ in 1:2
        sol = LinearSolve.solve!(cache); @test sol.retcode == ReturnCode.Success && vec(sol.u) ≈ fill(0.5, 8) && sol.u === cache.u === own && all(==(1), b)
    end
    given = fill!(similar(own), 7); cache.u = given; @test vec(LinearSolve.solve!(cache).u) ≈ fill(0.5, 8) && all(==(7), given)
    own = cache.u; b .= 3; @test vec(LinearSolve.solve!(cache).u) ≈ fill(1.5, 8) && cache.u === own          # the cache still follows its load
end

@testset "a solution as the next load" begin
    cache = init(LinearProblem(linear_operator(one_voxel(fill(2.0, 2, 2, 2, 1))), ones(8)), MultigridCG())
    b = LinearSolve.solve!(cache).u; cache.b = b; before = copy(b)
    for _ in 1:2
        @test LinearSolve.solve!(cache).u ≈ fill(0.25, 8) && cache.b === b && b == before
    end
end

@testset "the hierarchy has its own `free`" begin
    free = ones(2, 2, 2, 1); free[1] = 0; L = linear_operator(one_voxel(fill(2.0, 2, 2, 2, 1); free)); b = ones(8)
    free .= 0; @test solve(LinearProblem(L, b), MultigridCG()).u ≈ [0; fill(0.5, 7)]
end

@testset "a guess of $T, a load of $S" for T in (Int, Bool, Rational{Int}), S in (Float64, Float32)
    L = linear_operator(one_voxel(fill(S(2), 2, 2, 2, 1))); sol = solve(LinearProblem(L, ones(S, 8); u0 = zeros(T, 8)), MultigridCG())
    @test sol.retcode == ReturnCode.Success && eltype(sol.u) == S && sol.u ≈ fill(0.5, 8)
    for u0 in (nothing, zeros(T, 8), zeros(S, 8))       # and a load of `T`
        sol = solve(LinearProblem(L, ones(T, 8); u0), MultigridCG(); reltol = 1.0e-10, abstol = 0.0); @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ fill(0.5, 8)
    end
end

@testset "integers that need the number type of the guess" begin
    L = linear_operator(one_voxel(ones(2, 2, 2, 1))); b = fill(2^53 + 1, 8)          # not a Float64
    for load in (b, b .// 1)
        sol = solve(LinearProblem(L, load; u0 = zeros(BigFloat, 8)), MultigridCG()); @test sol.retcode == ReturnCode.Success && norm(b .- sol.u) < 1.0e-20
    end
end

@testset "adjoint solves" begin
    L = linear_operator(one_voxel(ones(Float32, 2, 2, 2, 1))); b = fill(1 + 2.0^-26, 8)          # no Float32 solution is this close
    cache = init(LinearProblem(L, b; u0 = zeros(Float32, 8)), MultigridCG(); reltol = 1.0e-10, abstol = 0.0, verbose = false)
    for _ in 1:2         # on a new cache and on a used one
        sol = LinearSolve.solve!(cache; adjoint = true); @test sol.retcode == ReturnCode.Stalled && sol.resid[] ≈ norm(b .- sol.u)
    end
    L = linear_operator(one_voxel(fill(2.0, 2, 2, 2, 1))); cache = init(LinearProblem(L, ones(8)), MultigridCG())
    b = LinearSolve.solve!(cache).u; cache.b = b; before = copy(b)
    sol = LinearSolve.solve!(cache; adjoint = true); @test sol.retcode == ReturnCode.Success && sol.u ≈ fill(0.25, 8) && cache.b === b && b == before
    given = fill(7.0, 8); LinearSolve.reinit!(cache; b = ones(8), u = given)
    @test LinearSolve.solve!(cache; adjoint = true).u ≈ fill(0.5, 8) && all(==(7), given)
    @test solve(LinearProblem(adjoint(L), ones(8)), MultigridCG()).u ≈ fill(0.5, 8)
end

@testset "copies of the operator" begin
    H = one_voxel(fill(2.0, 2, 2, 2, 1)); L = linear_operator(H)
    same, own = (init(LinearProblem(A, ones(8)), MultigridCG()) for A in (copy(L), deepcopy(L)))
    update_hierarchy!(H; diag = fill(4.0, 2, 2, 2, 1))
    @test LinearSolve.solve!(same).u ≈ fill(0.25, 8) && LinearSolve.solve!(own).u ≈ fill(0.5, 8)
end

# Before 0.10.10 Krylov.jl also stopped at a residual of `eps`, whatever the tolerance, in the norm of the preconditioner.
@testset "strong coefficients make that norm small" begin
    nodes = (9, 9, 9, 1); w = zeros(Float32, nodes); w[1:2] .= 1; e = zeros(Float32, 9^3); e[1] = 1
    H = hierarchy([(DiffusionLaw(), [1], zeros(Float32, 8, 8, 8))], 1 ./ (8, 8, 8), fill(1.0f20, nodes), ones(Float32, nodes); shifts = [(w, 1.0e21)])
    sol = solve(LinearProblem(linear_operator(H), e), MultigridCG(); reltol = 1.0f-4, abstol = 0.0f0)
    @test sol.retcode == ReturnCode.Success && isapprox(sol.u[1:2], [11, -10] ./ 21.0f20; rtol = 1.0e-3)
end

@testset "a rank-one term with weights on fixed dofs" begin
    for n in ((1, 1, 1), (8, 8, 8)), T in (Float64, Float32)     # on one grid and on several
        nodes = (n .+ 1..., 1); free = ones(T, nodes); free[1] = 0; w = ones(T, nodes); k = ones(T, n) .* (n[1] > 1); one_or_film = ones(T, nodes)
        L = linear_operator(hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, one_or_film, free; shifts = [(w, 1.0)]))
        A = Matrix(assemble([(DiffusionLaw(), [1], k)], 1 ./ n, one_or_film, free)); f = Float64.(vec(free)); A .+= f .* f'
        reltol = T == Float64 ? 1.0e-10 : 1.0f-4; b = vec(free)
        sol = solve(LinearProblem(L, b), MultigridCG(); reltol, abstol = zero(T))
        @test sol.retcode == ReturnCode.Success && sol.iters < 20 && norm(A * sol.u - b) <= 1.1reltol * norm(b)
        n == (1, 1, 1) && @test sol.u ≈ b ./ 8
    end
end

@testset "loads and coefficients at the ends of the number range" begin
    small = linear_operator(one_voxel(ones(Float32, 2, 2, 2, 1))); k = wave(Float32, (16, 16, 16), 5); free = clamped(Float32, (17, 17, 17, 1))
    large(c) = linear_operator(diffusion(c .* k)); b = vec(load(Float64, (17, 17, 17, 1)) .* free)
    for scale in (1.0e-280, 1.0e-25, 1.0e25, 1.0e300)
        sol = solve(LinearProblem(small, fill(scale, 8)), MultigridCG(); reltol = 1.0e-8, abstol = 0.0); @test sol.retcode == ReturnCode.Success && sol.u ≈ fill(scale, 8)
        sol = solve(LinearProblem(large(1), scale .* b), MultigridCG(); reltol = 1.0e-8, abstol = 0.0)
        @test sol.retcode == ReturnCode.Success && norm(scale .* b - mul!(zero(b), large(1), sol.u)) <= 1.001e-8 * norm(scale .* b)
    end
    # the tolerance is in the underflow range
    sol = solve(LinearProblem(small, fill(1.0e-300, 8)), MultigridCG(); reltol = 1.0e-8, abstol = 0.0); @test sol.retcode == ReturnCode.Success && sol.u == fill(1.0e-300, 8)
    @test solve(LinearProblem(large(1), 1.0e-300 .* b), MultigridCG(); reltol = 1.0e-8, abstol = 0.0, verbose = false).retcode == ReturnCode.Stalled
    for scale in (1.0f-28, 1.0f-20, 1.0f20, 1.0f30)       # the load and the hierarchy both in Float32
        @test solve(LinearProblem(large(1), scale .* Float32.(b)), MultigridCG(); reltol = 1.0f-4, abstol = 0.0f0).retcode == ReturnCode.Success
        @test solve(LinearProblem(large(scale), Float32.(b)), MultigridCG(); reltol = 1.0f-4, abstol = 0.0f0).retcode == ReturnCode.Success
    end
end

@testset "tolerances in the underflow range are met exactly, $T" for T in (Float32, Float64)
    L = linear_operator(one_voxel(ones(T, 2, 2, 2, 1))); unit = nextfloat(zero(T)); b = zeros(T, 8); b[1:2] .= 6000unit
    below(n) = [b[1:n] .- unit; b[(n + 1):end]]          # `n` entries are off by the smallest number
    # a target of 0.8 units, a residual of 1.4 units, and a tolerance of 0.6 units that LinearSolve.jl rounds to 1
    for (n, reltol, abstol) in ((1, 1.0e-4, 0.0), (2, 0.0, unit), (1, 0.0, 0.6 * big(unit)))
        sol = solve(LinearProblem(L, b; u0 = below(n)), MultigridCG(); reltol, abstol); @test sol.retcode == ReturnCode.Success && sol.u == b
    end
    cut = solve(LinearProblem(L, b; u0 = below(1)), MultigridCG(); reltol = 0.0, abstol = unit, maxiters = 0, verbose = false); @test cut.retcode == ReturnCode.MaxIters
end

@testset "the tolerance does not allocate" begin
    function allocated(T)
        cache = init(LinearProblem(linear_operator(one_voxel(ones(T, 2, 2, 2, 1))), ones(T, 8)), MultigridCG()); LinearSolve.solve!(cache)
        return minimum(_ -> (@allocated LinearSolve.solve!(cache)), 1:5)          # no iterations
    end
    @test allocated(Float64) < allocated(Float32) + 100
end

@testset "what is on fixed dofs is not read" begin
    n = (8, 8, 8); L = linear_operator(diffusion(ones(n))); free = clamped(Float64, (9, 9, 9, 1)); b = vec(load(Float64, (9, 9, 9, 1))); fixed = findall(iszero, vec(free))
    clean = solve(LinearProblem(L, b), MultigridCG(); reltol = 1.0e-10)
    for value in (NaN, Inf, floatmax())
        bad = copy(b); bad[fixed[2:3]] .= value; u0 = zero(b); u0[fixed[4]] = value
        sol = solve(LinearProblem(L, bad; u0), MultigridCG(); reltol = 1.0e-10); @test sol.retcode == ReturnCode.Success && sol.u == clean.u
    end
end

@testset "operators that are not positive semidefinite" begin
    for L in linear_operator.((diffusion(fill(-1.0, 16, 16, 16)), diffusion(fill(-1.0, 3, 3, 3)), one_voxel(fill(-1.0, 2, 2, 2, 1)), one_voxel(reshape([1.0, -1, 1, -1, 1, -1, 1, -1], 2, 2, 2, 1))))
        b = load(Float64, (size(L, 1), 1, 1, 1))[:]; sol = solve(LinearProblem(L, b), MultigridCG(); reltol = 1.0e-8, abstol = 0.0, maxiters = 100, verbose = false)
        @test sol.retcode in (ReturnCode.Failure, ReturnCode.Stalled, ReturnCode.MaxIters) && all(isfinite, sol.u)
    end
    # conjugate gradients break down in their first iteration, after the step
    film = fill(1 / 512, 9, 9, 9, 1); film[1:4, :, :, :] .= -300 / 512; H = hierarchy([(DiffusionLaw(), [1], ones(8, 8, 8))], (1, 1, 1) ./ 8, film, one.(film))
    sol = solve(LinearProblem(linear_operator(H), sin.(1.7 .* (1:(9^3)))), MultigridCG(); reltol = 1.0e-12, abstol = 0.0, maxiters = 1, verbose = false)
    @test sol.retcode == ReturnCode.Failure && !iszero(sol.u) && sol.iters == 1
end

@testset "a second try from zero does not lose the better solution" begin
    nodes = (9, 9, 9, 1); L = linear_operator(diffusion(ones(8, 8, 8); free = ones(nodes))); b = sin.(1.7 .* (1:(9^3)))          # not balanced
    run(maxiters; kwargs...) = solve(LinearProblem(L, b; kwargs...), MultigridCG(); reltol = 1.0e-8, abstol = 0.0, maxiters, verbose = false)
    stalled = run(400); tries = [run(maxiters; u0 = stalled.u) for maxiters in 1:80]          # some end early in the second try
    @test all(sol -> sol.resid[] <= stalled.resid[], tries) && all(sol -> isapprox(sol.resid[], left(L, sol.u, b); rtol = 1.0e-6), tries)
end

@testset "a guess with a large part that the operator does not see" begin
    nodes = (17, 17, 17, 1); L = linear_operator(diffusion(ones(16, 16, 16); free = ones(nodes))); b = zeros(17^3); b[1] = 1; b[end] = -1
    sol = solve(LinearProblem(L, b; u0 = fill(1.0e14, 17^3)), MultigridCG(); reltol = 1.0e-8, abstol = 0.0)
    @test sol.retcode == ReturnCode.Success && left(L, sol.u, b) <= 1.0e-8 * norm(b)
    # as a cache has it after a load without a solution
    cache = init(LinearProblem(L, [2; b[2:end]]), MultigridCG(); reltol = 1.0e-8, abstol = 0.0, maxiters = 400, verbose = false)
    @test LinearSolve.solve!(cache).retcode != ReturnCode.Success
    cache.b = b; @test LinearSolve.solve!(cache).retcode == ReturnCode.Success && left(L, cache.u, b) <= 1.0e-8 * norm(b)
end
