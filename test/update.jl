using Test, LinearAlgebra, VoxelMultigrid
import LinearSolve, SciMLOperators

wave(T, n, a) = T[1 + 0.9 * sin(a * i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + a) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
load(T, nodes) = T[sin(i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)]
clamped(T, nodes) = (free = ones(T, nodes); free[1, :, :, :] .= 0; free)
face(T, nodes, i, value) = (w = zeros(T, nodes); w[i, :, :, :] .= value; w)

"Every coefficient-dependent array of `H` agrees with the one in `G`, to rounding."
function same_hierarchy(H, G)
    close_to(a, b) = isapprox(a, b; rtol = 100eps(eltype(b)))
    return length(H.levels) == length(G.levels) && close_to(H.coarse, G.coarse) && all(zip(H.levels, G.levels)) do (a, b)
        close_to(a.diag, b.diag) && close_to(a.dinv, b.dinv) && all(close_to(s.k, t.k) for (s, t) in zip(a.terms, b.terms))
    end
end

@testset "an updated hierarchy is a new one, $T, $n, $(nameof(typeof(law)))" for T in (Float64, Float32),
        n in ((8, 8, 8), (12, 6, 10), (5, 3, 3)), (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3))

    h = (0.1, 0.1, 0.12); nodes = (n .+ 1..., F); fields = collect(1:F); free = clamped(T, nodes)
    terms(k, c) = F == 1 ? [(law, fields, k), (ExchangeLaw(), [1], c)] : [(law, fields, k)]
    old = (wave(T, n, 5), fill(T(2), n)); new = (wave(T, n, 2) .* 30, fill(T(0.1), n))
    film, w = face(T, nodes, n[1] + 1, 0.3), face(T, nodes, 2, 0.01)
    H = hierarchy(terms(old...), h, zeros(T, nodes), free; shifts = [(face(T, nodes, 3, 0.02), 4.0)])
    inputs = deepcopy((new, film, w))
    @test update_hierarchy!(H, F == 1 ? new : new[1:1]; diag = film, shifts = [(w, 2.0)]) === H
    G = hierarchy(terms(new...), h, film, free; shifts = [(w, 2.0)])
    @test same_hierarchy(H, G)
    b = load(T, nodes) .* free; tol = T == Float64 ? 1.0e-10 : 1.0e-5
    u, v = zeros(T, nodes), zeros(T, nodes)
    @test solve!(u, b, H; tol) == solve!(v, b, G; tol)
    @test u ≈ v rtol = 100tol
    # against a direct solve, which shares nothing with the levels
    A = Matrix(assemble(terms(new...), h, film, free)); s = Float64.(vec(w .* free)); A .+= 2 .* s .* s'
    @test vec(u) ≈ A \ Float64.(vec(b)) rtol = T == Float64 ? 1.0e-6 : 1.0e-2
    # each coefficient alone, back to where it started, without touching the caller's arrays
    update_hierarchy!(H, F == 1 ? old : old[1:1]); update_hierarchy!(H; diag = zeros(T, nodes)); update_hierarchy!(H; shifts = [(face(T, nodes, 3, 0.02), 4.0)])
    @test same_hierarchy(H, hierarchy(terms(old...), h, zeros(T, nodes), free; shifts = [(face(T, nodes, 3, 0.02), 4.0)]))
    @test (new, film, w) == inputs
end

@testset "singular coarse problem, $T, $n" for T in (Float64, Float32), n in ((16, 16, 16), (3, 3, 3))
    h = 1 ./ n; nodes = (n .+ 1..., 1); terms(k) = [(DiffusionLaw(), [1], k)]; all_free = ones(T, nodes); none = zeros(T, nodes)
    b = zeros(T, nodes); b[1, 1, 1, 1] = 1; b[end, end, end, 1] = -1; tol = T == Float64 ? 1.0e-8 : 1.0e-4; k = wave(T, n, 3)
    solution(H) = (u = zeros(T, nodes); solve!(u, b, H; tol); u .- sum(u) / length(u))
    H = hierarchy(terms(ones(T, n)), h, none, all_free); G = hierarchy(terms(k), h, none, all_free)
    @test solution(update_hierarchy!(H, [k])) ≈ solution(G) rtol = 100tol
    # singular to held by a film and back: the inverse goes from the eigenvalue route to Cholesky and back
    film = face(T, nodes, 1, 0.1)
    update_hierarchy!(H; diag = film); @test same_hierarchy(H, hierarchy(terms(k), h, film, all_free))
    @test solution(update_hierarchy!(H; diag = none)) ≈ solution(G) rtol = 100tol
end

@testset "an update does not build the levels again" begin
    for (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3))
        n = (32, 32, 32); nodes = (n .+ 1..., F); k = wave(Float64, n, 2); terms = [(law, collect(1:F), k)]; none = zeros(nodes); free = clamped(Float64, nodes)
        build() = hierarchy(terms, 1 ./ n, none, free)
        H = build(); arrays = map(l -> (l.diag, l.dinv, l.terms[1].k), H.levels); coarse = H.coarse; ks = (k,)
        update_hierarchy!(H, ks; diag = none)
        # what is left are the tasks of the threaded kernels
        @test (@allocated update_hierarchy!(H, ks; diag = none)) < 20_000 + 10_000 * Threads.nthreads()
        @test (@allocated build()) > 1_000_000
        @test all(map((l, a) -> l.diag === a[1] && l.dinv === a[2] && l.terms[1].k === a[3], H.levels, arrays)) && H.coarse === coarse
    end
end

@testset "wrong sizes leave the hierarchy alone" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); k = wave(Float64, n, 5); free = clamped(Float64, nodes)
    H = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(nodes), free); before = deepcopy(H)
    @test_throws DimensionMismatch update_hierarchy!(H, [k, k])
    @test_throws DimensionMismatch update_hierarchy!(H, [ones(9, 8, 8)])
    @test_throws DimensionMismatch update_hierarchy!(H, [2k]; diag = ones(8, 9, 9, 1))
    @test_throws DimensionMismatch update_hierarchy!(H, [2k]; shifts = [(free, 1.0)])
    @test same_hierarchy(H, before)
end

@testset "a value that does not convert leaves the hierarchy alone" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); k = wave(Float64, n, 5); free = clamped(Float64, nodes); w = face(Float64, nodes, 2, 0.01)
    terms(k, c) = [(DiffusionLaw(), [1], k), (ExchangeLaw(), [1], c)]
    H = hierarchy(terms(k, ones(Int, n)), 1 ./ n, zeros(nodes), free; shifts = [(w, 1.0)]); before = deepcopy(H)
    @test same_hierarchy(update_hierarchy!(H, [2k, fill(0.5, n)]), hierarchy(terms(2k, fill(0.5, n)), 1 ./ n, zeros(nodes), free; shifts = [(w, 1.0)]))    # built with integers
    update_hierarchy!(H, [k, ones(Int, n)]); @test same_hierarchy(H, before)
    @test_throws InexactError update_hierarchy!(H, [2k, fill(1.0im, n)])
    @test_throws InexactError update_hierarchy!(H, [2k, ones(n)]; diag = fill(1.0im, nodes))
    @test_throws InexactError update_hierarchy!(H, [2k, ones(n)]; diag = ones(nodes), shifts = [(2w, 1.0im)])
    @test_throws MethodError update_hierarchy!(H, [2k, Union{Missing, Float64}[missing for _ in CartesianIndices(n)]])
    @test all(a.k == b.k for (l, m) in zip(H.levels, before.levels) for (a, b) in zip(l.terms, m.terms))
    @test H.shifts == before.shifts && H.levels[1].diag == before.levels[1].diag && H.coarse == before.coarse
end

# A last pivot of some 1e-7 that is all rounding passes for a held mode here, and the inverse of 1e14 is useless in Float32.
@testset "singular on a single grid in Float32" begin
    n = (5, 5, 5); nodes = (n .+ 1..., 1); b = zeros(Float32, nodes); b[1] = 1; b[end] = -1
    H = hierarchy([(DiffusionLaw(), [1], ones(Float32, n))], 1 ./ n, zeros(Float32, nodes), ones(Float32, nodes))
    @test_broken solve!(zeros(Float32, nodes), b, H; tol = 1.0e-4) < 10
end

@testset "badly scaled but held modes on the coarsest grid" begin
    # two fields that do not touch, one far weaker than the other
    for T in (Float64, Float32)
        nodes = (2, 2, 2, 2); b = zeros(T, nodes); b[:, :, :, 2] .= 1; terms(c) = [(ExchangeLaw(), [1], ones(T, 1, 1, 1)), (ExchangeLaw(), [2], fill(T(c), 1, 1, 1))]
        build(c) = hierarchy(terms(c), (1, 1, 1), zeros(T, nodes), ones(T, nodes))
        for H in (build(4.0e-13), update_hierarchy!(build(1), last.(terms(4.0e-13))))
            u = zeros(T, nodes); @test solve!(u, b, H; tol = T == Float64 ? 1.0e-8 : 1.0e-4) <= 2
            @test 4.0e-13 .* u[:, :, :, 2] ≈ fill(T(8), 2, 2, 2) rtol = 1.0e-3        # a corner's share of a unit voxel is 1/8
        end
    end
    # two nodes under a rank-one term far stronger than their diagonal
    nodes = (2, 2, 2, 1); free = zeros(nodes); free[1:2] .= 1; b = zeros(nodes); b[1:2] = [1, -1]
    build(g) = hierarchy([(DiffusionLaw(), [1], zeros(1, 1, 1))], (1, 1, 1), ones(nodes), free; shifts = [(free, g)])
    for H in (build(6.0e13), update_hierarchy!(build(1.0); shifts = [(free, 6.0e13)]))
        u = zeros(nodes); solve!(u, b, H); @test u ≈ b rtol = 1.0e-6
    end
end

@testset "properties keep the precision of the hierarchy" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = clamped(Float64, nodes); build(k) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(nodes), free)
    H = build(ones(Float32, n)); tiny = fill(1.0e-50, n)
    @test same_hierarchy(update_hierarchy!(H, [tiny]), build(tiny)) && H.levels[1].terms[1].k == tiny
end

@testset "values that the number type cannot hold" begin
    lost_predicate = VoxelMultigrid.IsLost{Float32}()     # `any` takes it into a GPU kernel, which only a `Function` gets it to do
    @test isbits(lost_predicate) && lost_predicate isa Function
    n = (8, 8, 8); nodes = (n .+ 1..., 1); T = Float32; free = clamped(T, nodes); k = wave(T, n, 5); w = face(T, nodes, 2, 0.01)
    H = hierarchy([(DiffusionLaw(), [1], k), (ExchangeLaw(), [1], k)], 1 ./ n, zeros(T, nodes), free; shifts = [(w, 1.0)]); before = deepcopy(H)
    for lost in (1.0e-48, -1.0e-48, 1.0e40)
        bad(size) = (x = ones(size); x[2, 3, 4] = lost; x)
        @test_throws ArgumentError update_hierarchy!(H, (2k, bad(n)))
        @test_throws ArgumentError update_hierarchy!(H, (2k, 2k); diag = bad(nodes))
        @test_throws ArgumentError update_hierarchy!(H, (2k, 2k); shifts = [(bad(nodes), 1.0)])
    end
    @test_throws ArgumentError update_hierarchy!(H, (2k, 2k); shifts = [(w, big"1e-400")])
    @test all(a.k == b.k for (l, m) in zip(H.levels, before.levels) for (a, b) in zip(l.terms, m.terms)) && H.shifts == before.shifts && H.coarse == before.coarse
    fine = fill(0.1, n); fine[1] = 0; fine[2] = 1.0e-40; new = T.(fine)      # rounding, true zeros and subnormal numbers are no loss
    @test same_hierarchy(update_hierarchy!(H, (fine, fine)), hierarchy([(DiffusionLaw(), [1], new), (ExchangeLaw(), [1], new)], 1 ./ n, zeros(T, nodes), free; shifts = [(w, 1.0)]))
end

@testset "a shift strength outside the range of the hierarchy" begin
    T = Float32
    for n in ((8, 8, 8), (5, 5, 5))     # with coarse grids and without
        nodes = (n .+ 1..., 1); free = clamped(T, nodes); k = wave(T, n, 5); b = load(T, nodes) .* free; side = n[1] + 1
        build(w, g) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(T, nodes), free; shifts = [(face(T, nodes, side, w), g)])
        solution(H) = (u = zeros(T, nodes); solve!(u, b, H; tol = 1.0e-5); u)
        G = build(0.01, 1.0)
        for (w, g) in ((1.0f-23, 1.0e42), (1.0f23, 1.0e-50))     # the same term `g w w'`
            for H in (build(w, g), update_hierarchy!(build(0.01, 2.0); shifts = [(face(T, nodes, side, w), g)]))
                @test same_hierarchy(H, G) && isapprox(solution(H), solution(G); rtol = 1.0f-3)
            end
        end
    end
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = clamped(T, nodes); k = wave(T, n, 5); w = face(T, nodes, 9, 1)
    build(g) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(T, nodes), free; shifts = [(w, g)])
    H = build(1.0); before = deepcopy(H)
    @test_throws ArgumentError build(1.0e42)
    @test_throws ArgumentError update_hierarchy!(H, (2k,); shifts = [(w, 1.0e42)])
    @test same_hierarchy(H, before) && H.shifts == before.shifts
end

@testset "an update from the hierarchy's own arrays" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = clamped(Float64, nodes); a, b = wave(Float64, n, 5), wave(Float64, n, 2); v, w = face(Float64, nodes, 2, 0.01), face(Float64, nodes, 3, 0.02)
    build(a, b, shifts) = hierarchy([(DiffusionLaw(), [1], a), (ExchangeLaw(), [1], b)], 1 ./ n, zeros(nodes), free; shifts)
    H = build(a, b, [(v, 1.0), (w, 2.0)]); swapped = [(w, 2.0), (v, 1.0)]; s, t = H.levels[1].terms
    @test same_hierarchy(update_hierarchy!(H, (t.k, s.k); shifts = reverse(H.shifts)), build(b, a, swapped)) && H.shifts == swapped
    turned = PermutedDimsArray(s.k, (2, 1, 3)); new = copy(turned)
    @test same_hierarchy(update_hierarchy!(H, (turned, view(s.k, :, :, :))), build(new, b, swapped))
end

@testset "rank-one weights without the axis of a single field" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); k = wave(Float64, n, 5); b = load(Float64, nodes); w = face(Float64, nodes, 1, 1 / 81); w3 = w[:, :, :, 1]
    build(w, g) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(nodes), ones(nodes); shifts = [(w, g)])
    solution(H) = (u = zeros(nodes); solve!(u, b, H; tol = 1.0e-10); u)
    G = build(w, 2.0)
    for H in (build(w3, 2.0), update_hierarchy!(build(w3, 1.0); shifts = [(w3, 2.0)]), update_hierarchy!(build(w, 1.0); shifts = [(w3, 2.0)]), update_hierarchy!(build(w3, 1.0); shifts = [(w, 2.0)]))
        @test same_hierarchy(H, G) && isapprox(solution(H), solution(G); rtol = 1.0e-8)
    end
end

@testset "a stiff half held through a weak layer" begin
    n = (5, 5, 5); nodes = (n .+ 1..., 1); free = clamped(Float64, nodes); b = load(Float64, nodes) .* free
    for weak in (1.0e-6, 1.0e-9, 1.0e-11)
        k = ones(n); k[3, :, :] .= weak; u = zeros(nodes)
        @test solve!(u, b, hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(nodes), free); tol = 1.0e-8) <= 10
    end
end

@testset "update_coefficients! of the operator" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = clamped(Float64, nodes); k = wave(Float64, n, 5); x = vec(load(Float64, nodes) .* free)
    build(k) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(nodes), free)
    applied(k) = mul!(similar(x), build(k), x)
    H = build(k); calls = Ref(0)
    scale!(H, u, p, t) = (calls[] += 1; update_hierarchy!(H, (p.scale * (1 + t) .* k,)))
    L = linear_operator(H; update_func! = scale!, p = (; scale = 1.0))
    @test !SciMLOperators.isconstant(L) && SciMLOperators.islinear(L)
    @test SciMLOperators.isconstant(linear_operator(H))
    C = linear_operator(H, p = (; scale = 1.0)); SciMLOperators.update_coefficients!(C, nothing, (; scale = 3.0), 0.0)
    @test C * x ≈ applied(k)                                             # no `update_func!`: nothing to update with
    M = SciMLOperators.update_coefficients(L, nothing, (; scale = 3.0), 0.0)
    @test M * x ≈ applied(3k) && L * x ≈ applied(k)                      # out of place: `L` is as it was
    calls[] = 0; SciMLOperators.update_coefficients!(L, nothing, (; scale = 3.0), 1.0)
    @test calls[] == 1 && L * x ≈ applied(6k) && same_hierarchy(H, build(6k))
    y = similar(x); L(y, x, nothing, (; scale = 2.0), 0.0); @test y ≈ applied(2k)
    S = 2.0 * L; SciMLOperators.update_coefficients!(S, nothing, (; scale = 5.0), 0.0)     # inside a composed operator
    @test S * x ≈ applied(10k)
end

succeeded(sol) = LinearSolve.SciMLBase.successful_retcode(sol)
# Krylov.jl throws on a preconditioner that gives NaN; that is a reported failure too.
fails(solve) = try
    !succeeded(solve())
catch e
    e isa ErrorException || rethrow()
    true
end

@testset "one LinearSolve cache, $T" for T in (Float64, Float32)
    n = (16, 16, 16); nodes = (n .+ 1..., 3); free = clamped(T, nodes); b = load(T, nodes) .* free; k = wave(T, n, 5)
    build(k) = hierarchy([(ElasticLaw(0.3), [1, 2, 3], k)], 1 ./ n, zeros(T, nodes), free)
    H = build(k); L = linear_operator(H; update_func! = (H, u, p, t) -> update_hierarchy!(H, (p,)), p = k)
    reltol = T == Float64 ? 1.0e-10 : 1.0f-5; bound = 1000reltol
    cache = LinearSolve.init(LinearSolve.LinearProblem(L, vec(b)), LinearSolve.KrylovJL_CG(); Pl = VCycle(H), reltol, abstol = zero(T))
    reference(k) = (u = zeros(T, nodes); solve!(u, b, build(k); tol = reltol); vec(u))
    first_solve = LinearSolve.solve!(cache); @test succeeded(first_solve) && isapprox(first_solve.u, reference(k); rtol = bound)
    workspace = cache.cacheval
    soft = [i <= 8 ? T(1.0e-3) : T(1) for i in 1:16, _ in 1:16, _ in 1:16]
    for (new, update!) in ((soft, k -> SciMLOperators.update_coefficients!(cache.A, nothing, k, zero(T))), (T(7) .* k, k -> update_hierarchy!(H, (k,))))
        update!(new); again = LinearSolve.solve!(cache)
        fresh = build(new); once = LinearSolve.solve(LinearSolve.LinearProblem(linear_operator(fresh), vec(b)), LinearSolve.KrylovJL_CG(); Pl = VCycle(fresh), reltol, abstol = zero(T))
        @test succeeded(again) && isapprox(again.u, reference(new); rtol = bound)
        @test again.iters == once.iters                                  # so the preconditioner is the new one too
        @test cache.cacheval === workspace
    end
    if T == Float64
        solve_with(; kwargs...) = LinearSolve.solve(LinearSolve.LinearProblem(L, vec(b)), LinearSolve.KrylovJL_CG(); Pl = VCycle(H), abstol = 0.0, kwargs...)
        loose, tight = solve_with(reltol = 1.0e-2), solve_with(reltol = 1.0e-10)
        @test succeeded(loose) && succeeded(tight) && loose.iters < tight.iters
        cut = solve_with(reltol = 1.0e-10, maxiters = 2)
        @test !succeeded(cut) && cut.retcode == LinearSolve.SciMLBase.ReturnCode.MaxIters && cut.iters == 2
        @test_throws VoxelSolveError solve!(zeros(nodes), b, H; tol = 1.0e-10, maxit = 2)
    end
    # a NaN property fails in both paths, and the next good update recovers
    bad = copy(k); bad[3, 4, 5] = NaN; update_hierarchy!(H, (bad,))
    @test_throws VoxelSolveError solve!(zeros(T, nodes), b, H)
    @test fails(() -> LinearSolve.solve!(cache))
    update_hierarchy!(H, (k,)); recovered = LinearSolve.solve!(cache)
    @test succeeded(recovered) && isapprox(recovered.u, reference(k); rtol = bound)
end

@testset "a load that no solution balances is not a success" begin
    n = (16, 16, 16); nodes = (n .+ 1..., 1); H = hierarchy([(DiffusionLaw(), [1], ones(n))], 1 ./ n, face(Float64, nodes, 1, 1.0), ones(nodes))
    b = zeros(nodes); b[1, 1, 1, 1] = 2; b[end, end, end, 1] = -1
    cache = LinearSolve.init(LinearSolve.LinearProblem(linear_operator(H), vec(b)), LinearSolve.KrylovJL_CG(); Pl = VCycle(H), reltol = 1.0e-8, abstol = 0.0, maxiters = 50)
    @test succeeded(LinearSolve.solve!(cache))
    update_hierarchy!(H; diag = zeros(nodes))        # now insulated on every side: singular
    @test_throws VoxelSolveError solve!(zeros(nodes), b, H; tol = 1.0e-8, maxit = 50)
    # `KrylovJL_CG` judges by a running residual, which can vanish here while the solution grows without bound; its
    # retcode alone is then not enough, and the residual of the solution itself shows the failure
    residual(sol) = norm(vec(b) - cache.A * sol.u) / norm(b)
    @test fails(() -> LinearSolve.solve!(cache)) || residual(LinearSolve.solve!(cache)) > 1.0e-3
end
