using Test, LinearAlgebra, VoxelMultigrid
import LinearSolve, SciMLOperators
using SciMLBase: SciMLBase, LinearProblem, discretize

wave(T, n, a) = T[1 + 0.9 * sin(a * i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + a) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
load(T, nodes) = T[sin(i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)]
clamped(T, nodes) = (free = ones(T, nodes); free[1, :, :, :] .= 0; free)
face(T, nodes, i, value) = (w = zeros(T, nodes); w[i, :, :, :] .= value; w)
succeeded(sol) = SciMLBase.successful_retcode(sol)

@testset "same answer as hierarchy and solve!, $T, $(nameof(typeof(law)))" for T in (Float64, Float32), (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3))
    n = (12, 6, 10); h = (0.1, 0.1, 0.12); nodes = (n .+ 1..., F); free = clamped(T, nodes); b = load(T, nodes) .* free
    terms = [(law, collect(1:F), wave(T, n, 5))]; diag = face(T, nodes, n[1] + 1, 0.3); shifts = [(face(T, nodes, 2, 0.01), 2.0)]
    reltol = T == Float64 ? 1.0e-10 : 1.0f-5
    prob = discretize(VoxelSystem(terms, b, free; diag, shifts), VoxelDiscretization(n, h))
    @test prob isa LinearProblem && prob.p === (terms[1][3],) && eltype(prob.A) == T
    sol = LinearSolve.solve(prob, MultigridCG(); reltol, abstol = zero(T))
    u = zeros(T, nodes); solve!(u, b, hierarchy(terms, h, diag, free; shifts); tol = reltol)
    @test succeeded(sol)
    @test sol.u ≈ vec(u) rtol = 100reltol
    # without `diag` and `shifts`
    plain = LinearSolve.solve(discretize(VoxelSystem(terms, b, free), VoxelDiscretization(n, h)), MultigridCG(); reltol, abstol = zero(T))
    v = zeros(T, nodes); solve!(v, b, hierarchy(terms, h, zeros(T, nodes), free); tol = reltol)
    @test succeeded(plain)
    @test plain.u ≈ vec(v) rtol = 100reltol
end

@testset "new parameters through one cache" begin
    n = (16, 16, 16); nodes = (n .+ 1..., 1); free = clamped(Float64, nodes); b = load(Float64, nodes) .* free
    system(k, c) = VoxelSystem([(DiffusionLaw(), [1], k), (ExchangeLaw(), [1], c)], b, free)
    disc = VoxelDiscretization(n, 1 ./ n); old = (wave(Float64, n, 5), ones(n)); new = (7 .* wave(Float64, n, 2), fill(0.1, n))
    prob = discretize(system(old...), disc)
    options = (; reltol = 1.0e-10, abstol = 0.0)
    cache = LinearSolve.init(prob, MultigridCG(); options...); H = hierarchy(cache.A)
    fresh(k) = LinearSolve.solve(discretize(system(k...), disc), MultigridCG(); options...)
    before = copy(LinearSolve.solve!(cache).u); @test before ≈ fresh(old).u rtol = 1.0e-8
    SciMLOperators.update_coefficients!(cache.A, nothing, new, 0.0)
    after = LinearSolve.solve!(cache)
    @test succeeded(after)
    @test after.u ≈ fresh(new).u rtol = 1.0e-8
    @test !isapprox(after.u, before; rtol = 0.1) && hierarchy(cache.A) === H
end

@testset "sizes that do not match the grid" begin
    n = (8, 6, 4); nodes = (n .+ 1..., 1); free = ones(nodes); disc = VoxelDiscretization(n, (1, 1, 1))
    system(k; b = free, diag = zero(free)) = VoxelSystem([(DiffusionLaw(), [1], k)], b, free; diag)
    @test_throws DimensionMismatch discretize(system(ones(4, 6, 8)), disc)
    @test_throws DimensionMismatch discretize(system(ones(n); b = ones(9)), disc)
    @test_throws DimensionMismatch discretize(system(ones(n); diag = ones(5, 7, 9, 1)), disc)
    @test_throws DimensionMismatch discretize(system(ones(4, 4, 4)), VoxelDiscretization((4, 4, 4), (1, 1, 1)))
end
