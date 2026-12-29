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
    @test_throws DimensionMismatch system(ones(n); b = ones(9))
    @test_throws DimensionMismatch discretize(system(ones(n); diag = ones(5, 7, 9, 1)), disc)
    @test_throws DimensionMismatch discretize(system(ones(4, 4, 4)), VoxelDiscretization((4, 4, 4), (1, 1, 1)))
end

@testset "term fields that the law or the mask does not have" begin
    free = ones(5, 5, 5, 1); k = ones(4, 4, 4)
    for (law, fields) in ((DiffusionLaw(), [2]), (DiffusionLaw(), [0]), (DiffusionLaw(), [1, 1]), (ElasticLaw(0.3), [1]), (ElasticLaw(0.3), [1, 2, 3]))
        @test_throws ArgumentError VoxelSystem([(law, fields, k)], free, free)
    end
end

@testset "the default diag of a $(eltype(mask)) mask is floating point" for mask in (trues(9, 9, 9, 1), ones(Bool, 9, 9, 9, 1), ones(Int, 9, 9, 9, 1))
    mask[1, :, :, :] .= 0; n = (8, 8, 8); b = load(Float64, size(mask)) .* mask; terms = [(DiffusionLaw(), [1], wave(Float64, n, 5))]
    prob = discretize(VoxelSystem(terms, b, mask), VoxelDiscretization(n, 1 ./ n))
    @test eltype(prob.A) == Float64
    sol = LinearSolve.solve(prob, MultigridCG(); reltol = 1.0e-10, abstol = 0.0)
    u = zeros(size(mask)); solve!(u, b, hierarchy(terms, 1 ./ n, zeros(size(mask)), Float64.(mask)); tol = 1.0e-10)
    @test succeeded(sol)
    @test sol.u ≈ vec(u) rtol = 1.0e-8
end

@testset "the shape of the load" begin
    free = ones(9, 7, 5, 1); terms = [(DiffusionLaw(), [1], ones(8, 6, 4))]; disc = VoxelDiscretization((8, 6, 4), (1, 1, 1))
    for wrong in (ones(5, 7, 9, 1), ones(9, 35), ones(9, 7, 5, 1, 2))
        @test_throws DimensionMismatch VoxelSystem(terms, wrong, free)
    end
    for right in (free, ones(9, 7, 5), ones(length(free)))
        @test discretize(VoxelSystem(terms, right, free), disc).b == ones(length(free))
    end
end

@testset "the system keeps its own term list and fields" begin
    free = ones(9, 9, 9, 1); free[1, :, :, :] .= 0; fields = [1]; k = ones(8, 8, 8); terms = [(DiffusionLaw(), fields, k)]
    system = VoxelSystem(terms, free, free); fields[1] = 2; push!(terms, (DiffusionLaw(), [3], k))
    @test system.terms === ((DiffusionLaw(), (1,), k),)
    sol = LinearSolve.solve(discretize(system, VoxelDiscretization((8, 8, 8), (1, 1, 1))), MultigridCG())
    @test succeeded(sol)
end

@testset "free and diag have an axis of fields" begin
    free = ones(9, 9, 9); terms = [(DiffusionLaw(), [1], ones(8, 8, 8))]; four = ones(9, 9, 9, 1)
    @test_throws DimensionMismatch VoxelSystem(terms, free, free)
    @test_throws DimensionMismatch VoxelSystem(terms, free, four; diag = free)
    @test_throws DimensionMismatch VoxelSystem(terms, free, free; diag = four)
end

@testset "loads and shift weights on fixed nodes are dropped, $(size(w))" for w in (face(Float64, (9, 9, 9, 1), 1, 0.3) .+ face(Float64, (9, 9, 9, 1), 9, 0.1), ones(9, 9, 9) ./ 81)
    n = (8, 8, 8); nodes = (9, 9, 9, 1); free = clamped(Float64, nodes); b = ones(nodes); terms = [(DiffusionLaw(), [1], wave(Float64, n, 5))]
    prob = discretize(VoxelSystem(terms, b, free; shifts = [(w, 2.0)]), VoxelDiscretization(n, 1 ./ n))
    @test prob.b == vec(free) && all(isone, b)
    A = Matrix(assemble(terms, 1 ./ n, zero(free), free)); s = vec(w) .* vec(free); A .+= 2 .* s .* s'
    for alg in (MultigridCG(), LinearSolve.KrylovJL_CG())
        sol = LinearSolve.solve(prob, alg; reltol = 1.0e-10, abstol = 0.0, maxiters = 1000)
        @test succeeded(sol)
        @test norm(prob.A * sol.u - prob.b) <= 1.0e-8 * norm(prob.b)
        @test sol.u ≈ A \ prob.b rtol = 1.0e-7
    end
end

@testset "the system keeps its own load and shift weights" begin
    free = ones(9, 9, 9, 1); terms = [(DiffusionLaw(), [1], ones(8, 8, 8))]; b = ones(length(free)); w = ones(length(free))
    shifts = [(w, 1.0)]; system = VoxelSystem(terms, b, free; shifts)
    resize!(b, 3); resize!(w, 3); empty!(shifts)
    prob = discretize(system, VoxelDiscretization((8, 8, 8), (1, 1, 1)))
    sol = LinearSolve.solve(prob, MultigridCG(); reltol = 1.0e-10, abstol = 0.0)
    @test succeeded(sol)
    @test norm(prob.A * sol.u - prob.b) <= 1.0e-8 * norm(prob.b)
    @test length(hierarchy(prob.A).shifts) == 1
    for wrong in (ones(3), ones(9, 81), ones(9, 9, 9, 2))
        @test_throws DimensionMismatch VoxelSystem(terms, free, free; shifts = [(wrong, 1.0)])
    end
end

@testset "shifts from a single-pass iterator" begin
    free = ones(9, 9, 9, 1); terms = [(DiffusionLaw(), [1], ones(8, 8, 8))]
    system = VoxelSystem(terms, free, free; shifts = Iterators.Stateful([(free, 1.0), (free, 2.0)]))
    @test last.(system.shifts) == [1.0, 2.0]
    @test length(hierarchy(discretize(system, VoxelDiscretization((8, 8, 8), (1, 1, 1))).A).shifts) == 2
end
