using Test, LinearAlgebra, VoxelMultigrid
using ChainRulesCore: ChainRulesCore, NoTangent, ZeroTangent, rrule, unthunk
using ChainRulesTestUtils: test_rrule, ⊢

"A law that the package does not ship: conductivity along x only, and exchange."
struct RodLaw <: VoxelMultigrid.CellLaw end
VoxelMultigrid.nfields(::RodLaw) = 1
VoxelMultigrid.law_energy(::RodLaw, u, g, v, w) = g[1][1] * w[1][1] + u[1] * v[1]

wave(T, n, a) = T[1 + 0.9 * sin(a * i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + a) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
field(T, nodes, a) = T[sin(a * i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)]

"Fixed nodes, a nodal diagonal and two rank-one terms, one of them with weights on the fixed nodes."
function problem(T, n, laws, F)
    nodes = (n .+ 1..., F); h = 1 ./ n
    free = ones(T, nodes); free[1, :, :, :] .= 0
    diag = T.(abs.(field(T, nodes, 3)) ./ prod(nodes))
    shifts = [(free .* field(T, nodes, 5) ./ prod(n), 2.0), (ones(T, nodes) ./ prod(nodes), 0.5)]
    terms = [(law, collect(1:F), wave(T, n, i + 2)) for (i, law) in enumerate(laws)]
    return (; H = hierarchy(terms, h, diag, free; shifts), ks = map(last, terms), b = field(T, nodes, 1), terms, h, diag, free, shifts)
end

const CASES = (((DiffusionLaw(),), 1), ((DiffusionLaw(), ExchangeLaw()), 1), ((ElasticLaw(0.3),), 3), ((RodLaw(),), 1))

@testset "gradients of a direct solve, $laws" for (laws, F) in CASES
    n = (12, 8, 8); (; H, ks, b, terms, h, diag, free, shifts) = problem(Float64, n, laws, F)
    @test length(H.levels) > 1
    A = Matrix(assemble(terms, h, diag, free))
    for (w, g) in shifts
        A .+= g .* vec(free .* w) .* vec(free .* w)'
    end
    target = field(Float64, size(b), 7); weight = vec(free .* target)
    u, pullback = rrule(voxel_solve, H, ks, b; reltol = 1.0e-12)
    x = A \ vec(free .* b); λ = A \ weight
    @test vec(u) ≈ x rtol = 1.0e-9
    _, _, dks, db = pullback(target)
    @test vec(unthunk(db)) ≈ λ rtol = 1.0e-9
    @test all(iszero, unthunk(db)[free .== 0])
    for (i, (law, fields, k)) in enumerate(terms)
        unit = zero(k)
        dense = map(CartesianIndices(k)) do c
            unit[c] = 1
            value = -dot(λ, assemble([(law, fields, unit)], h, zero(diag), free) * x)
            unit[c] = 0
            value
        end
        @test dks[i] ≈ dense rtol = 1.0e-9
    end
end

@testset "finite differences, $laws" for (laws, F) in CASES
    (; H, ks, b) = problem(Float64, (3, 2, 4), laws, F)
    for properties in (ks, Tuple(ks))
        test_rrule(voxel_solve, H ⊢ NoTangent(), properties, b; fkwargs = (; reltol = 1.0e-13), rtol = 1.0e-6, atol = 1.0e-8)
    end
end

@testset "flat load, Float32" begin
    n = (12, 8, 8)
    gradients(T) = let (; H, ks, b) = problem(T, n, (ElasticLaw(0.3),), 3)
        u, pullback = rrule(voxel_solve, H, ks, vec(b); reltol = T == Float32 ? 1.0f-5 : 1.0e-12)
        _, _, dks, db = pullback(u)
        u, only(dks), db
    end
    for (single, double) in zip(gradients(Float32), gradients(Float64))
        @test eltype(single) == Float32 && size(single) == size(double)
        @test single ≈ double rtol = 1.0e-3
    end
end

@testset "other coefficients in the hierarchy by the time of the pullback" begin
    (; H, ks, b) = problem(Float64, (12, 8, 8), (DiffusionLaw(),), 1)
    u, pullback = rrule(voxel_solve, H, ks, b; reltol = 1.0e-10)
    first_ks, first_db = pullback(u)[3:4]
    voxel_solve(H, [10 .* only(ks)], b)
    again_ks, again_db = pullback(u)[3:4]
    @test again_ks ≈ first_ks && again_db ≈ first_db && H.levels[1].terms[1].k == only(ks)
    voxel_solve(H, [10 .* only(ks)], b)
    @test pullback(ZeroTangent())[3:4] === (ZeroTangent(), ZeroTangent()) && H.levels[1].terms[1].k == only(ks)
end

@testset "no gradient from a solve that does not converge" begin
    (; H, ks, b) = problem(Float64, (12, 8, 8), (DiffusionLaw(),), 1)
    @test_throws VoxelSolveError voxel_solve(H, ks, b; maxiters = 1)
    u, pullback = rrule(voxel_solve, H, ks, zero(b); maxiters = 1)      # a zero load needs no iterations
    @test iszero(u)
    @test_throws VoxelSolveError pullback(one.(u))
    @test_throws VoxelSolveError pullback(fill(NaN, size(u)))
end

@testset "properties in another container than a tuple or vector" begin
    (; H, ks, b) = problem(Float64, (3, 2, 4), (DiffusionLaw(), ExchangeLaw()), 1)
    for other in (reshape(ks, 1, 2), (; diffusion = ks[1], exchange = ks[2]), (k for k in ks), nothing)
        @test_throws ArgumentError voxel_solve(H, other, b)
        @test_throws ArgumentError rrule(voxel_solve, H, other, b)
    end
end
