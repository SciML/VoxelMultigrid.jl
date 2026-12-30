using Test, LinearAlgebra, SparseArrays, VoxelMultigrid

load(nodes) = [sin(i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)]
wave(n) = [1 + 0.9 * sin(5i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + 1) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]

# Every way of holding a problem: `(name, diag, free, shifts)`.
function boundary_conditions(nodes)
    held(f) = (free = ones(nodes); f(free); free)
    none = zeros(nodes); all_free = ones(nodes); no_shift = Tuple{Array{Float64, 4}, Float64}[]
    film = zeros(nodes); film[end, :, :, :] .= 0.01
    mean = zeros(nodes); mean[1, :, :, :] .= 1 / length(view(mean, 1, :, :, :))
    return [
        ("first face", none, held(f -> f[1, :, :, :] .= 0), no_shift),
        ("last face", none, held(f -> f[end, :, :, :] .= 0), no_shift),
        ("all faces", none, held(f -> (f[[1, end], :, :, :] .= 0; f[:, [1, end], :, :] .= 0; f[:, :, [1, end], :] .= 0)), no_shift),
        ("a patch", none, held(f -> f[1:2, 1:2, 1:2, :] .= 0), no_shift),
        ("film", film, all_free, no_shift),
        # one rank-one term holds a scalar field, but not the rigid motions of elasticity
        ("rank one", nodes[4] == 1 ? none : film, all_free, [(mean, 2.0)]),
    ]
end

# The number of iterations, after checking the answer against a direct solve and the size of the dense coarse solve.
function against_direct(terms, h, diag, free, shifts)
    b = load(size(free)) .* free; u = zeros(size(free)); H = hierarchy(terms, h, diag, free; shifts)
    it = solve!(u, b, H; tol = 1.0e-10, maxit = 1000)
    @test size(H.coarse, 1) <= 9000
    A = assemble(terms, h, diag, free)
    # the rank-one terms go in as an extra unknown, so that the matrix stays sparse
    W = reduce(hcat, [sqrt(g) .* vec(w .* free) for (w, g) in shifts]; init = zeros(length(free), 0))
    x = [A sparse(W); sparse(W)' -I] \ [vec(b); zeros(size(W, 2))]
    @test vec(u) ≈ x[1:length(free)] rtol = 1.0e-6
    return it
end
# Odd counts on every side, next to even ones, at the first level or only further down, and thin grids.
const GRIDS = ((9, 9, 9), (15, 11, 7), (17, 16, 13), (33, 6, 5), (36, 4, 4), (63, 10, 1), (25, 22, 2), (201, 1, 1))

@testset "odd and thin grids match a direct solve, $(nameof(typeof(law)))" for (law, F, most) in ((DiffusionLaw(), 1, 25), (ElasticLaw(0.3), 3, 60))
    for n in GRIDS
        nodes = (n .+ 1..., F); h = (0.1, 0.1, 0.12)
        for (name, diag, free, shifts) in boundary_conditions(nodes)
            it = against_direct([(law, collect(1:F), wave(n))], h, diag, free, shifts)
            # a grid thin in two directions bends, which is ill-conditioned whatever the grid
            minimum(n) >= 7 && @test it <= most
        end
    end
end

@testset "odd and thin grids match a direct solve, ExchangeLaw" begin
    for n in GRIDS
        nodes = (n .+ 1..., 1); h = (0.1, 0.1, 0.12)
        for (name, diag, free, shifts) in boundary_conditions(nodes)
            @test against_direct([(ExchangeLaw(), [1], wave(n))], h, diag, free, shifts) <= 25
        end
        terms = [(DiffusionLaw(), [1], wave(n)), (ExchangeLaw(), [1], fill(5.0, n))]
        against_direct(terms, h, zeros(nodes), ones(nodes), Tuple{Array{Float64, 4}, Float64}[])
    end
end

@testset "a grid with every side odd and too large to invert, $(nameof(typeof(law)))" for (law, F, n, most) in (
        (DiffusionLaw(), 1, (21, 21, 21), 9), (ElasticLaw(0.3), 3, (15, 15, 13), 20),
    )
    nodes = (n .+ 1..., F)
    for (name, diag, free, shifts) in boundary_conditions(nodes)
        it = against_direct([(law, collect(1:F), wave(n))], 1 ./ n, diag, free, shifts)
        name == "first face" && @test it <= most
    end
    @test length(hierarchy([(law, collect(1:F), wave(n))], 1 ./ n, zeros(nodes), ones(nodes)).levels) > 2
end

# The cells of every level.
function levels(law, F, n)
    nodes = (n .+ 1..., F)
    return [size(l.terms[1].k) for l in hierarchy([(law, collect(1:F), ones(n))], 1 ./ maximum(n) .* (1, 1, 1), zeros(nodes), ones(nodes)).levels]
end

@testset "only a grid too large to invert loses its odd axes" begin
    D, E = DiffusionLaw(), ElasticLaw(0.3)
    # even counts that lead to odd ones: the dense grid stays
    @test levels(E, 3, (36, 36, 36)) == [(36, 36, 36), (18, 18, 18), (9, 9, 9)]
    @test levels(E, 3, (100, 100, 4)) == [(100, 100, 4), (50, 50, 2), (25, 25, 2)]
    @test levels(D, 1, (36, 36, 16)) == [(36, 36, 16), (18, 18, 8), (9, 9, 4)]
    # nothing to coarsen, but small enough
    @test levels(E, 3, (9, 9, 9)) == [(9, 9, 9)]
    @test levels(D, 1, (17, 17, 17)) == [(17, 17, 17)]
    # too large
    @test levels(E, 3, (17, 17, 17))[2:3] == [(9, 9, 9), (5, 5, 5)]
    # an axis given odd goes with the even ones
    @test levels(D, 1, (33, 32, 32))[2] == (17, 16, 16)
    @test levels(D, 1, (64, 64, 9))[2] == (32, 32, 5)
end

@testset "insulated on every side, odd" begin
    n = (17, 16, 13); nodes = (n .+ 1..., 1); H = hierarchy([(DiffusionLaw(), [1], ones(n))], 1 ./ n, zeros(nodes), ones(nodes))
    b = zeros(nodes); b[1, 1, 1, 1] = 1; b[end, end, end, 1] = -1; u = zeros(nodes); solve!(u, b, H; tol = 1.0e-8)
    A = assemble([(DiffusionLaw(), [1], ones(n))], 1 ./ n, zeros(nodes), ones(nodes)); @test norm(A * vec(u) - vec(b)) < 1.0e-7
end

@testset "iterations on odd grids are those of even ones" begin
    for (law, F, most) in ((DiffusionLaw(), 1, 9), (ElasticLaw(0.3), 3, 17))
        for n in ((31, 31, 31), (32, 32, 32), (33, 33, 33))
            nodes = (n .+ 1..., F); free = ones(nodes); free[1, :, :, :] .= 0
            H = hierarchy([(law, collect(1:F), wave(n))], 1 ./ n, zeros(nodes), free)
            @test solve!(zeros(nodes), free ./ prod(n), H; tol = 1.0e-8) <= most
            @test size(H.coarse, 1) <= 600
        end
    end
end

@testset "the V-cycle on an odd grid is symmetric, $n" for n in ((7, 10, 11), (41, 8, 2))
    nodes = (n .+ 1..., 1); free = ones(nodes); free[1, :, :, :] .= 0; N = length(free)
    H = hierarchy([(DiffusionLaw(), [1], wave(n))], 1 ./ n, zeros(nodes), free)
    @test length(H.levels) > 1
    M = reduce(hcat, [ldiv!(zeros(N), VCycle(H), Float64.((1:N) .== j)) for j in 1:N])
    @test M ≈ M'
    @test isposdef(Symmetric(M))
end

@testset "an odd axis waits for the spacing of the others" begin
    n = (64, 64, 3); nodes = (n .+ 1..., 1)
    cells(h) = [size(l.terms[1].k) for l in hierarchy([(DiffusionLaw(), [1], ones(n))], h, zeros(nodes), ones(nodes)).levels]
    @test cells((1, 1, 1))[2] == (32, 32, 2)
    @test cells((1, 1, 20))[2] == (32, 32, 3)
end

@testset "transfers between grids" begin
    n, m = (9, 6, 1), (5, 3, 1); s = VoxelMultigrid.Stretch(n, m)
    fine, coarse = zeros(n .+ 1..., 1), zeros(m .+ 1..., 1)
    run!(body, out, args...) = VoxelMultigrid.run_kernel!(body, out, size(out), args..., s)
    matrix(body, out, in) = reduce(hcat, [(fill!(in, 0); in[j] = 1; fill!(out, 0); vec(copy(run!(body, out, in)))) for j in eachindex(in)])
    P = matrix(VoxelMultigrid.add_prolonged!, fine, coarse); R = matrix(VoxelMultigrid.restrict_nodes!, coarse, fine)
    @test R ≈ P'
    @test P * ones(length(coarse)) ≈ ones(length(fine))
    # linear functions are reproduced exactly
    x(cells) = [(i - 1) / cells[1] + 2 * (j - 1) / cells[2] for i in 1:(cells[1] + 1), j in 1:(cells[2] + 1), k in 1:(cells[3] + 1)]
    @test P * vec(x(m)) ≈ vec(x(n))
    # averaging keeps constants, and the integral over the box
    average(k) = VoxelMultigrid.run_kernel!(VoxelMultigrid.coarsen_cells!, zeros(m), m, k, s)
    @test average(fill(3.0, n)) ≈ fill(3.0, m)
    k = wave(n); @test sum(average(k)) / prod(m) ≈ sum(k) / prod(n)
    # the ends of the box are the ends of both grids
    @test VoxelMultigrid.nearest.((1, m[1] + 1), n[1], m[1]) == (1, n[1] + 1)
end

@testset "index arithmetic of long grids does not overflow" begin
    # 32-bit counts whose products do not fit in 32 bits
    n, m = Int32(65535), Int32(32768)
    @test VoxelMultigrid.nearest(Int32(16386), n, m) == div(2 * big(16385) * n + m, 2 * big(m)) + 1
    @test VoxelMultigrid.nearest(m + Int32(1), n, m) == n + 1
    @test first(VoxelMultigrid.parents(Float64, n + Int32(1), n, m)) == (m + 1, m + 1)
    @test VoxelMultigrid.children(m, n, m) == (n - 1):n
    @test VoxelMultigrid.reach(m + Int32(1), n, m) == n:(n + 1)
    @test VoxelMultigrid.share(Float64, n, m, n, m) == m / n
    @test VoxelMultigrid.tent(Float64, n + Int32(1), m + Int32(1), n, m) == 1
end

@testset "weights of long grids in a narrow type, $E" for E in (Float16, Float32, Float64)
    n, m = 70001, 35001     # neither count is finite as a Float16
    for i in (1, 2, 35000, n + 1)
        _, w = VoxelMultigrid.parents(E, i, n, m)
        @test w isa Tuple{E, E} && sum(w) ≈ 1
    end
    @test sum(VoxelMultigrid.share(E, i, 17, n, m) for i in VoxelMultigrid.children(17, n, m)) ≈ 1
    @test sum(VoxelMultigrid.tent(E, i, 17, n, m) for i in VoxelMultigrid.reach(17, n, m)) ≈ n / m rtol = 0.01
end

@testset "a V-cycle on a long Float16 grid is finite" begin
    n = (65535, 4, 1); nodes = (n .+ 1..., 1)
    H = hierarchy([(ExchangeLaw(), [1], ones(Float16, n))], (1, 1, 1), zeros(Float16, nodes), ones(Float16, nodes))
    @test length(H.levels) > 1
    @test all(isfinite, ldiv!(zeros(Float16, prod(nodes)), VCycle(H), ones(Float16, prod(nodes))))
end

@testset "a subnormal property survives averaging" begin
    n, m = (17, 16, 3), (9, 8, 2); s = VoxelMultigrid.Stretch(n, m); tiny = nextfloat(0.0f0)
    average(k) = VoxelMultigrid.run_kernel!(VoxelMultigrid.coarsen_cells!, similar(k, m), m, k, s)
    @test average(fill(tiny, n)) == fill(tiny, m)
    k = [isodd(i + j + l) ? tiny : 3tiny for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
    @test all(x -> tiny <= x <= 3tiny, average(k))
end

@testset "a Float16 property is averaged without overflow" begin
    # 2251 cells round up to 1126, and the step after that sums eight values of 10000
    n = (2251, 1, 1); nodes = (n .+ 1..., 1); free = zeros(Float16, nodes); free[1:50, :, :, :] .= 1
    H = hierarchy([(ExchangeLaw(), [1], fill(Float16(10000), n))], (0.25, 0.25, 0.25), zeros(Float16, nodes), free)
    @test length(H.levels) > 2
    @test all(l -> all(≈(10000), l.terms[1].k), H.levels)
    @test all(isfinite, H.coarse)
    @test all(isfinite, ldiv!(zeros(Float16, length(free)), VCycle(H), vec(free)))
end

@testset "a subnormal Float16 property is averaged, not lost" begin
    n = (33, 32, 5); nodes = (n .+ 1..., 1); free = ones(Float16, nodes); free[:, end, :, :] .= 0; tiny = nextfloat(Float16(0))
    k = [isodd(j) ? 2tiny : Float16(0) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]     # nonzero next to the free face
    H = hierarchy([(ExchangeLaw(), [1], k)], (32, 32, 32), zeros(Float16, nodes), free)
    @test all(==(tiny), H.levels[2].terms[1].k)
    @test all(isfinite, ldiv!(zeros(Float16, length(free)), VCycle(H), Float16(0.001) .* vec(free)))
end
