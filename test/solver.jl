using Test, LinearAlgebra, VoxelMultigrid
import LinearSolve, Krylov

free_except_west(nodes) = (free = ones(nodes); free[1, :, :, :] .= 0; free)
wave(n) = [1 + 0.9 * sin(5i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + 1) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
load(nodes) = [sin(i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)]
function against_direct(terms, h, diag, free; shifts = Tuple{typeof(diag), Float64}[], tol = 1.0e-11)
    b = load(size(free)) .* free; u = zeros(size(free)); it = solve!(u, b, hierarchy(terms, h, diag, free; shifts); tol)
    A = Matrix(assemble(terms, h, diag, free)); for (w, g) in shifts
        A .+= g .* vec(w .* free) .* vec(w .* free)'
    end
    on = findall(vec(free) .> 0); x = Symmetric(A[on, on]) \ vec(b)[on]
    return (norm(vec(u)[on] - x) / norm(x), it)
end

@testset "same answer as a direct solve" begin
    h = (0.1, 0.1, 0.12)
    for (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3)), n in ((8, 6, 4), (12, 5, 6), (16, 8, 2))
        nodes = (n .+ 1..., F); k = [isodd(i + j ÷ 2) ? 1.0 : 1.0e-6 for i in 1:n[1], j in 1:n[2], l in 1:n[3]]; k[:, 1, :] .= 1
        @test first(against_direct([(law, collect(1:F), k)], h, zeros(nodes), free_except_west(nodes))) < 1.0e-5
    end
    n = (8, 8, 8); nodes = (n .+ 1..., 1); all_free = ones(nodes); k = wave(n)
    @test first(against_direct([(DiffusionLaw(), [1], k), (ExchangeLaw(), [1], fill(5.0, n))], h, zeros(nodes), all_free)) < 1.0e-8
    film = zeros(nodes); film[end, :, :, :] .= 0.01; @test first(against_direct([(DiffusionLaw(), [1], k)], h, film, all_free)) < 1.0e-8
    w = zeros(nodes); w[1, :, :, :] .= 1 / 81; @test first(against_direct([(DiffusionLaw(), [1], k)], h, zeros(nodes), all_free; shifts = [(w, 2.0)])) < 1.0e-7      # held by a rank-one term only
end

@testset "second-order convergence" begin
    errors = map((8, 16, 32)) do n
        nodes = (n + 1, n + 1, n + 1, 1); x(i) = (i - 1) / n; exact = [sin(pi * x(i)) * cos(pi * x(j)) * cos(2pi * x(l)) for i in 1:(n + 1), j in 1:(n + 1), l in 1:(n + 1), f in 1:1]
        free = free_except_west(nodes); free[end, :, :, :] .= 0; mass = assemble([(ExchangeLaw(), [1], ones(n, n, n))], (1 / n, 1 / n, 1 / n), zeros(nodes), ones(nodes))
        b = reshape(mass * vec(6pi^2 .* exact), nodes) .* free; u = zeros(nodes); solve!(u, b, hierarchy([(DiffusionLaw(), [1], ones(n, n, n))], (1 / n, 1 / n, 1 / n), zeros(nodes), free); tol = 1.0e-10); maximum(abs, u .- exact)
    end
    @test all(3.5 .< errors[1:2] ./ errors[2:3] .< 4.5)
end

@testset "iterations do not grow with the grid" begin
    for (law, F, most) in ((DiffusionLaw(), 1, 8), (ElasticLaw(0.3), 3, 16))
        its = map((16, 32, 64)) do n
            nodes = (n + 1, n + 1, n + 1, F); free = free_except_west(nodes); solve!(zeros(nodes), free ./ n^3, hierarchy([(law, collect(1:F), wave((n, n, n)))], (1 / n, 1 / n, 1 / n), zeros(nodes), free); tol = 1.0e-8)
        end
        @test maximum(its) <= most && maximum(its) - minimum(its) <= 3
    end
end

@testset "insulated on every side" begin
    n = 16; nodes = (n + 1, n + 1, n + 1, 1); H = hierarchy([(DiffusionLaw(), [1], ones(n, n, n))], (1 / n, 1 / n, 1 / n), zeros(nodes), ones(nodes))
    b = zeros(nodes); b[1, 1, 1, 1] = 1; b[end, end, end, 1] = -1; u = zeros(nodes); solve!(u, b, H; tol = 1.0e-8)
    A = assemble([(DiffusionLaw(), [1], ones(n, n, n))], (1 / n, 1 / n, 1 / n), zeros(nodes), ones(nodes)); @test norm(A * vec(u) - vec(b)) < 1.0e-7
    b[1, 1, 1, 1] = 2; @test_throws VoxelSolveError solve!(zeros(nodes), b, H; tol = 1.0e-8, maxit = 50)       # more goes in than comes out
end

@testset "through LinearSolve" begin
    n = 16; nodes = (n + 1, n + 1, n + 1, 3); free = free_except_west(nodes); b = load(nodes) .* free
    H = hierarchy([(ElasticLaw(0.3), [1, 2, 3], wave((n, n, n)))], (1 / n, 1 / n, 1 / n), zeros(nodes), free); u = zeros(nodes); solve!(u, b, H; tol = 1.0e-10)
    s = LinearSolve.solve(LinearSolve.LinearProblem(linear_operator(H), vec(b)), LinearSolve.KrylovJL_CG(); Pl = VCycle(H), reltol = 1.0e-11, abstol = 0.0)
    @test LinearSolve.SciMLBase.successful_retcode(s); @test s.u ≈ vec(u) rtol = 1.0e-8
end

# The matrix of a linear map on vectors of length `n`, column by column.
columns(f!, n) = reduce(hcat, [f!(zeros(n), Float64.((1:n) .== j)) for j in 1:n])

@testset "fixed dofs: the operator and the preconditioner are symmetric, and the identity there" begin
    for (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3)), n in ((4, 6, 4), (8, 6, 8))
        nodes = (n .+ 1..., F); h = 1 ./ n; terms = [(law, collect(1:F), wave(n))]; free = free_except_west(nodes)
        film = fill(0.1, nodes); w = zeros(nodes); w[1:2, :, :, :] .= 0.01       # half of the weights on fixed nodes
        H = hierarchy(terms, h, film, free; shifts = [(w, 2.0)]); N = length(free)
        s = vec(w .* free); A = Matrix(assemble(terms, h, film, free)) + 2 .* s .* s'
        @test columns((y, x) -> mul!(y, H, x), N) ≈ A
        M = columns((y, x) -> ldiv!(y, VCycle(H), x), N); fixed = findall(iszero, vec(free))
        @test M ≈ M'
        @test M[fixed, :] == Matrix{Float64}(I, N, N)[fixed, :]
    end
end

@testset "a start or a load that is nonzero on fixed dofs" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = free_except_west(nodes); w = zeros(nodes); w[1:2, :, :, :] .= 0.01
    for shifts in (Tuple{Array{Float64, 4}, Float64}[], [(w, 2.0)])
        H = hierarchy([(DiffusionLaw(), [1], ones(n))], 1 ./ n, zeros(nodes), free; shifts); L = linear_operator(H)
        b = vec(free) ./ 8^3; u0 = vec(1 .- free); u = zeros(nodes); solve!(u, reshape(b, nodes), H; tol = 1.0e-10)
        for load in (b, b + 3u0), M in (I, VCycle(H))
            x, stats = Krylov.cg(L, load, u0; M, atol = 0.0, rtol = 1.0e-10)
            @test stats.solved
            @test x ≈ vec(u) + (load - b) rtol = 1.0e-7
        end
        # like `cg` above, this reported success with other values on the free dofs when the operator read the fixed columns
        x, stats = Krylov.gmres(L, b, u0; atol = 0.0, rtol = 1.0e-10)
        @test stats.solved
        @test x ≈ vec(u) rtol = 1.0e-7
    end
end

@testset "vectors of another number type than the hierarchy" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = free_except_west(nodes); fixed = findall(iszero, vec(free)); on = findall(!iszero, vec(free))
    w = zeros(Float32, nodes); w[1:2, :, :, :] .= 0.01
    H = hierarchy([(DiffusionLaw(), [1], Float32.(wave(n)))], 1 ./ n, zeros(Float32, nodes), Float32.(free); shifts = [(w, 2.0)])
    x = vec(load(nodes)) ./ 3; masked = x .* vec(free)     # not representable in Float32
    y = mul!(similar(x), H, x)
    @test y[fixed] == x[fixed]
    work = only(H.wide); @test eltype(work) == Float64 && mul!(similar(x), H, x) == y && only(H.wide) === work
    exact = VoxelMultigrid.apply!(zeros(nodes), reshape(masked, nodes), H.levels[1])
    s = H.shifts[1][1]; exact .+= 2 .* dot(s, masked) .* s
    @test y[on] ≈ vec(exact)[on] rtol = 1.0e-13
    z = mul!(similar(x, ComplexF64), H, x .+ 2im .* x)
    @test z ≈ (1 + 2im) .* y rtol = 1.0e-13
    v = ldiv!(similar(x), VCycle(H), x); v32 = ldiv!(zeros(Float32, length(x)), VCycle(H), Float32.(x))
    @test v[fixed] == x[fixed]
    @test v[on] == v32[on]
end

@testset "shift weights on fixed nodes do not count towards overflow" begin
    T = Float32; n = (8, 8, 8); nodes = (n .+ 1..., 1); free = T.(free_except_west(nodes)); k = ones(T, n)
    kept = zeros(T, nodes); kept[end, :, :, :] .= 1
    build(w, g) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(T, nodes), free; shifts = [(w, g)])
    for dropped in (1.0f30, Inf32, NaN32)
        w = copy(kept); w[1, :, :, :] .= dropped
        for H in (build(w, 1.0e10), update_hierarchy!(build(kept, 1.0); shifts = [(w, 1.0e10)]))
            @test H.shifts[1][1] == kept && H.coarse == build(kept, 1.0e10).coarse
        end
    end
    @test_throws ArgumentError build(kept, 1.0e37)
end

@testset "fixed entries that the hierarchy's type cannot hold" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = free_except_west(nodes); fixed = findall(iszero, vec(free)); on = findall(!iszero, vec(free))
    H = hierarchy([(DiffusionLaw(), [1], ones(Float32, n))], 1 ./ n, zeros(Float32, nodes), Float32.(free); shifts = [(Float32.(free), 1.0)])
    r = vec(load(nodes)); masked = r .* vec(free); r[fixed] .= 1.0e40
    for op! in ((y, x) -> mul!(y, H, x), (y, x) -> ldiv!(y, VCycle(H), x))
        y = op!(similar(r), r); z = op!(similar(r), masked)
        @test y[fixed] == r[fixed]
        @test y[on] == z[on] && all(isfinite, y)
    end
    w = Float64.(free); w[1, :, :, :] .= 1.0e40; w[1, 1, 1, 1] = 1.0e-50
    @test update_hierarchy!(H; shifts = [(w, 1.0)]).shifts[1][1] == Float32.(free)
    w[2, 3, 4, 1] = 1.0e40
    @test_throws ArgumentError update_hierarchy!(H; shifts = [(w, 1.0)])
    @test H.shifts[1][1] == Float32.(free)
end

@testset "the overflow check of a shift sums as the refresh does" begin
    T = Float32; n = (8, 8, 8); nodes = (n .+ 1..., 1); free = T.(free_except_west(nodes)); k = ones(T, n)
    # many weights each below the last digit of one large one, so that ways of summing them differ
    w = fill(3 * T(2)^-25, nodes); w[2, 1, 1, 1] = 1; kept = w .* free
    build(g) = hierarchy([(DiffusionLaw(), [1], k)], 1 ./ n, zeros(T, nodes), free; shifts = [(w, g)])
    overflow = 2.0^128 - 2.0^103      # the least number that rounds to `Inf32`
    largest = Float64(maximum(kept)); totals = Float64.((sum(kept), dot(w, free)))
    for total in (totals..., sum(totals) / 2), nudge in (-1.0e-8, 1.0e-8)
        g = overflow / (largest * total) * (1 + nudge)
        if isfinite(T(g * largest * Float64(sum(kept))))
            @test all(isfinite, build(g).levels[1].t)      # where `refresh!` adds the exchange to the diagonal
        else
            @test_throws ArgumentError build(g)
        end
    end
end

@testset "an update from the work array that the shift check writes" begin
    n = (8, 8, 8); nodes = (n .+ 1..., 1); free = free_except_west(nodes); w = zeros(nodes); w[2, :, :, :] .= 0.01; film = fill(0.1, nodes)
    H = hierarchy([(DiffusionLaw(), [1], ones(n))], 1 ./ n, zeros(nodes), free; shifts = [(w, 1.0), (w, 1.0)])
    work = H.levels[1].t
    work .= film; update_hierarchy!(H; diag = work, shifts = [(w, 2.0), (w, 3.0)])
    @test H.levels[1].diag == film && first.(H.shifts) == [w, w]
    work .= film; update_hierarchy!(H; shifts = [(w, 2.0), (work, 3.0)])
    @test first.(H.shifts) == [w, film .* free]
end

@testset "a coarse grid without free dofs" begin
    n = (16, 16, 16); nodes = (n .+ 1..., 1); free = zeros(nodes); free[2, 2, 2, 1] = 1     # no coarse node lands on it
    H = hierarchy([(DiffusionLaw(), [1], ones(n))], 1 ./ n, zeros(nodes), free)
    u = zeros(nodes); solve!(u, free, H; tol = 1.0e-10)
    @test vec(u) ≈ assemble([(DiffusionLaw(), [1], ones(n))], 1 ./ n, zeros(nodes), free) \ vec(free)
end
