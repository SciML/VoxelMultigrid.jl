using Test, LinearAlgebra, VoxelMultigrid, CUDA, AMDGPU
import LinearSolve, SciMLOperators

# `AMDGPU.functional()` is about the ROCm libraries, which a machine with only an NVIDIA GPU can have too.
function has_amd_device()
    AMDGPU.functional() || return false
    try
        return !isempty(AMDGPU.devices())
    catch err
        occursin("no device", sprint(showerror, err)) || rethrow()     # HIP throws this instead of listing none
        return false
    end
end

# Every backend that works on this machine is checked. No GPU at all must fail this group, not pass it with nothing run.
const BACKENDS = Pair{String, Any}[]
CUDA.functional() && push!(BACKENDS, "CUDA" => CuArray)
has_amd_device() && push!(BACKENDS, "AMDGPU" => ROCArray)
@test !isempty(BACKENDS)
@info "GPU backends under test" first.(BACKENDS)
CUDA.allowscalar(false)
AMDGPU.allowscalar(false)

# The grids are large enough that the finest levels run as kernels with more than one workgroup.
const N = (24, 16, 10)
wave(T, n, a) = T[1 + 0.9 * sin(a * i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + a) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
load(T, nodes) = T[sin(i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)]
clamped(T, nodes) = (free = ones(T, nodes); free[1, :, :, :] .= 0; free)
face(T, nodes, i, value) = (w = zeros(T, nodes); w[i, :, :, :] .= value; w)
tolerances(T) = T == Float64 ? (1.0e-10, 1.0e-7) : (1.0e-4, 1.0e-2)

"Every coefficient-dependent array of `H` agrees with the one in `G`, to rounding."
function same_hierarchy(H, G)
    close_to(a, b) = isapprox(Array(a), Array(b); rtol = 100eps(eltype(b)))
    return length(H.levels) == length(G.levels) && close_to(H.coarse, G.coarse) && all(zip(H.levels, G.levels)) do (a, b)
        close_to(a.diag, b.diag) && close_to(a.dinv, b.dinv) && all(close_to(s.k, t.k) for (s, t) in zip(a.terms, b.terms))
    end
end

# A film in `diag`, a rank-one term and, for diffusion, a second law, so that every term of the operator runs.
function problem(to, T, law, F; a = 5, g = 2.0, weights = identity)
    nodes = (N .+ 1..., F)
    k = to(wave(T, N, a))
    terms = F == 1 ? [(law, [1], k), (ExchangeLaw(), [1], to(fill(T(2), N)))] : [(law, collect(1:F), k)]
    return hierarchy(
        terms, (0.1, 0.1, 0.12), to(face(T, nodes, N[1] + 1, 0.3)), to(clamped(T, nodes));
        shifts = [(to(weights(face(T, nodes, 2, 0.01))), g)]
    )
end

@testset "$backend, $T, $(nameof(typeof(law)))" for (backend, to) in BACKENDS, T in (Float64, Float32),
        (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3))

    tol, rtol = tolerances(T)
    nodes = (N .+ 1..., F)
    b = load(T, nodes) .* clamped(T, nodes)
    host, H = problem(identity, T, law, F), problem(to, T, law, F)
    @test H.coarse isa to
    @test same_hierarchy(H, host)

    x = vec(b)
    @test Array(mul!(similar(to(x)), H, to(x))) ≈ mul!(similar(x), host, x) rtol = sqrt(eps(T))

    u, gu = zeros(T, nodes), to(zeros(T, nodes))
    iterations = solve!(u, b, host; tol)
    @test solve!(gu, to(b), H; tol) == iterations
    @test Array(gu) ≈ u rtol = rtol

    solve_with(H, b) = LinearSolve.solve(
        LinearSolve.LinearProblem(linear_operator(H), b), LinearSolve.KrylovJL_CG();
        Pl = VCycle(H), reltol = T(tol), abstol = zero(T)
    )
    expected, actual = solve_with(host, x), solve_with(H, to(x))
    @test LinearSolve.SciMLBase.successful_retcode(actual)
    @test actual.u isa to
    @test actual.iters == expected.iters
    @test Array(actual.u) ≈ expected.u rtol = rtol

    # `update_hierarchy!` against new hierarchies, through the operator of the SciML problem too
    cache = LinearSolve.init(
        LinearSolve.LinearProblem(
            linear_operator(H; update_func! = (H, u, p, t) -> update_hierarchy!(H, F == 1 ? (p, p) : (p,)), p = to(wave(T, N, 5))), to(x)
        ),
        LinearSolve.KrylovJL_CG(); Pl = VCycle(H), reltol = T(tol), abstol = zero(T)
    )
    LinearSolve.solve!(cache)
    SciMLOperators.update_coefficients!(cache.A, nothing, to(wave(T, N, 2)), zero(T))
    fresh(to) = (G = problem(to, T, law, F; a = 2); F == 1 ? update_hierarchy!(G, (to(wave(T, N, 2)), to(wave(T, N, 2)))) : G)
    @test same_hierarchy(H, fresh(to))
    @test same_hierarchy(H, fresh(identity))
    again, once = LinearSolve.solve!(cache), solve_with(fresh(identity), x)
    @test again.iters == once.iters
    @test Array(again.u) ≈ once.u rtol = rtol

    film = face(T, nodes, N[1] + 1, 0.7)
    update_hierarchy!(H; diag = to(film), shifts = [(to(face(T, nodes, 3, 0.02)), 4.0)])
    update_hierarchy!(host, F == 1 ? (wave(T, N, 2), wave(T, N, 2)) : (wave(T, N, 2),); diag = film, shifts = [(face(T, nodes, 3, 0.02), 4.0)])
    @test same_hierarchy(H, host)
    u, gu = zeros(T, nodes), to(zeros(T, nodes))
    @test solve!(gu, to(b), H; tol) == solve!(u, b, host; tol)
    @test Array(gu) ≈ u rtol = rtol
end

@testset "$backend, rank-one weights without the axis of a single field, $T" for (backend, to) in BACKENDS, T in (Float64, Float32)
    tol, rtol = tolerances(T)
    nodes = (N .+ 1..., 1)
    b = load(T, nodes) .* clamped(T, nodes)
    u, gu = zeros(T, nodes), to(zeros(T, nodes))
    iterations = solve!(u, b, problem(identity, T, DiffusionLaw(), 1); tol)
    H = problem(to, T, DiffusionLaw(), 1; weights = w -> w[:, :, :, 1])
    @test solve!(gu, to(b), H; tol) == iterations
    @test Array(gu) ≈ u rtol = rtol
end

@testset "$backend, an update from the hierarchy's own arrays" for (backend, to) in BACKENDS
    n = (8, 8, 8)
    nodes = (n .+ 1..., 1)
    a, b = wave(Float64, n, 5), wave(Float64, n, 2)
    v, w = face(Float64, nodes, 2, 0.01), face(Float64, nodes, 3, 0.02)
    build(to, a, b, shifts) = hierarchy(
        [(DiffusionLaw(), [1], to(a)), (ExchangeLaw(), [1], to(b))], 1 ./ n, to(zeros(nodes)), to(clamped(Float64, nodes));
        shifts = [(to(x), g) for (x, g) in shifts]
    )
    H = build(to, a, b, [(v, 1.0), (w, 2.0)])
    s, t = H.levels[1].terms
    swapped = [(w, 2.0), (v, 1.0)]
    update_hierarchy!(H, (t.k, s.k); shifts = reverse(H.shifts))
    @test same_hierarchy(H, build(identity, b, a, swapped))
    @test [(Array(x), g) for (x, g) in H.shifts] == swapped     # `same_hierarchy` does not see them on finer grids
    # a view of the other array is read after that one is written
    update_hierarchy!(H, (t.k, view(s.k, :, :, :)))
    @test same_hierarchy(H, build(identity, a, b, swapped))
end

@testset "$backend, an update from a wider number type" for (backend, to) in BACKENDS
    n = (8, 8, 8)
    nodes = (n .+ 1..., 1)
    build(to) = hierarchy(
        [(DiffusionLaw(), [1], to(ones(Float32, n)))], 1 ./ n, to(zeros(Float32, nodes)), to(clamped(Float32, nodes))
    )
    k = wave(Float64, n, 5)
    H = update_hierarchy!(build(to), [to(k)])
    @test same_hierarchy(H, update_hierarchy!(build(identity), [k]))
    @test_throws ArgumentError update_hierarchy!(H, [to(fill(1.0e40, n))])
end

# Without the outer faces the coarse matrix is singular and takes the eigenvalue route; with one grid it is the whole problem.
@testset "$backend, singular and single-grid coarse problems, $T, $n" for (backend, to) in BACKENDS, T in (Float64, Float32),
        n in ((16, 16, 16), (5, 5, 5))

    nodes = (n .+ 1..., 1)
    b = zeros(T, nodes)
    b[1] = 1
    b[end] = -1
    film = n == (5, 5, 5) ? face(T, nodes, 1, 0.1) : zeros(T, nodes)
    build(to) = hierarchy([(DiffusionLaw(), [1], to(wave(T, n, 3)))], 1 ./ n, to(film), to(ones(T, nodes)))
    u, gu = zeros(T, nodes), to(zeros(T, nodes))
    tol = T == Float64 ? 1.0e-8 : 1.0e-4
    iterations = solve!(u, b, build(identity); tol)
    @test solve!(gu, to(b), build(to); tol) == iterations
    # without the film the solution is only fixed up to a constant
    comparable(v) = n == (16, 16, 16) ? v .- sum(v) / length(v) : v
    @test comparable(Array(gu)) ≈ comparable(u) rtol = 100tol
end
