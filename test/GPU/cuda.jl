using Test, LinearAlgebra, VoxelMultigrid, CUDA

# A missing GPU must fail this group, not pass it with nothing run.
@test CUDA.functional()
CUDA.allowscalar(false)

# The same problem solved on the host and on the GPU. The grid is large enough that
# the finest levels run as kernels with more than one block.
function host_and_gpu(::Type{T}, law, F, n; tol) where {T}
    h = (1 / n[1], 1 / n[2], 1 / n[3])
    nodes = (n .+ 1..., F)
    k = T[1 + 0.9 * sin(5i / n[1]) * cos(4j / n[2]) * sin(3l / n[3] + 1) for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
    free = ones(T, nodes)
    free[1, :, :, :] .= 0
    b = T[sin(i[1] + 2i[2] - i[3] + i[4]) for i in CartesianIndices(nodes)] .* free
    solve_on(to) = begin
        H = hierarchy([(law, collect(1:F), to(k))], h, to(zeros(T, nodes)), to(free))
        u = to(zeros(T, nodes))
        iterations = solve!(u, to(b), H; tol)
        x = to(vec(b))
        y = similar(x)
        mul!(y, H, x .* to(vec(free)))
        (Array(u), iterations, Array(y))
    end
    return solve_on(identity), solve_on(CuArray)
end

@testset "CUDA agrees with the host, $T, $(nameof(typeof(law)))" for T in (Float64, Float32),
        (law, F) in ((DiffusionLaw(), 1), (ElasticLaw(0.3), 3))

    tol, rtol = T == Float64 ? (1.0e-10, 1.0e-7) : (1.0e-4, 1.0e-2)
    (u, iterations, y), (gu, giterations, gy) = host_and_gpu(T, law, F, (24, 16, 10); tol)
    @test gy ≈ y rtol = sqrt(eps(T))
    @test gu ≈ u rtol = rtol
    @test abs(giterations - iterations) <= 2
end

@testset "an update on the GPU agrees with a new hierarchy, $T" for T in (Float64, Float32)
    n = (24, 16, 10)
    nodes = (n .+ 1..., 1)
    free = ones(T, nodes)
    free[1, :, :, :] .= 0
    k = T[1 + i / n[1] + j / n[2] for i in 1:n[1], j in 1:n[2], l in 1:n[3]]
    build(k) = hierarchy([(DiffusionLaw(), [1], CuArray(k))], 1 ./ n, CuArray(zeros(T, nodes)), CuArray(free))
    H = update_hierarchy!(build(ones(T, n)), [CuArray(k)])
    G = build(k)
    @test Array(H.coarse) ≈ Array(G.coarse)
    @test all(Array(a.dinv) ≈ Array(b.dinv) for (a, b) in zip(H.levels, G.levels))
end
