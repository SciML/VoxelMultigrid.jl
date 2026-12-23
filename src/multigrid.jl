# Matrix-free solver for symmetric cell laws on a voxel grid: conjugate gradients preconditioned by geometric
# multigrid with a Chebyshev smoother. One source for CPU and GPU; no matrix is assembled.
# Fields are the last index of a 4D node array `u[i, j, k, f]`; a property is a 3D cell array.

"""
Run `body(I, out, args...)` for every index tuple `I` of `range`: on threads for host arrays, as a kernel for
the arrays of a GPU package, whose extension adds the method.
"""
function run_kernel!(body::F, out::Array, range, args...) where {F}
    slices = CartesianIndices(Base.front(range)); m = last(range)
    if length(slices) * m < 4096
        for k in 1:m, I in slices
            body((Tuple(I)..., k), out, args...)
        end
    else
        Threads.@threads for k in 1:m
            for I in slices
                body((Tuple(I)..., k), out, args...)
            end
        end
    end
    return out
end

"One law of an operator on one level: its element matrix, the fields it acts on and its property per voxel."
struct LevelTerm{A, M, F}
    k::A
    Ke::M                     # 8F x 8F
    fields::NTuple{F, Int}
    diagonal::Matrix{Float64} # 8 x F, on the host
end

# Row `row` of K_e times the fields' values at the corners of cell `c`.
@inline function element_row(Ke, u, c, fields::NTuple{F, Int}, row) where {F}
    t = zero(eltype(u))
    @inbounds for g in 1:F, ez in 0:1, ey in 0:1, ex in 0:1
        t += Ke[8 * (g - 1) + 1 + ex + 2ey + 4ez, row] * u[c[1] + ex, c[2] + ey, c[3] + ez, fields[g]]     # K_e is symmetric
    end
    return t
end
# (Σ_cells k_e K_e u_e) at node I, field number f of the law: the node gathers its (up to) 8 cells.
@inline function node_row(u, k, Ke, fields, I, f)
    s = zero(eltype(u)); n = size(k)
    @inbounds for dz in 0:1, dy in 0:1, dx in 0:1
        c = (I[1] - dx, I[2] - dy, I[3] - dz)
        (1 <= c[1] <= n[1] && 1 <= c[2] <= n[2] && 1 <= c[3] <= n[3]) || continue
        s += k[c[1], c[2], c[3]] * element_row(Ke, u, c, fields, 8 * (f - 1) + 1 + dx + 2dy + 4dz)
    end
    return s
end
@inline function gather_term!(I, y, u, k, Ke, fields)
    return @inbounds for f in 1:length(fields)
        y[I[1], I[2], I[3], fields[f]] += node_row(u, k, Ke, fields, I, f)
    end
end
# The property summed over the cells of each node with the corner's diagonal entry of K_e.
@inline function add_diagonal!(I, d, k, corner, f)
    n = size(k); s = zero(eltype(d))
    return @inbounds begin
        for dz in 0:1, dy in 0:1, dx in 0:1
            c = (I[1] - dx, I[2] - dy, I[3] - dz)
            (1 <= c[1] <= n[1] && 1 <= c[2] <= n[2] && 1 <= c[3] <= n[3]) && (s += k[c[1], c[2], c[3]] * corner[1 + dx + 2dy + 4dz])
        end
        d[I[1], I[2], I[3], f] += s
    end
end
# Between grids, `s` is how many fine cells make a coarse one along each axis, 1 or 2.
@inline function coarsen_cells!(I, kc, k, s)
    t = zero(eltype(kc))
    @inbounds for c in 0:1, b in 0:1, a in 0:1
        t += k[s[1] * I[1] - a * (s[1] - 1), s[2] * I[2] - b * (s[2] - 1), s[3] * I[3] - c * (s[3] - 1)]
    end
    return @inbounds kc[I[1], I[2], I[3]] = t / 8
end
@inline parents(i, s) = s == 1 ? (i, i) : ((i + 1) >> 1, (i + 2) >> 1)
@inline function add_prolonged!(I, u, c, s)
    t = zero(eltype(u))
    @inbounds for z in parents(I[3], s[3]), y in parents(I[2], s[2]), x in parents(I[1], s[1])
        t += c[x, y, z, I[4]]
    end
    return @inbounds u[I[1], I[2], I[3], I[4]] += t / 8
end
@inline function restrict_nodes!(I, c, r, s)
    m = size(r); t = zero(eltype(c))
    @inbounds for dz in (1 - s[3]):(s[3] - 1), dy in (1 - s[2]):(s[2] - 1), dx in (1 - s[1]):(s[1] - 1)
        f = (s[1] * (I[1] - 1) + 1 + dx, s[2] * (I[2] - 1) + 1 + dy, s[3] * (I[3] - 1) + 1 + dz)
        (1 <= f[1] <= m[1] && 1 <= f[2] <= m[2] && 1 <= f[3] <= m[3]) || continue
        t += r[f[1], f[2], f[3], I[4]] / (1 << (abs(dx) + abs(dy) + abs(dz)))
    end
    return @inbounds c[I[1], I[2], I[3], I[4]] = t
end
@inline inject_nodes!(I, c, f, s) = @inbounds c[I[1], I[2], I[3], I[4]] = f[s[1] * (I[1] - 1) + 1, s[2] * (I[2] - 1) + 1, s[3] * (I[3] - 1) + 1, I[4]]

"""
One grid level of `Σ_terms k_e K_e + diag`, restricted to the free dofs (`free` is 1 or 0) and the identity on
the fixed ones. `dinv` is the inverse diagonal; `r`, `u`, `t`, `p` are work arrays.
"""
struct Level{A, T <: Tuple}
    terms::T; diag::A; free::A; dinv::A; r::A; u::A; t::A; p::A
end
function Level(terms::Tuple, diag, free)
    d = copy(diag); nodes = size(d)[1:3]; E = eltype(d)
    for t in terms, (i, f) in enumerate(t.fields)
        run_kernel!(add_diagonal!, d, nodes, t.k, Tuple(E.(t.diagonal[:, i])), f)
    end
    @. d = ifelse(free > 0, 1 / d, zero(E))
    return Level(terms, diag, free, d, similar(d), similar(d), similar(d), similar(d))
end

"`y = A u` on level `l`, for `u` zero on the fixed dofs."
function apply!(y, u, l::Level)
    @. y = l.diag * u
    for t in l.terms
        run_kernel!(gather_term!, y, size(y)[1:3], u, t.k, t.Ke, t.fields)
    end
    y .*= l.free
    return y
end

"A symmetric rank-one term `g w w'` of the operator, as `(w, g)`."
const Shift{A} = Tuple{A, Float64}

struct Hierarchy{L, M, S}
    levels::L
    steps::Vector{NTuple{3, Int}}  # fine cells per coarse cell, from each level to the next
    coarse::M          # inverse of the last level
    top::Vector{Float64}  # bound on the largest eigenvalue of D⁻¹A, per level
    shifts::S
end

const ELEMENTS = Dict{Any, Tuple{Matrix{Float64}, Float64}}(); const ELEMENTS_LOCK = ReentrantLock()
"The element matrix of `law` on a voxel with sides `h`, and the largest eigenvalue of its diagonally scaled form, computed once."
element(law, h) = lock(ELEMENTS_LOCK) do
    get!(ELEMENTS, (law, h)) do
        K = element_matrix(law, h); d = 1 ./ sqrt.(LinearAlgebra.diag(K)); (K, opnorm(Symmetric(d .* K .* d')))
    end
end

"""
    hierarchy(terms, h, diag, free; shifts = []) -> Hierarchy

Multigrid levels under the operator with `terms` `(law, fields, k)`, voxel sides `h`, nodal diagonal `diag` and
mask `free`. Coarse levels average the property and rebuild the element matrix at the wider spacing; an axis whose
cell count is odd or down to 2 keeps its spacing while the others go on.
The smoother's eigenvalue bound is the largest over the elements, `max λ(D_e⁻¹ K_e)`, which bounds the assembled one.
"""
function hierarchy(terms, h, diag, free; shifts = Shift{typeof(diag)}[])
    E = eltype(diag); levels = Any[]; steps = NTuple{3, Int}[]; top = Float64[]; ks = [k for (_, _, k) in terms]
    dg = isempty(shifts) ? diag : diag .+ sum(E(g) .* w .* sum(w) for (w, g) in shifts)     # the coarse grids see a rank-one term as an exchange
    first_diag = diag
    while true
        level_terms = map(terms, ks) do (law, fields, _), k
            K = first(element(law, h)); Ke = similar(diag, size(K)...); copyto!(Ke, E.(K))
            LevelTerm(k, Ke, NTuple{length(fields), Int}(fields), reshape(LinearAlgebra.diag(K), 8, :))
        end
        push!(top, maximum(last(element(law, h)) for (law, _, _) in terms))
        push!(levels, Level(Tuple(level_terms), isempty(levels) ? first_diag : dg, free))
        n = size(first(ks))
        s = ntuple(d -> iseven(n[d]) && n[d] > 2 ? 2 : 1, 3)
        maximum(s) == 2 && prod(n .+ 1) * size(diag, 4) > 600 || break
        push!(steps, s); cells = n .÷ s; nodes = (cells .+ 1..., size(diag, 4)); h = s .* h
        ks = [run_kernel!(coarsen_cells!, similar(k, cells), cells, k, s) for k in ks]
        dg = run_kernel!(restrict_nodes!, similar(diag, nodes), nodes, dg, s); free = run_kernel!(inject_nodes!, similar(free, nodes), nodes, free, s)
    end
    A = Matrix(assemble([(law, fields, Array(k)) for ((law, fields, _), k) in zip(terms, ks)], h, Array(length(levels) == 1 ? first_diag : dg), Array(free)))
    length(levels) == 1 && for (w, g) in shifts
        v = Float64.(vec(Array(w))) .* vec(Array(free)); A = A .+ g .* v .* v'
    end     # here nothing finer adds them
    M = similar(diag, size(A)...); copyto!(M, E.(dense_inverse(A, vec(Array(free)))))
    return Hierarchy(Tuple(levels), steps, M, top, shifts)
end
"Inverse of the coarsest matrix on its free dofs, zero elsewhere. A mode that no coarse dof holds is left to the finer grids."
function dense_inverse(A, free)
    on = findall(>(0), free); inverse = zeros(size(A)); S = Symmetric(Float64.(A[on, on])); F = cholesky(S; check = false)
    if issuccess(F) && minimum(LinearAlgebra.diag(F.U)) > 1.0e-7 * maximum(LinearAlgebra.diag(F.U))
        inverse[on, on] = inv(F)
    else
        V = eigen(S); cut = 1.0e-10 * maximum(V.values); inverse[on, on] = V.vectors * ((λ -> λ > cut ? 1 / λ : 0.0).(V.values) .* V.vectors')
    end
    return inverse
end

"Chebyshev smoothing of degree `degree` for `A u = r` on the upper part `[top / 6, top]` of the spectrum of `D⁻¹A`; from zero when `zero_start`."
function smooth!(l::Level, top, degree, zero_start)
    E = eltype(l.u); b, a = 1.05top, top / 6; θ, δ = (b + a) / 2, (b - a) / 2; σ = θ / δ; ρ = 1 / σ
    if zero_start
        l.t .= l.r; fill!(l.u, 0)
    else
        apply!(l.t, l.u, l); @. l.t = l.r - l.t
    end
    @. l.p = l.dinv * l.t / E(θ); l.u .+= l.p
    for _ in 2:degree
        apply!(l.t, l.u, l); ρn = 1 / (2σ - ρ)
        @. l.p = E(ρn * ρ) * l.p + E(2ρn / δ) * l.dinv * (l.r - l.t); l.u .+= l.p; ρ = ρn
    end
    return l.u
end
function vcycle!(H::Hierarchy, i = 1; degree = 3)
    l = H.levels[i]
    i == length(H.levels) && return (mul!(vec(l.u), H.coarse, vec(l.r)); l.u)
    smooth!(l, H.top[i], degree, true)
    apply!(l.t, l.u, l); @. l.t = l.r - l.t
    c = H.levels[i + 1]; run_kernel!(restrict_nodes!, c.r, size(c.r), l.t, H.steps[i]); c.r .*= c.free
    vcycle!(H, i + 1; degree); run_kernel!(add_prolonged!, l.u, size(l.u), c.u, H.steps[i]); l.u .*= l.free
    return smooth!(l, H.top[i], degree, false)
end

"The solver's operator on the finest level: `apply!` and the rank-one terms."
function apply!(y, u, H::Hierarchy)
    apply!(y, u, H.levels[1])
    for (w, g) in H.shifts
        y .+= eltype(y)(g * dot(w, u)) .* w
    end
    return y
end

"Conjugate gradients did not reach the tolerance; `iterations` were taken and `residual` is what is left, relative to the load."
struct VoxelSolveError <: Exception
    iterations::Int
    residual::Float64
end
Base.showerror(io::IO, e::VoxelSolveError) = print(
    io, "VoxelSolveError: the voxel solve stalled at a relative residual of ", e.residual, " after ",
    e.iterations, " iterations. Is every field held somewhere, by a fixed value or an exchange?"
)

# The operator and its preconditioner as Krylov solvers take them, on flat vectors.
Base.eltype(H::Hierarchy) = eltype(H.levels[1].diag)
Base.size(H::Hierarchy) = (n = length(H.levels[1].diag); (n, n))
Base.size(H::Hierarchy, d::Integer) = d <= 2 ? size(H)[d] : 1
as_field(x, H::Hierarchy) = reshape(x, size(H.levels[1].diag))
"`y = A x`, for `x` zero on the fixed dofs."
LinearAlgebra.mul!(y::AbstractVector, H::Hierarchy, x::AbstractVector) = (apply!(as_field(y, H), as_field(x, H), H); y)

"The operator of a `hierarchy` for a SciML `LinearProblem`."
function linear_operator(H::Hierarchy)
    x = vec(similar(H.levels[1].diag)); fill!(x, 0)
    return FunctionOperator((y, v, u, p, t) -> mul!(y, H, v), x, x; isinplace = true, issymmetric = true, isposdef = true, isconstant = true)
end

"One V-cycle of a `hierarchy` as a preconditioner for the operator `H`: takes `mul!` and `ldiv!`."
struct VCycle{T <: Hierarchy}
    H::T
end
Base.eltype(P::VCycle) = eltype(P.H)
Base.size(P::VCycle, d...) = size(P.H, d...)
LinearAlgebra.ldiv!(y::AbstractVector, P::VCycle, r::AbstractVector) = (vec(P.H.levels[1].r) .= r; y .= vec(vcycle!(P.H)); y)
LinearAlgebra.mul!(y::AbstractVector, P::VCycle, r::AbstractVector) = ldiv!(y, P, r)

"""
    solve!(u, b, H; tol = 1e-6, maxit = 400) -> iterations

Solve `A u = b` on the free dofs, starting from `u`, to a residual of `tol` times the norm of `b`. Fixed dofs of
`u` are set to zero.
"""
function solve!(u, b, H::Hierarchy; tol = 1.0e-6, maxit = 400)
    free = H.levels[1].free; u .*= free; load = vec(b .* free); size_b = norm(load)
    size_b == 0 && (fill!(u, 0); return 0)
    left() = (q = similar(load); mul!(q, H, vec(u)); q .= load .- q; norm(q) / size_b)
    left() <= tol && return 0
    # Krylov.jl measures its own tolerances in the preconditioner's norm
    x, stats = cg(H, load, vec(copy(u)); M = VCycle(H), atol = zero(eltype(u)), rtol = zero(eltype(u)), itmax = maxit, callback = w -> norm(w.r) <= tol * size_b)
    vec(u) .= x; residual = left()          # of the solution itself: the running residual can vanish without one when the operator is singular
    residual <= max(100tol, sqrt(eps(real(eltype(u))))) && stats.niter < maxit || throw(VoxelSolveError(stats.niter, residual))
    return stats.niter
end

"""
    assemble(terms, h, diag, free) -> SparseMatrixCSC

The operator as a matrix, for tests and independent checks: rows and columns in the order of `vec(u)`.
"""
function assemble(terms, h, diag, free)
    nodes = size(diag)[1:3]; L = LinearIndices(nodes); N = prod(nodes); I, J, V = Int[], Int[], Float64[]
    for (law, fields, k) in terms
        K = first(element(law, h))
        for c in CartesianIndices(k)
            ids = [(f - 1) * N + L[c + CartesianIndex(a, b, d)] for f in fields for d in 0:1 for b in 0:1 for a in 0:1] |> vec
            for q in eachindex(ids), p in eachindex(ids)
                push!(I, ids[p]); push!(J, ids[q]); push!(V, k[c] * K[p, q])
            end
        end
    end
    A = sparse(I, J, V, length(diag), length(diag)) + spdiagm(vec(Float64.(diag))); P = spdiagm(vec(Float64.(free)))
    return P * A * P + (LinearAlgebra.I - P)
end
