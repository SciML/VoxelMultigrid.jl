# Matrix-free solver for symmetric cell laws on a voxel grid: conjugate gradients preconditioned by geometric
# multigrid with a Chebyshev smoother. One source for CPU and GPU; no matrix is assembled.
# Fields are the last index of a 4D node array `u[i, j, k, f]`; a property is a 3D cell array.

"""
Run `body(I, out, args...)` for every index tuple `I` of `range`: on threads for host arrays, as a kernel for
the arrays of a GPU package, whose extension adds the method.
"""
function run_kernel!(body::F, out::Array, range, args::Vararg{Any, N}) where {F, N}     # `N` makes Julia compile it for the types of `args`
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
    K::Matrix{Float64}        # the same matrix on the host, in full precision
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
Level(terms::Tuple, diag, free) = Level(terms, diag, free, similar(diag), similar(diag), similar(diag), similar(diag), similar(diag))

corner_diagonal(::Type{E}, K, f) where {E} = ntuple(c -> E(K[8 * (f - 1) + c, 8 * (f - 1) + c]), 8)
"Recompute the inverse diagonal of level `l` from its properties and `diag`."
function refresh_diagonal!(l::Level)
    d = l.dinv; E = eltype(d); d .= l.diag
    for t in l.terms, (i, f) in enumerate(t.fields)
        run_kernel!(add_diagonal!, d, size(d)[1:3], t.k, corner_diagonal(E, t.K, i), f)
    end
    @. d = ifelse(l.free > 0, 1 / d, zero(E))
    return l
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

"Host storage to invert the coarsest matrix in: its free dofs, their row numbers (0 when fixed), the matrix on them and the full inverse."
struct CoarseWork{E}
    on::Vector{Int}
    row::Vector{Int}
    A::Matrix{Float64}
    inverse::Matrix{E}    # the hierarchy's own `coarse` when that is on the host
end

struct Hierarchy{L, M, S, E}
    levels::L
    steps::Vector{NTuple{3, Int}}  # fine cells per coarse cell, from each level to the next
    coarse::M          # inverse of the last level
    top::Vector{Float64}  # bound on the largest eigenvalue of D⁻¹A, per level
    shifts::S
    work::CoarseWork{E}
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
The hierarchy keeps copies of the properties, `diag` and the shifts; [`update_hierarchy!`](@ref) changes them.
"""
function hierarchy(terms, h, diag, free; shifts = Shift{typeof(diag)}[])
    E = eltype(diag); levels = Any[]; steps = NTuple{3, Int}[]; top = Float64[]
    ks = [similar(k, at_least(E, k)) for (_, _, k) in terms]; dg = similar(diag); free = copy(convert(typeof(dg), free))
    while true
        level_terms = map(terms, ks) do (law, fields, _), k
            K = first(element(law, h)); Ke = similar(diag, size(K)...); copyto!(Ke, E.(K))
            LevelTerm(k, Ke, NTuple{length(fields), Int}(fields), K)
        end
        push!(top, maximum(last(element(law, h)) for (law, _, _) in terms))
        push!(levels, Level(Tuple(level_terms), dg, free))
        n = size(first(ks))
        s = ntuple(d -> iseven(n[d]) && n[d] > 2 ? 2 : 1, 3)
        maximum(s) == 2 && prod(n .+ 1) * size(diag, 4) > 600 || break
        push!(steps, s); cells = n .÷ s; nodes = (cells .+ 1..., size(diag, 4)); h = s .* h
        ks = [similar(k, cells) for k in ks]; dg = similar(diag, nodes)
        free = run_kernel!(inject_nodes!, similar(free, nodes), nodes, free, s)
    end
    mask = vec(Array(free)); on = findall(>(0), mask); row = zeros(Int, length(mask)); row[on] = eachindex(on)
    M = similar(diag, length(mask), length(mask)); inverse = M isa Matrix ? M : Matrix{E}(undef, size(M))
    work = CoarseWork(on, row, zeros(length(on), length(on)), inverse)
    shifts = collect(shifts); own_shifts = [(similar(w, at_least(E, w)), Float64(g)) for (w, g) in shifts]
    H = Hierarchy(Tuple(levels), steps, M, top, own_shifts, work)
    return update_hierarchy!(H, [k for (_, _, k) in terms]; diag, shifts)
end

"The number type to store the coefficients `x` in: that of the hierarchy, `E`, or a wider one that they come in."
at_least(::Type{E}, x) where {E} = (T = promote_type(E, eltype(x)); isconcretetype(T) ? T : E)

"""
    update_hierarchy!(H, ks = nothing; diag = nothing, shifts = nothing) -> H

Change the coefficients of the hierarchy `H` in place and refresh every level: the averaged properties, the diagonals
and the inverse on the coarsest grid. `H` is then what [`hierarchy`](@ref) builds from the new coefficients, without
building it again, and every [`linear_operator`](@ref) and [`VCycle`](@ref) made from `H` follows.

  - `ks`: one property array per term, in the order of the `terms` given to `hierarchy`.
  - `diag`: the new nodal diagonal.
  - `shifts`: the new rank-one terms `(w, g)`, as many as `H` was built with; `g = 0` switches one off.

What is `nothing` stays as it is. The values are copied, so the arrays given here can be reused. The grid, the laws, the
voxel sides and `free` cannot change, nor can the number types: a value that would become zero or infinite in the one `H`
stores throws an `ArgumentError`. So does a shift whose term on the coarse grids, `g w sum(w)`, is infinite there; `g`
itself may be outside their range. An array of the wrong size throws a `DimensionMismatch`. After an error `H` is as it was.
Values that are not finite are taken, and the solves that follow then fail.
"""
function update_hierarchy!(H::Hierarchy, ks = nothing; diag = nothing, shifts = nothing)
    l = first(H.levels)     # first everything that can throw, then the changes
    if ks !== nothing
        length(ks) == length(l.terms) || throw(DimensionMismatch("$(length(ks)) properties for $(length(l.terms)) terms"))
        ks = map((t, k) -> ready(H, "property", t.k, k), l.terms, Tuple(ks))
    end
    diag === nothing || (diag = ready(H, "diag", l.diag, diag))
    if shifts !== nothing
        length(shifts) == length(H.shifts) || throw(DimensionMismatch("$(length(shifts)) shifts for a hierarchy with $(length(H.shifts))"))
        any(((_, g),) -> is_lost(Float64, g), shifts) && throw(lost_error("shift", Float64))
        shifts = [(ready(H, "shift", w, new), Float64(g)) for ((w, _), (new, g)) in zip(H.shifts, shifts)]
        isempty(H.steps) || any(shift -> is_exchange_lost(eltype(H), shift...), shifts) && throw(lost_error("shift", eltype(H)))
    end
    ks === nothing || foreach((t, k) -> copyto!(t.k, k), l.terms, ks)
    diag === nothing || copyto!(l.diag, diag)
    shifts === nothing || for (i, (new, g)) in enumerate(shifts)
        H.shifts[i] = (copyto!(first(H.shifts[i]), new), g)
    end
    return refresh!(H)
end
"`new`, checked against the array `old` of `H` it is to replace, in a form whose `copyto!` cannot fail; a copy only when one is needed."
function ready(H, what, old, new)
    same = length(old) == length(new) && all(d -> size(old, d) == size(new, d), 1:max(ndims(old), ndims(new)))     # (9, 9, 9) is (9, 9, 9, 1)
    same || throw(DimensionMismatch("$what of size $(size(new)), the hierarchy has $(size(old))"))
    T, S = eltype(old), eltype(new)
    S === T || S <: AbstractFloat && promote_type(S, T) === T || !any(x -> is_lost(T, x), new) || throw(lost_error(what, T))
    old isa Array && S <: Union{AbstractFloat, Integer, Rational} || S === T || return T.(new)
    return new !== old && is_stored(H, new) ? copy(new) : new     # another array may be written before this one is read
end
"Whether `x` becomes zero or infinite as a `T`. Rounding is no loss."
is_lost(::Type{T}, x) where {T} = (y = T(x); iszero(y) != iszero(x) || isfinite(y) != isfinite(x))
lost_error(what, T) = ArgumentError("$what has values that are zero or infinite in the hierarchy's $T; build a new hierarchy for them")
"What the rank-one term `g w w'` adds to the diagonal of the coarse grids at a node of weight `w`; `total` is the sum of the weights."
exchange(::Type{E}, g, w, total) where {E} = E(g * w * total)     # multiplied first: `g` alone may not fit in an `E`
"Whether that becomes infinite in `E` for the largest weight."
function is_exchange_lost(::Type{E}, w, g) where {E}
    largest, total = maximum(abs, w), sum(w)
    return all(isfinite, (g, largest, total)) && !isfinite(exchange(E, g, largest, total))
end
"Whether `x` shares memory with coefficients that `H` stores."
function is_stored(H::Hierarchy, x)
    l = first(H.levels); y = unwrapped(x)
    return Base.mightalias(l.diag, y) || any(t -> Base.mightalias(t.k, y), l.terms) || any(shift -> Base.mightalias(first(shift), y), H.shifts)
end
share_memory(x, y) = Base.mightalias(unwrapped(x), unwrapped(y))
unwrapped(x) = (y = parent(x); y === x ? x : unwrapped(y))     # not every wrapper tells `mightalias` whose memory it uses; `PermutedDimsArray` does not

"Recompute everything in `H` that depends on the coefficients of its finest level."
function refresh!(H::Hierarchy)
    l = first(H.levels); E = eltype(H); refresh_diagonal!(l); fine_diag = l.t; fill!(fine_diag, 0)
    for (w, g) in H.shifts
        total = sum(w); @. fine_diag += exchange(E, g, w, total)     # the coarse grids see a rank-one term as an exchange
    end
    fine_diag .+= l.diag
    for (i, s) in enumerate(H.steps)
        fine, c = H.levels[i], H.levels[i + 1]
        foreach((tf, tc) -> run_kernel!(coarsen_cells!, tc.k, size(tc.k), tf.k, s), fine.terms, c.terms)
        run_kernel!(restrict_nodes!, c.diag, size(c.diag), fine_diag, s); fine_diag = c.diag
        refresh_diagonal!(c)
    end
    invert_coarse!(H)
    H.coarse === H.work.inverse || copyto!(H.coarse, H.work.inverse)
    return H
end

on_host(x::Array) = x
on_host(x) = Array(x)
"The coarsest matrix on its free dofs, in `H.work.A`."
function coarse_matrix!(H::Hierarchy)
    (; on, row, A) = H.work; l = last(H.levels); fill!(A, 0)
    for t in l.terms
        each_entry(t.K, t.fields, on_host(t.k), size(l.diag)[1:3]) do i, j, v
            row[i] > 0 && row[j] > 0 && (A[row[i], row[j]] += v)
        end
    end
    diag = on_host(l.diag)
    for (r, i) in enumerate(on)
        A[r, r] += diag[i]
    end
    length(H.levels) == 1 && for (shift, g) in H.shifts
        w = on_host(shift)
        for (c, j) in enumerate(on), (r, i) in enumerate(on)
            A[r, c] += g * w[i] * w[j]
        end
    end     # here nothing finer adds them
    return A
end
"""
Inverse of the coarsest matrix on its free dofs, zero elsewhere, in `H.work.inverse`. A mode that no coarse dof holds is
left to the finer grids. A matrix that is not finite gives an inverse of NaN, so that no solve can converge with it.
"""
function invert_coarse!(H::Hierarchy)
    (; on, inverse) = H.work; A = coarse_matrix!(H)
    all(isfinite, A) || return fill!(inverse, NaN)
    F = cholesky!(Symmetric(A); check = false); lo, hi = extrema(@view A[diagind(A)])
    if issuccess(F) && lo > 1.0e-7 * hi
        LAPACK.potri!('U', A)     # `inv(F)` without its copy
        for c in axes(A, 2), r in 1:(c - 1)
            A[c, r] = A[r, c]
        end
    else
        V = eigen!(Symmetric(coarse_matrix!(H))); cut = 1.0e-10 * maximum(V.values)
        A = V.vectors * ((λ -> λ > cut ? 1 / λ : 0.0).(V.values) .* V.vectors')
    end
    fill!(inverse, 0); inverse[on, on] = A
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

# The operator as `FunctionOperator` calls it, and the function that updates its coefficients, if there is one.
struct HierarchyAction{T <: Hierarchy, F}
    H::T
    update_func!::F
end
(A::HierarchyAction)(w, v, u, p, t) = mul!(w, A.H, v)
SciMLOperators.update_coefficients!(A::HierarchyAction, u, p, t; kwargs...) = (A.update_func!(A.H, u, p, t); nothing)
SciMLOperators.update_coefficients(A::HierarchyAction, u, p, t; kwargs...) = (B = HierarchyAction(deepcopy(A.H), A.update_func!); B.update_func!(B.H, u, p, t); B)

"""
    linear_operator(H; update_func! = nothing, u = nothing, p = nothing, t = nothing) -> FunctionOperator

The operator of a `hierarchy` for a SciML `LinearProblem`. It refers to `H`, so it follows [`update_hierarchy!`](@ref).

To drive the coefficients through SciMLOperators.jl, give `update_func!(H, u, p, t)`, which maps the parameters to a call
of `update_hierarchy!(H, ...)`, with prototypes of the `u`, `p` and `t` it will get (later ones must have the same
types). `update_coefficients!(L, u, p, t)` then updates `H`, and with it the preconditioner `VCycle(H)`, in place;
`update_coefficients(L, u, p, t)` updates a copy of `H` and leaves `H` alone. `isconstant` is `false` for such an
operator. Without `update_func!` it is `true`, as for a `MatrixOperator`: `update_coefficients!` leaves the coefficients
alone. It still stores `u`, `p` and `t` in the operator, so they need the types given here, by default `nothing` for `u`
and `p`.
"""
function linear_operator(H::Hierarchy; update_func! = nothing, u = nothing, p = nothing, t = nothing)
    x = vec(similar(H.levels[1].diag)); fill!(x, 0); apply_only(w, v, u, p, t) = mul!(w, H, v)
    # `FunctionOperator` updates the operator and its adjoint, by default the same object: a plain function there keeps the update to one
    return FunctionOperator(
        HierarchyAction(H, update_func!), x, x; op_adjoint = apply_only, u, p, t,
        isinplace = true, islinear = true, issymmetric = true, isposdef = true, isconstant = update_func! === nothing
    )
end

"""
    hierarchy(L) -> Hierarchy

The hierarchy behind an operator `L` made by [`linear_operator`](@ref), for example to change its coefficients with
[`update_hierarchy!`](@ref).
"""
function hierarchy(L)
    L isa FunctionOperator && L.op isa HierarchyAction || throw(ArgumentError(lazy"expected the operator that `linear_operator(H)` returns, got a $(typeof(L))"))
    return L.op.H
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
    start = left(); start <= tol && return 0
    isfinite(start) || throw(VoxelSolveError(0, start))     # Krylov.jl would blame the preconditioner
    # Krylov.jl measures its own tolerances in the preconditioner's norm
    x, stats = cg(H, load, vec(copy(u)); M = VCycle(H), atol = zero(eltype(u)), rtol = zero(eltype(u)), itmax = maxit, callback = w -> norm(w.r) <= tol * size_b)
    vec(u) .= x; residual = left()          # of the solution itself: the running residual can vanish without one when the operator is singular
    residual <= max(100tol, sqrt(eps(real(eltype(u))))) && stats.niter < maxit || throw(VoxelSolveError(stats.niter, residual))
    return stats.niter
end

"""
    voxel_solve(H, ks, b; reltol = sqrt(eps), maxiters = 400) -> u

The solution of `A u = b` for the properties `ks`, a tuple or vector with one array per term of the hierarchy `H`, as a new
array like `b`: the form of the solve that can be differentiated. It puts `ks` into `H`, as [`update_hierarchy!`](@ref) does, and solves from
zero to a residual of `reltol` times the norm of `b`, or throws a [`VoxelSolveError`](@ref). Fixed dofs of `u` are zero and
the entries of `b` there take no part.

With ChainRulesCore loaded, as it is by Zygote, it has a reverse rule for `ks` and `b`, by the adjoint method: one more
solve with `H`, the operator being symmetric, to the same `reltol`. The gradient with respect to `b` is zero on the fixed
dofs. An adjoint solve that does not converge throws a `VoxelSolveError`. The pullback puts `ks` back into `H` if other
properties are there by then; `diag` and the shifts of `H` must still be those of the solve.
"""
function voxel_solve(H::Hierarchy, ks, b; reltol = sqrt(eps(real(eltype(H)))), maxiters = 400)
    ks isa Union{Tuple, AbstractVector} || throw(ArgumentError(lazy"`ks` is a tuple or vector of property arrays, got a $(typeof(ks))"))     # the gradient has its form
    update_hierarchy!(H, ks)
    return converged_solve(H, b; reltol, maxiters)
end
"`A u = b` from zero for the coefficients that `H` has, throwing when the residual is not reached."
function converged_solve(H::Hierarchy, b; reltol, maxiters)
    u = similar(b, float(promote_type(eltype(H), eltype(b)))); fill!(u, 0)
    sol = solve!(u, b, H, workspace(H, b, u); abstol = 0, reltol, maxiters)
    sol.converged || throw(VoxelSolveError(sol.iterations, sol.residual / norm(only_free.(vec(b), vec(H.levels[1].free)))))
    return sol.u
end

"The storage of the `solve!` below, for a load `b` and a solution `u`."
function workspace(H::Hierarchy, b, u)
    W = promote_type(eltype(H), eltype(b), eltype(u)); W <: Real || throw(ArgumentError(lazy"the voxel solver solves for real numbers, got a load of $(eltype(b)) and a solution of $(eltype(u))"))
    rhs = vec(similar(H.levels[1].diag)); x = similar(rhs, W)
    return (; krylov = CgWorkspace(H, rhs), rhs, x, load = similar(x), left = similar(x), u)
end

# `solve!` for LinearSolve.jl: it reports a failure instead of throwing, stops at a residual norm of `abstol + reltol * norm(b)`,
# judged on the `u` it returns, and runs in the storage of `work`. A `u` that is a worse guess than zero is not used.
# `x`, `load` and `left` have the widest number type of `u`, `b` and `H`, so that nothing is rounded before the residual is judged;
# the corrections are found in that of `H`. It returns the `u` it wrote: a copy when `b` is made of
# `u`, as when a solution is the next load.
function solve!(u, b, H::Hierarchy, work; abstol, reltol, maxiters, verbose = 0)
    (; krylov, x, load, left, rhs) = work; free = vec(H.levels[1].free); T, E = eltype(u), eltype(H); A = OnFreeDofs(H)
    length(u) == length(b) == length(free) || throw(DimensionMismatch("solution of length $(length(u)) and load of length $(length(b)) for a hierarchy with $(length(free)) dofs"))
    solution = share_memory(u, b) ? copy(u) : u; u = vec(solution)
    load .= only_free.(vec(b), free); size_b = norm(load); target = abstol + reltol * size_b
    target < floatmin(target) / eps(typeof(target)) && (target = zero(target))     # rounding near underflow is as large as the numbers: only zero counts
    residual_norm() = (mul!(left, A, x); left .= load .- left; norm(left))
    x .= only_free.(u, free); residual = residual_norm()
    residual <= size_b || (fill!(x, 0); residual = residual_norm())
    u .= x; best = residual; iterations = 0; from_zero = iszero(x); advancing = isfinite(target); broke_down = false
    while advancing && isfinite(residual) && residual > target && iterations < maxiters
        rhs .= left ./ residual      # of norm 1, so that no inner product leaves the range of `E`
        enough = max(E(target / residual), 10eps(E))      # one run in `E` cannot reduce it further
        count, broke_down = correction!(krylov, rhs, A; target = enough, itmax = maxiters - iterations, verbose)
        iterations += count; x .= T.(x .+ residual .* krylov.x)      # rounded as `u` will be
        last_residual = residual; residual = residual_norm()
        residual < best && (u .= x; best = residual)
        advancing = !broke_down && residual <= last_residual / 2      # the running residual can vanish without the true one
        if !advancing && !from_zero && best > target && iterations < maxiters
            # a large part of the guess that `A` maps to zero may hide the solution behind its rounding
            fill!(x, 0); residual = residual_norm(); from_zero = advancing = true
        end
    end
    residual = best; converged = isfinite(target) && residual <= target      # an infinite load has an infinite target
    return (; u = solution, iterations, residual, converged, failed = !converged && (broke_down || !isfinite(residual) || !isfinite(target)))
end
only_free(x, free) = ifelse(free > 0, x, zero(x))     # `x * free` would keep a NaN
"The operator `H` on the free dofs alone: a rank-one term with weights on fixed dofs has rows there."
struct OnFreeDofs{T <: Hierarchy}
    H::T
end
Base.eltype(A::OnFreeDofs) = eltype(A.H)
Base.size(A::OnFreeDofs, d...) = size(A.H, d...)
function LinearAlgebra.mul!(y::AbstractVector, A::OnFreeDofs, x::AbstractVector)
    mul!(y, A.H, x)
    isempty(A.H.shifts) || (y .= only_free.(y, vec(A.H.levels[1].free)))
    return y
end
"""
Conjugate gradients on `A e = r` from zero, with `e` in `krylov.x`, until the running residual is at most `target`. Returns the
iterations and whether Krylov.jl gave up: it throws when the preconditioner is not finite or not positive definite.
"""
function correction!(krylov, r, A; target, itmax, verbose)
    none = zero(eltype(r)); count = Ref(0)
    try
        cg!(krylov, A, r; M = VCycle(A.H), atol = none, rtol = none, itmax, verbose, callback = w -> (count[] += 1; norm(w.r) <= target))
    catch e
        e isa ErrorException || rethrow()
        return (count[] + !iszero(krylov.x), true)      # it throws after a step, before the callback, or before the first step
    end
    return (count[], false)
end

"""
    MultigridCG()

The solver of this package as an algorithm for LinearSolve.jl, available once that package is loaded: conjugate gradients
preconditioned by one V-cycle, for `LinearProblem(linear_operator(H), b)`. It takes the hierarchy from the operator, so it
needs no preconditioner, and does not use `Pl` and `Pr` when they are given. `b` and `u0` are real, flat or in the shape of the
grid, and an `ArgumentError` is thrown for complex ones. Integers and rationals are converted to
floating point. `Success` is about the load that the cache holds: LinearSolve.jl converts a load assigned to `cache.b` to the
number type of that array, except that version 5.0.0 throws a `TypeError` for another type.

```julia
sol = solve(LinearProblem(linear_operator(H), vec(load)), MultigridCG(); reltol = 1.0e-8)
```

With `init` and `solve!`, the cache follows [`update_hierarchy!`](@ref) and `update_coefficients!`, and each solve starts from
the solution before it, or from `u0`, unless zero is the better guess. The cache owns its solution: it copies
`u0`, or an array assigned to `cache.u`, and writes into neither of them, nor into `b`. The next solve overwrites `sol.u`.

`sol.retcode` is `Success` only when the residual of `sol.u`, computed anew from the operator, is at most
`abstol + reltol * norm(b)` in the Euclidean norm. A tolerance in the underflow range, below `floatmin / eps` of the number
type of the residual, is only met exactly, by a residual of zero. Otherwise the retcode is

  - `MaxIters`: `maxiters` ran out first;
  - `Stalled`: the residual stopped falling, as in a problem without a solution or below what the number type can resolve;
  - `Failure`: the coefficients, `b`, its norm or the tolerance are not finite, or conjugate gradients broke down.

None of these throws. An operator that is not positive semidefinite is outside what conjugate gradients solve and can end in
any of them. `sol.iters` is the number of iterations and `sol.resid[]` the norm of the residual.

When `b` or `u0` has a wider number type than the hierarchy, the residual is computed in the wider one.

As in [`solve!`](@ref), fixed dofs of `sol.u` are zero, and the entries of `b` there take no part, in the norms either.
"""
function MultigridCG end

"Call `add(i, j, v)` for every entry `v` that a law with element matrix `K` adds to row `i` and column `j` of the matrix."
function each_entry(add::F, K, fields, k, nodes) where {F}
    L = LinearIndices(nodes); corners = CartesianIndices((0:1, 0:1, 0:1))
    dof(c, r) = ((f, corner) = fldmod1(r, 8); (fields[f] - 1) * length(L) + L[c + corners[corner]])
    for c in CartesianIndices(k), q in axes(K, 2), p in axes(K, 1)
        add(dof(c, p), dof(c, q), k[c] * K[p, q])
    end
    return
end

"""
    assemble(terms, h, diag, free) -> SparseMatrixCSC

The operator as a matrix, for tests and independent checks: rows and columns in the order of `vec(u)`.
"""
function assemble(terms, h, diag, free)
    I, J, V = Int[], Int[], Float64[]
    for (law, fields, k) in terms
        each_entry(first(element(law, h)), Tuple(fields), k, size(diag)[1:3]) do i, j, v
            push!(I, i); push!(J, j); push!(V, v)
        end
    end
    A = sparse(I, J, V, length(diag), length(diag)) + spdiagm(vec(Float64.(diag))); P = spdiagm(vec(Float64.(free)))
    return P * A * P + (LinearAlgebra.I - P)
end
