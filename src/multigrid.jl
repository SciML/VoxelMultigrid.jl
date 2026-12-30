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

# The value of `u` at a dof, as zero where the mask `free` fixes it; `nothing` masks nothing.
Base.@propagate_inbounds value(u, ::Nothing, i, j, k, f) = u[i, j, k, f]
Base.@propagate_inbounds value(u, free, i, j, k, f) = free[i, j, k, f] * u[i, j, k, f]
# Row `row` of K_e times the fields' values at the corners of cell `c`.
@inline function element_row(Ke, u, free, c, fields::NTuple{F, Int}, row) where {F}
    t = zero(eltype(u))
    @inbounds for g in 1:F, ez in 0:1, ey in 0:1, ex in 0:1
        t += Ke[8 * (g - 1) + 1 + ex + 2ey + 4ez, row] * value(u, free, c[1] + ex, c[2] + ey, c[3] + ez, fields[g])     # K_e is symmetric
    end
    return t
end
# (Σ_cells k_e K_e u_e) at node I, field number f of the law: the node gathers its (up to) 8 cells.
@inline function node_row(u, free, k, Ke, fields, I, f)
    s = zero(eltype(u)); n = size(k)
    @inbounds for dz in 0:1, dy in 0:1, dx in 0:1
        c = (I[1] - dx, I[2] - dy, I[3] - dz)
        (1 <= c[1] <= n[1] && 1 <= c[2] <= n[2] && 1 <= c[3] <= n[3]) || continue
        s += k[c[1], c[2], c[3]] * element_row(Ke, u, free, c, fields, 8 * (f - 1) + 1 + dx + 2dy + 4dz)
    end
    return s
end
@inline function gather_term!(I, y, u, free, k, Ke, fields)
    return @inbounds for f in 1:length(fields)
        y[I[1], I[2], I[3], fields[f]] += node_row(u, free, k, Ke, fields, I, f)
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
# Between grids, `s` is how many fine cells make a coarse one along each axis, 1 or 2, or a `Stretch`.
# A property is summed in `Float32` or its own type, whichever is wider, and only the average is converted back:
# in `Float16` eight values of 10000 overflow, and the weighted terms of a subnormal property round to zero.
@inline function coarsen_cells!(I, kc, k, s)
    t = zero(promote_type(eltype(kc), Float32))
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

# Where an axis has an odd number of cells, no whole number of fine cells makes a coarse one. The coarse grid then
# spans the same box with fewer, equal cells. With `n` fine and `m` coarse cells along an axis, measured so that the
# box is `n m` long, fine node `i` is at `(i - 1) m` and coarse node `j` at `(j - 1) n`.
"Cell counts of two grids on the same box, when they are not in a ratio of 1 or 2 along every axis."
struct Stretch
    fine::NTuple{3, Int}
    coarse::NTuple{3, Int}
end
# The counts multiply in 64 bits and divide before they meet the element type: a long grid overflows 32-bit integers,
# and its counts are not finite as a `Float16`. No `Float64` reaches a GPU for a narrower element type.
@inline ratio(::Type{E}, a, b) where {E} = (F = promote_type(E, Float32); E(F(a) / F(b)))
# The two coarse nodes around fine node `i` and their weights in linear interpolation.
@inline function parents(::Type{E}, i, n, m) where {E}
    q, r = divrem(Int64(i - 1) * m, Int64(n))
    return (q + 1, q + 1 + (r > 0)), (ratio(E, n - r, n), ratio(E, r, n))
end
# The fine cells that coarse cell `j` overlaps, and the share of it that fine cell `i` covers.
@inline children(j, n, m) = (fld(Int64(j - 1) * n, Int64(m)) + 1):cld(Int64(j) * n, Int64(m))
@inline share(::Type{E}, i, j, n, m) where {E} = ratio(E, min(Int64(i) * m, Int64(j) * n) - max(Int64(i - 1) * m, Int64(j - 1) * n), n)
@inline function coarsen_cells!(I, kc, k, s::Stretch)
    F = promote_type(eltype(kc), Float32); t = zero(F); n, m = s.fine, s.coarse
    xs, ys, zs = children(I[1], n[1], m[1]), children(I[2], n[2], m[2]), children(I[3], n[3], m[3])
    lo = hi = @inbounds k[first(xs), first(ys), first(zs)]
    @inbounds for z in zs, y in ys, x in xs
        v = k[x, y, z]; lo, hi = min(lo, v), max(hi, v)
        t += share(F, x, I[1], n[1], m[1]) * share(F, y, I[2], n[2], m[2]) * share(F, z, I[3], n[3], m[3]) * v
    end
    # the average lies between its values, also where the weighted terms of a subnormal one round to zero
    return @inbounds kc[I[1], I[2], I[3]] = clamp(eltype(kc)(t), lo, hi)
end
@inline function add_prolonged!(I, u, c, s::Stretch)
    E = eltype(u); t = zero(E); n, m = s.fine, s.coarse
    x, wx = parents(E, I[1], n[1], m[1]); y, wy = parents(E, I[2], n[2], m[2]); z, wz = parents(E, I[3], n[3], m[3])
    @inbounds for f in 1:2, b in 1:2, a in 1:2
        t += wx[a] * wy[b] * wz[f] * c[x[a], y[b], z[f], I[4]]
    end
    return @inbounds u[I[1], I[2], I[3], I[4]] += t
end
# The transpose of `add_prolonged!`: coarse node `j` gathers the fine nodes less than a coarse cell away.
@inline reach(j, n, m) = max(1, fld(Int64(j - 2) * n, Int64(m)) + 2):min(n + 1, cld(Int64(j) * n, Int64(m)))
@inline tent(::Type{E}, i, j, n, m) where {E} = ratio(E, n - abs(Int64(i - 1) * m - Int64(j - 1) * n), n)
@inline function restrict_nodes!(I, c, r, s::Stretch)
    E = eltype(c); t = zero(E); n, m = s.fine, s.coarse
    @inbounds for z in reach(I[3], n[3], m[3]), y in reach(I[2], n[2], m[2]), x in reach(I[1], n[1], m[1])
        t += tent(E, x, I[1], n[1], m[1]) * tent(E, y, I[2], n[2], m[2]) * tent(E, z, I[3], n[3], m[3]) * r[x, y, z, I[4]]
    end
    return @inbounds c[I[1], I[2], I[3], I[4]] = t
end
# A coarse node is fixed where the fine node nearest to it is.
@inline nearest(j, n, m) = div(2 * Int64(j - 1) * n + m, 2 * Int64(m)) + 1
@inline function inject_nodes!(I, c, f, s::Stretch)
    n, m = s.fine, s.coarse
    return @inbounds c[I[1], I[2], I[3], I[4]] = f[nearest(I[1], n[1], m[1]), nearest(I[2], n[2], m[2]), nearest(I[3], n[3], m[3]), I[4]]
end

"""
One grid level of `Σ_terms k_e K_e + diag`, restricted to the free dofs (`free` is 1 or 0). `dinv` is the inverse
diagonal; `r`, `u`, `t`, `p` are work arrays.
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

"`y = (Σ_terms k_e K_e + diag) u` on every row of level `l`; the terms read `u` through the mask `free`, see `value`."
function gather!(y, u, l::Level, free)
    @. y = l.diag * u
    for t in l.terms
        run_kernel!(gather_term!, y, size(y)[1:3], u, free, t.k, t.Ke, t.fields)
    end
    return y
end
"`y = A u` on level `l`, for `u` zero on the fixed dofs."
apply!(y, u, l::Level) = (gather!(y, u, l, nothing); y .*= l.free; y)

"A symmetric rank-one term `g w w'` of the operator, as `(w, g)`."
const Shift{A} = Tuple{A, Float64}

"Host storage to invert the coarsest matrix in: its free dofs, their row numbers (0 when fixed), the matrix on them and the full inverse."
struct CoarseWork{E}
    on::Vector{Int}
    row::Vector{Int}
    A::Matrix{Float64}
    inverse::Matrix{E}    # the hierarchy's own `coarse` when that is on the host
end

struct Hierarchy{L, M, S, E, W}
    levels::L
    steps::Vector{Union{NTuple{3, Int}, Stretch}}  # how the grid of each level lies on that of the next
    coarse::M          # inverse of the last level
    top::Vector{Float64}  # bound on the largest eigenvalue of D⁻¹A, per level
    shifts::S
    work::CoarseWork{E}
    wide::Vector{W}    # a `Float64` work array for a narrower hierarchy, made by the first apply that needs it
end

# A grid of this many dofs is small enough to invert, and one of up to `DENSE` is still inverted rather than given up
# an odd axis for: up to there a dense inverse takes about a second and 1.3 GB, and at twice that eight times as long.
const DIRECT = 600
const DENSE = 9000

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
mask `free`. Coarse levels average the property and rebuild the element matrix at the wider spacing, until a grid has
at most 600 dofs; the last one is inverted densely. Each level halves the even cell counts above 2. An axis that was
given with an odd count is halved with them, rounding up, which puts coarse cells a little narrower than two fine ones
on the same box. When no even count is left, a grid of at most 9000 dofs is inverted as it is; a larger one goes on by
halving every axis, rounding up. An axis to be rounded up waits while its spacing is over 1.5 times that of another
axis with more than 2 cells.
The smoother's eigenvalue bound is the largest over the elements, `max λ(D_e⁻¹ K_e)`, which bounds the assembled one.
The shifts act on the free dofs only: their weights on fixed nodes are dropped.
The hierarchy keeps copies of the properties, `diag` and the shifts; [`update_hierarchy!`](@ref) changes them. The
first product of a `Float64` vector with a narrower hierarchy adds 8 bytes per dof to it, for good.
"""
function hierarchy(terms, h, diag, free; shifts = Shift{typeof(diag)}[])
    E = eltype(diag); levels = Any[]; steps = Union{NTuple{3, Int}, Stretch}[]; top = Float64[]
    ks = [similar(k, at_least(E, k)) for (_, _, k) in terms]; dg = similar(diag); free = convert(typeof(dg), free)
    given_odd = isodd.(size(first(ks))); limit = DENSE
    while true
        level_terms = map(terms, ks) do (law, fields, _), k
            K = first(element(law, h)); Ke = similar(diag, size(K)...); copyto!(Ke, E.(K))
            LevelTerm(k, Ke, NTuple{length(fields), Int}(fields), K)
        end
        push!(top, maximum(last(element(law, h)) for (law, _, _) in terms))
        push!(levels, Level(Tuple(level_terms), dg, free))
        n = size(first(ks))
        # an odd axis waits while its spacing is well above that of another: coarsening the weakly coupled one stalls the smoother
        finest = minimum(ntuple(d -> n[d] > 2 ? h[d] : Inf, 3))
        paced = ntuple(d -> n[d] > 2 && h[d] <= 1.5finest, 3)
        even = ntuple(d -> n[d] > 2 && iseven(n[d]), 3)
        dofs = prod(n .+ 1) * size(diag, 4)
        if !any(even)
            dofs > limit || break
            limit = DIRECT     # a grid too large to invert: nothing is gained by stopping before a small one
        end
        halve = ntuple(d -> even[d] || paced[d] && (given_odd[d] || !any(even)), 3)
        dofs > DIRECT && any(halve) || break
        cells = ntuple(d -> halve[d] ? (n[d] + 1) >> 1 : n[d], 3)
        s = all(d -> n[d] in (cells[d], 2cells[d]), 1:3) ? n .÷ cells : Stretch(n, cells)
        push!(steps, s); nodes = (cells .+ 1..., size(diag, 4)); h = h .* (n ./ cells)
        ks = [similar(k, cells) for k in ks]; dg = similar(diag, nodes)
        free = run_kernel!(inject_nodes!, similar(free, nodes), nodes, free, s)
    end
    mask = vec(Array(free)); on = findall(>(0), mask); row = zeros(Int, length(mask)); row[on] = eachindex(on)
    M = similar(diag, length(mask), length(mask)); inverse = M isa Matrix ? M : Matrix{E}(undef, size(M))
    work = CoarseWork(on, row, zeros(length(on), length(on)), inverse)
    shifts = collect(shifts); own_shifts = [(similar(w, at_least(E, w)), Float64(g)) for (w, g) in shifts]
    wide = typeof(similar(dg, Float64, ntuple(Returns(0), ndims(dg))))[]
    H = Hierarchy(Tuple(levels), steps, M, top, own_shifts, work, wide)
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
        shifts = [(ready(H, "shift", w, new, l.free), Float64(g)) for ((w, _), (new, g)) in zip(H.shifts, shifts)]
        lost = ((old, _), (new, g)) -> is_exchange_lost(eltype(H), retained(l, old, new), g)
        isempty(H.steps) || any(splat(lost), zip(H.shifts, shifts)) && throw(lost_error("shift", eltype(H)))
    end
    ks === nothing || foreach((t, k) -> copyto!(t.k, k), l.terms, ks)
    diag === nothing || copyto!(l.diag, diag)
    shifts === nothing || for (i, (new, g)) in enumerate(shifts)
        w = copyto!(first(H.shifts[i]), new); w .= ifelse.(l.free .> 0, w, zero(eltype(w)))
        H.shifts[i] = (w, g)
    end
    return refresh!(H)
end
"""
`new`, checked against the array `old` of `H` it is to replace, in a form whose `copyto!` cannot fail; a copy only
when one is needed. Values that are lost on the dofs that the mask `free` fixes are dropped, not refused.
"""
function ready(H, what, old, new, free = nothing)
    same = length(old) == length(new) && all(d -> size(old, d) == size(new, d), 1:max(ndims(old), ndims(new)))     # (9, 9, 9) is (9, 9, 9, 1)
    same || throw(DimensionMismatch("$what of size $(size(new)), the hierarchy has $(size(old))"))
    T, S = eltype(old), eltype(new)
    if !(S === T || S <: AbstractFloat && promote_type(S, T) === T) && any(x -> is_lost(T, x), new)
        free === nothing && throw(lost_error(what, T))
        new = ifelse.(free .> 0, new, zero(S))
        any(x -> is_lost(T, x), new) && throw(lost_error(what, T))
    end
    old isa Array && S <: Union{AbstractFloat, Integer, Rational} || S === T || return T.(new)
    return new !== old && is_stored(H, new) ? copy(new) : new     # another array may be written before this one is read
end
"Whether `x` becomes zero or infinite as a `T`. Rounding is no loss."
is_lost(::Type{T}, x) where {T} = (y = T(x); iszero(y) != iszero(x) || isfinite(y) != isfinite(x))
lost_error(what, T) = ArgumentError("$what has values that are zero or infinite in the hierarchy's $T; build a new hierarchy for them")
"What the rank-one term `g w w'` adds to the diagonal of the coarse grids at a node of weight `w`; `total` is the sum of the weights."
exchange(::Type{E}, g, w, total) where {E} = E(g * w * total)     # multiplied first: `g` alone may not fit in an `E`
"""
The weights `new` as `H` will keep them in the place of `old`, for `is_exchange_lost` to sum as `refresh!` does: in the
work array `t` of the finest level `l` when the type is that of `old`.
"""
function retained(l::Level, old, new)
    w = eltype(old) === eltype(l.t) ? l.t : similar(old)
    w .= ifelse.(l.free .> 0, new, zero(eltype(old)))
    return w
end
"Whether that becomes infinite in `E` for the largest weight."
function is_exchange_lost(::Type{E}, w, g) where {E}
    largest, total = maximum(abs, w), sum(w)
    return all(isfinite, (g, largest, total)) && !isfinite(exchange(E, g, largest, total))
end
"Whether `x` shares memory with coefficients that `H` stores, or with the work array that the shift check writes."
function is_stored(H::Hierarchy, x)
    l = first(H.levels); y = unwrapped(x)
    return Base.mightalias(l.t, y) || Base.mightalias(l.diag, y) || any(t -> Base.mightalias(t.k, y), l.terms) || any(shift -> Base.mightalias(first(shift), y), H.shifts)
end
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
    isempty(on) && return fill!(inverse, 0)     # every coarse node is fixed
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

"The `Float64` work array of a narrower hierarchy, the size of its finest level."
wide_work(H::Hierarchy) = (isempty(H.wide) && push!(H.wide, similar(H.levels[1].diag, Float64)); only(H.wide))
"""
The solver's operator on the finest level: `apply!` and the rank-one terms on the free dofs, the identity on the
fixed ones, for any `u`. A `u` whose numbers fit the hierarchy's is masked into the work array `t` of that level, a
`Float64` one on a narrower hierarchy into `wide_work(H)`; any other, say complex, is masked as the kernel reads it,
which is slower.
"""
function apply!(y, u, H::Hierarchy)
    l = H.levels[1]
    fits = promote_type(eltype(u), eltype(l.t)) === eltype(l.t)
    work = fits ? l.t : eltype(u) === Float64 ? wide_work(H) : nothing
    v, mask = work === nothing ? (u, l.free) : ((@. work = l.free * u), nothing)
    gather!(y, v, l, mask)
    @. y = ifelse(l.free > 0, y, u)
    for (w, g) in H.shifts     # `w` is zero on the fixed dofs
        y .+= eltype(y)(g * dot(w, v)) .* w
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
"`y = A x`, with `A` the matrix of [`assemble`](@ref) plus the rank-one terms. Not to be called concurrently on one `H`."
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

It is symmetric: the matrix of [`assemble`](@ref) plus the rank-one terms on the free dofs. That matrix is the identity
on the fixed dofs, so a solution takes there the values of the right-hand side, whatever it started from: give
`vec(load .* free)` to hold them at zero.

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
One V-cycle of a `hierarchy` as a preconditioner for the operator `H`: takes `mul!` and `ldiv!`. Like the operator,
it is symmetric and the identity on the fixed dofs.
"""
struct VCycle{T <: Hierarchy}
    H::T
end
Base.eltype(P::VCycle) = eltype(P.H)
Base.size(P::VCycle, d...) = size(P.H, d...)
function LinearAlgebra.ldiv!(y::AbstractVector, P::VCycle, r::AbstractVector)
    l = P.H.levels[1]; free = vec(l.free)
    if promote_type(eltype(r), eltype(l.r)) === eltype(l.r)
        copyto!(l.r, r); l.r .*= l.free
    else    # mask before converting: a fixed entry need not fit the hierarchy's type
        vec(l.r) .= ifelse.(free .> 0, r, zero(eltype(r)))
    end
    u = vcycle!(P.H); y .= ifelse.(free .> 0, vec(u), r)
    return y
end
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
