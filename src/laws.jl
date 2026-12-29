# Physics on voxels as cell laws. A law is pointwise, linear and symmetric: it maps the values and gradients
# of its fields to a source and a flux, times one property. Everything the solver needs is its element matrix.

"""
A physics on voxels. A law with `F` fields defines `nfields(law) = F` and
`law_energy(law, u, g, v, w)`: the integrand `s(u, g) ⋅ v + Σ_i q_i(u, g) ⋅ w_i` of its weak form at unit
property, for fields `u` with gradients `g` (`g[i][d]`, field i, direction d) tested by `v` with gradients
`w`. It must be bilinear and symmetric in the two pairs.
"""
abstract type CellLaw end
Base.isless(a::CellLaw, b::CellLaw) = isless(repr(a), repr(b))

"Diffusion: flux `property * grad(u)`. Heat, electrostatics, seepage, any scalar potential."
struct DiffusionLaw <: CellLaw end
nfields(::DiffusionLaw) = 1
law_energy(::DiffusionLaw, u, g, v, w) = sum(g[1] .* w[1])

"Exchange with a reference value over the volume: source `property * u`."
struct ExchangeLaw <: CellLaw end
nfields(::ExchangeLaw) = 1
law_energy(::ExchangeLaw, u, g, v, w) = u[1] * v[1]

"Small-strain isotropic elasticity of the displacements (x, y, z), Poisson ratio `poisson`; the property is Young's modulus."
struct ElasticLaw <: CellLaw
    poisson::Float64
    ElasticLaw(poisson) = -1 < poisson < 0.5 ? new(poisson) : throw(ArgumentError("ElasticLaw: Poisson ratio $poisson is not between -1 and 0.5"))
end
nfields(::ElasticLaw) = 3
function law_energy(l::ElasticLaw, u, g, v, w)
    λ, μ = l.poisson / ((1 + l.poisson) * (1 - 2l.poisson)), 1 / (2 * (1 + l.poisson))
    return λ * (g[1][1] + g[2][2] + g[3][3]) * (w[1][1] + w[2][2] + w[3][3]) + 2μ * sum((g[i][d] + g[d][i]) / 2 * (w[i][d] + w[d][i]) / 2 for i in 1:3, d in 1:3)
end

"""
    element_matrix(law, h) -> Matrix

The `8F x 8F` matrix of `law` on a trilinear voxel with sides `h` at unit property, by 2 x 2 x 2 Gauss points.
Row `8 (i - 1) + c` is field `i` at corner `c`; corners run along x first, then y, then z.
"""
function element_matrix(law::CellLaw, h)
    F = nfields(law); corners = [(a, b, c) for c in 0:1 for b in 0:1 for a in 0:1]; K = zeros(8F, 8F)
    N(t, a) = a == 1 ? t : 1 - t; D(a) = a == 1 ? 1.0 : -1.0; gauss = (0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6)
    zero3 = (0.0, 0.0, 0.0)
    for x in gauss, y in gauss, z in gauss
        val = [N(x, a) * N(y, b) * N(z, c) for (a, b, c) in corners]
        grad = [(D(a) * N(y, b) * N(z, c) / h[1], N(x, a) * D(b) * N(z, c) / h[2], N(x, a) * N(y, b) * D(c) / h[3]) for (a, b, c) in corners]
        basis(k) = ((i, c) = divrem(k - 1, 8); (ntuple(f -> f == i + 1 ? val[c + 1] : 0.0, F), ntuple(f -> f == i + 1 ? grad[c + 1] : zero3, F)))
        for q in 1:8F, p in 1:8F
            K[p, q] += law_energy(law, basis(q)..., basis(p)...) * prod(h) / 8
        end
    end
    norm(K - K') <= 1.0e-12 * norm(K) || throw(ArgumentError("$law is not symmetric; the voxel solver takes symmetric laws only"))
    return (K + K') / 2
end
