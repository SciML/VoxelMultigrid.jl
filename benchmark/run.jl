# VoxelMultigrid.jl against AlgebraicMultigrid.jl and CHOLMOD on the same problems. Prints one tab-separated row per
# problem and solver. See `docs/src/benchmarks.md` for the commands and the measured results.
#
#   julia --project=benchmark -t 8 benchmark/run.jl SIZE... [--only=voxel]
#
# cuDSS is not included: it needs an NVIDIA GPU.
using VoxelMultigrid, AlgebraicMultigrid, Krylov, LinearAlgebra, SparseArrays, Random, Printf
using SparseArrays: CHOLMOD

const TOL = 1.0e-8
const MAXIT = 1000
const SEED = 2026
const REPEATS = 3
const REPEAT_BUDGET = 120.0         # seconds after which a case is not repeated again
const FACTOR_BUDGET = 8.0e9         # bytes of Cholesky values above which CHOLMOD is not run
const LARGEST_ASSEMBLED = Dict("diffusion" => 128, "elasticity" => 64)   # beyond: the assembly alone exceeds 20 GB
const LARGEST_WITH_MODES = 32     # beyond: elasticity AMG with the rigid body modes does not fit in 20 GB

const LAWS = ("diffusion" => (DiffusionLaw(), 1), "elasticity" => (ElasticLaw(0.3), 3))
const PROPERTIES = (
    "smooth" => n -> [1 + 0.9 * sin(5i / n) * cos(4j / n) * sin(3l / n + 1) for i in 1:n, j in 1:n, l in 1:n],
    "random 1e6" => n -> (rng = Xoshiro(SEED); [rand(rng, Bool) ? 1.0e6 : 1.0 for i in 1:n, j in 1:n, l in 1:n]),
    "layers of 4, 1e6" => n -> [isodd((l - 1) ÷ 4) ? 1.0e6 : 1.0 for i in 1:n, j in 1:n, l in 1:n],
    "layers of 3, 1e6" => n -> [isodd((l - 1) ÷ 3) ? 1.0e6 : 1.0 for i in 1:n, j in 1:n, l in 1:n],
)

# Rigid body modes on the free dofs: three translations and three rotations.
function rigid_body_modes(n, on)
    nodes = CartesianIndices((n + 1, n + 1, n + 1, 3))
    B = zeros(length(on), 6)
    for (r, dof) in enumerate(on)
        i, j, l, f = Tuple(nodes[dof])
        x, y, z = (i - 1) / n - 0.5, (j - 1) / n - 0.5, (l - 1) / n - 0.5
        B[r, f] = 1
        B[r, 4:6] .= ((0.0, z, -y), (-z, 0.0, x), (y, -x, 0.0))[f]
    end
    return B
end

# Minimum setup and solve times over the repeats; `setup()` returns a solver and `solve(s)` returns `(x, iterations)`.
function measure(setup, solve)
    best_setup = best_solve = Inf
    spent = 0.0
    local solver, out
    reps = 0
    while reps < REPEATS && spent < REPEAT_BUDGET
        solver = out = nothing
        GC.gc()
        t_setup = @elapsed solver = setup()
        t_solve = @elapsed out = solve(solver)
        best_setup, best_solve = min(best_setup, t_setup), min(best_solve, t_solve)
        spent += t_setup + t_solve
        reps += 1
    end
    return (; setup = best_setup, solve = best_solve, x = out[1], iterations = out[2], solver, reps)
end

function voxel_solve(H, load)
    u = zero(load)
    iterations = try
        VoxelMultigrid.solve!(u, load, H; tol = TOL, maxit = MAXIT)
    catch err
        err isa VoxelSolveError || rethrow()
        err.iterations
    end
    return vec(u), iterations
end

function amg_solve(A, b, ml)
    goal = TOL * norm(b)
    x, stats = cg(A, b; M = aspreconditioner(ml), ldiv = true, atol = 0.0, rtol = 0.0, itmax = MAXIT, callback = w -> norm(w.r) <= goal)
    return x, stats.niter
end

loadavg() = @sprintf("%.2f", Sys.loadavg()[1])

function report(io, key, solver, assembly; setup = NaN, solve = NaN, iterations = -1, relres = NaN, bytes = NaN, reps = 0, note = "")
    status = reps == 0 ? "skipped" : relres <= 10TOL ? "ok" : "failed"
    @printf(io, "%s\t%s\t%.3f\t%.3f\t%.3f\t%.3f\t%d\t%.1e\t%.0f\t%s\t%d\t%s\t%s\n", key, solver, assembly, setup, solve, setup + solve, iterations, relres, bytes / 1.0e6, status, reps, loadavg(), note)
    return flush(io)
end

# Run one solver; an error in a competitor is a row of the table, not the end of the run.
function attempt(f, io, key, solver, assembly)
    try
        f()
    catch err
        err isa InterruptException && rethrow()
        report(io, key, solver, assembly; note = first(split(sprint(showerror, err), '\n')))
    end
    return nothing
end

function run_case(io, n, lawname, law, F, propname, k, only_voxel)
    key = "$n\t$lawname\t$propname"
    h = (1 / n, 1 / n, 1 / n)
    nodes = (n + 1, n + 1, n + 1, F)
    free = ones(nodes)
    free[1, :, :, :] .= 0
    diag = zeros(nodes)
    load = free ./ n^3
    b = vec(load)
    terms = [(law, collect(1:F), k)]

    A = nothing
    assembly = NaN
    if !only_voxel && n <= LARGEST_ASSEMBLED[lawname]
        GC.gc()
        assembly = @elapsed A = dropzeros!(assemble(terms, h, diag, free))
    end
    H = hierarchy(terms, h, diag, free)
    # one residual for every solver: the assembled matrix, or the operator where there is none
    relres(x) = norm(b - (A === nothing ? mul!(similar(b), H, x) : A * x)) / norm(b)

    attempt(io, key, "VoxelMultigrid", NaN) do
        m = measure(() -> (empty!(VoxelMultigrid.ELEMENTS); hierarchy(terms, h, diag, free)), G -> voxel_solve(G, load))
        report(io, key, "VoxelMultigrid", NaN; m.setup, m.solve, m.iterations, relres = relres(m.x), bytes = Base.summarysize(m.solver), m.reps)
    end
    only_voxel && return nothing
    amg = F == 1 ? ["AMG Ruge-Stuben" => (Aff, on) -> ruge_stuben(Aff), "AMG smoothed aggregation" => (Aff, on) -> smoothed_aggregation(Aff)] :
        [
            "AMG smoothed aggregation" => (Aff, on) -> smoothed_aggregation(Aff; B = rigid_body_modes(n, on)),
            # without the near-nullspace: more iterations, a fraction of the memory
            "AMG smoothed aggregation, no modes" => (Aff, on) -> smoothed_aggregation(Aff),
        ]
    if A === nothing
        for solver in [first.(amg); "CHOLMOD"]
            report(io, key, solver, NaN; note = "not assembled")
        end
        return nothing
    end

    # the competitors solve the system on the free dofs, which has the same residual
    on = findall(>(0), vec(free))
    Aff = A[on, on]
    bf = b[on]
    full(xf) = (x = zeros(length(b)); x[on] = xf; x)

    for (solver, setup) in amg
        if lawname == "elasticity" && solver == "AMG smoothed aggregation" && n > LARGEST_WITH_MODES
            report(io, key, solver, assembly; note = "needs more than 20 GB")
            continue
        end
        attempt(io, key, solver, assembly) do
            m = measure(() -> setup(Aff, on), ml -> amg_solve(Aff, bf, ml))
            ml = m.solver
            note = "$(length(ml.levels) + 1) levels, coarsest $(size(ml.final_A, 1))"
            report(io, key, solver, assembly; m.setup, m.solve, m.iterations, relres = relres(full(m.x)), bytes = Base.summarysize(ml), m.reps, note)
        end
    end

    attempt(io, key, "CHOLMOD", assembly) do
        # the symbolic analysis gives the size of the factor before anything that large is allocated
        CHOLMOD.symbolic(CHOLMOD.Sparse(Symmetric(Aff)))
        lnz = CHOLMOD.getcommon(Int)[].lnz
        if 8lnz > FACTOR_BUDGET
            report(io, key, "CHOLMOD", assembly; note = @sprintf("factor has %.1e nonzeros", lnz))
        else
            GC.gc()
            before = CHOLMOD.getcommon(Int)[].memory_inuse
            m = measure(() -> cholesky(Symmetric(Aff)), C -> (C \ bf, -1))
            GC.gc()         # drop the factors of earlier repeats
            bytes = Int(CHOLMOD.getcommon(Int)[].memory_inuse) - Int(before) + Base.summarysize(Aff)
            report(io, key, "CHOLMOD", assembly; m.setup, m.solve, relres = relres(full(m.x)), bytes, m.reps, note = @sprintf("factor has %.1e nonzeros", lnz))
        end
    end
    return nothing
end

function main(io, sizes, only_voxel)
    for n in sizes, (lawname, (law, F)) in LAWS, (propname, property) in PROPERTIES
        run_case(io, n, lawname, law, F, propname, property(n), only_voxel)
    end
    return nothing
end

sizes = [parse(Int, a) for a in ARGS if !startswith(a, "--")]
only_voxel = "--only=voxel" in ARGS
BLAS.set_num_threads(Threads.nthreads())
main(devnull, [8], only_voxel)     # compile before anything is timed
println("# Julia $VERSION, $(Threads.nthreads()) Julia threads, $(BLAS.get_num_threads()) BLAS threads, AlgebraicMultigrid $(pkgversion(AlgebraicMultigrid))")
println("n\tlaw\tproperty\tsolver\tassembly s\tsetup s\tsolve s\tsetup+solve s\titerations\trelative residual\tMB held\tstatus\truns\tload\tnote")
main(stdout, sizes, only_voxel)
