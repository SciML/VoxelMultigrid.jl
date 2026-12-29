using SciMLTesting: run_qa
using Test, JET, VoxelMultigrid
using CUDA, LinearSolve # load the extensions, so that they are checked too; no GPU is needed for that

@test Base.get_extension(VoxelMultigrid, :VoxelMultigridCUDAExt) !== nothing
@test Base.get_extension(VoxelMultigrid, :VoxelMultigridLinearSolveExt) !== nothing
@test Base.get_extension(VoxelMultigrid, :VoxelMultigridSciMLBaseExt) !== nothing

# The CUDA extension adds the GPU method of the internal `run_kernel!`, and takes the kernel names from CUDA, its
# trigger, although CUDACore owns them. `LAPACK.potri!` is what `inv` of a Cholesky factorization calls, here without a copy;
# `Base.mightalias` has a docstring but is not declared public. The LinearSolve names are the interface that its documentation
# gives for algorithms of other packages ("Linear Solver Algorithm Interface"); it does not declare them public.
run_qa(
    VoxelMultigrid; ei_kwargs = (;
        all_explicit_imports_via_owners = (; ignore = (Symbol("@cuda"), :CuArray, :blockDim, :blockIdx, :threadIdx)),
        all_qualified_accesses_are_public = (;
            ignore = (
                :run_kernel!, :potri!, :mightalias,
                :AbstractKrylovSubspaceMethod, :LinearCache, :init_cacheval, :update_tolerances_internal!,
            ),
        ),
    )
)

@testset "MultigridCG as a LinearSolve.jl algorithm" begin
    @test isempty(LinearSolve.algorithm_interface_issues(MultigridCG()))
    n = (8, 8, 8); nodes = (9, 9, 9, 1); free = ones(nodes); free[1, :, :, :] .= 0
    L = linear_operator(hierarchy([(DiffusionLaw(), [1], ones(n))], 1 ./ n, zeros(nodes), free))
    cache = init(LinearProblem(L, vec(free)), MultigridCG())
    @test (@inferred LinearSolve.solve!(cache, MultigridCG())).retcode == ReturnCode.Success
    JET.@test_opt target_modules = (VoxelMultigrid, Base.get_extension(VoxelMultigrid, :VoxelMultigridLinearSolveExt)) LinearSolve.solve!(cache)
end
