using SciMLTesting: run_qa
using Test, VoxelMultigrid
using AMDGPU, CUDA # loads the extensions, so that they are checked too; no GPU is needed for that

@test Base.get_extension(VoxelMultigrid, :VoxelMultigridAMDGPUExt) !== nothing
@test Base.get_extension(VoxelMultigrid, :VoxelMultigridCUDAExt) !== nothing

# The extension adds the GPU method of the internal `run_kernel!`, and takes the kernel names from CUDA, its
# trigger, although CUDACore owns them. `LAPACK.potri!` is what `inv` of a Cholesky factorization calls, here without a copy;
# `Base.mightalias` has a docstring but is not declared public.
run_qa(
    VoxelMultigrid; ei_kwargs = (;
        all_explicit_imports_via_owners = (; ignore = (Symbol("@cuda"), :CuArray, :blockDim, :blockIdx, :threadIdx)),
        all_qualified_accesses_are_public = (; ignore = (:run_kernel!, :potri!, :mightalias)),
    )
)
