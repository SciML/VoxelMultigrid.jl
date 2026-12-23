# Runs the kernels on an NVIDIA GPU.
module VoxelMultigridCUDAExt

using VoxelMultigrid: VoxelMultigrid
using CUDA: CUDA, @cuda, CuArray, blockDim, blockIdx, threadIdx

function each_index(body, out, range, args...)
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k <= length(range) && body(Tuple(@inbounds range[k]), out, args...)
    return
end
function VoxelMultigrid.run_kernel!(body::F, out::CuArray, range, args...) where {F}
    I = CartesianIndices(range); threads = min(length(I), 256)
    threads > 0 && @cuda threads = threads blocks = cld(length(I), threads) each_index(body, out, I, args...)
    return out
end

end
