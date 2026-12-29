# Runs the kernels on an AMD GPU.
module VoxelMultigridAMDGPUExt

using VoxelMultigrid: VoxelMultigrid
using AMDGPU: @roc, ROCArray, workgroupDim, workgroupIdx, workitemIdx

function each_index(body, out, range, args...)
    k = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    k <= length(range) && body(Tuple(@inbounds range[k]), out, args...)
    return
end
function VoxelMultigrid.run_kernel!(body::F, out::ROCArray, range, args...) where {F}
    I = CartesianIndices(range); items = min(length(I), 256)
    items > 0 && @roc groupsize = items gridsize = cld(length(I), items) each_index(body, out, I, args...)     # `gridsize` counts workgroups
    return out
end

end
