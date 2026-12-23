"""
Matrix-free geometric multigrid for symmetric finite element problems on a box of equal voxels. See the README.
"""
module VoxelMultigrid

using LinearAlgebra: LinearAlgebra, Symmetric, cholesky, dot, eigen, issuccess, ldiv!, mul!, norm, opnorm
using SparseArrays: SparseArrays, sparse, spdiagm
using Krylov: cg
using SciMLOperators: FunctionOperator

export DiffusionLaw, ExchangeLaw, ElasticLaw, hierarchy, VCycle, linear_operator, solve!, assemble, element_matrix, VoxelSolveError

include("laws.jl")
include("multigrid.jl")

end
