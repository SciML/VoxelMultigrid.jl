"""
Matrix-free geometric multigrid for symmetric finite element problems on a box of equal voxels. See the README.
"""
module VoxelMultigrid

using LinearAlgebra: LinearAlgebra, LAPACK, Symmetric, cholesky!, diagind, dot, eigen!, issuccess, ldiv!, mul!, norm, opnorm
using SparseArrays: SparseArrays, sparse, spdiagm
using Krylov: cg, cg!
using SciMLOperators: SciMLOperators, FunctionOperator

export DiffusionLaw, ExchangeLaw, ElasticLaw, hierarchy, update_hierarchy!, VCycle, linear_operator, solve!, MultigridCG, assemble, element_matrix, VoxelSolveError, VoxelSystem, VoxelDiscretization

include("laws.jl")
include("multigrid.jl")
include("discretize.jl")

end
