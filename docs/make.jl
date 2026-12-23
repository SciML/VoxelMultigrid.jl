using Documenter, VoxelMultigrid

include("pages.jl")

makedocs(
    sitename = "VoxelMultigrid.jl",
    modules = [VoxelMultigrid],
    clean = true, linkcheck = true, checkdocs = :exports,
    pages = pages
)

deploydocs(
    repo = "github.com/SciML/VoxelMultigrid.jl.git";
    push_preview = true
)
