# Testing

The tests are split into groups, listed in `test/test_groups.toml` and selected with the `GROUP` environment
variable.

| Group | What it checks                                                                                             | Where it runs                      |
|:----- |:---------------------------------------------------------------------------------------------------------- |:---------------------------------- |
| Core  | Against direct solves of the assembled matrix, grid convergence, iteration counts, updates, LinearSolve.jl | CI, four threads                   |
| QA    | Aqua.jl, ExplicitImports.jl and docstring coverage, with the GPU extensions loaded                         | CI                                 |
| GPU   | The GPU extensions against the CPU path, in `Float64` and `Float32`                                        | By hand, on an NVIDIA or AMD GPU   |

`Pkg.test()` runs Core. The others are selected by name:

```sh
GROUP=QA julia --project -e 'using Pkg; Pkg.test()'
GROUP=GPU julia --project -e 'using Pkg; Pkg.test()'
```

## The GPU paths

The CI runs on pull requests have no GPU. The QA group loads both GPU extensions there, which shows that they
precompile but runs none of their kernels. The GPU group runs on every backend that works on the machine, CUDA.jl or
AMDGPU.jl, logs which ones those are, and fails if there is none. It can be started on a self-hosted runner from the
"GPU Tests" workflow in the Actions tab, which takes the runner's labels; no runner has been confirmed for this
repository.

The GPU group has not been run on an AMD or an NVIDIA GPU for the change that made it cover both, so nothing here shows
that either GPU path works.
