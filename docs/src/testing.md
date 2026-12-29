# Testing

The tests are split into groups, listed in `test/test_groups.toml` and selected with the `GROUP` environment
variable.

| Group | What it checks                                                                                             | Where it runs                      |
|:----- |:---------------------------------------------------------------------------------------------------------- |:---------------------------------- |
| Core  | Against direct solves of the assembled matrix, grid convergence, iteration counts, updates, LinearSolve.jl | CI, four threads                   |
| QA    | Aqua.jl, ExplicitImports.jl and docstring coverage, with the CUDA extension loaded                         | CI                                 |
| GPU   | The CUDA extension against the CPU path, in `Float64` and `Float32`                                        | By hand, on an NVIDIA GPU          |

`Pkg.test()` runs Core. The others are selected by name:

```sh
GROUP=QA julia --project -e 'using Pkg; Pkg.test()'
GROUP=GPU julia --project -e 'using Pkg; Pkg.test()'
```

## The CUDA path

The CI runs on pull requests have no GPU. The QA group loads the CUDA extension there, which shows that it
precompiles but runs none of its kernels. The GPU group needs an NVIDIA GPU and fails without one. It can be started
on a self-hosted runner from the "CUDA Tests" workflow in the Actions tab; no runner has been confirmed for this
repository.

The GPU group has not been run for the change that added it, so nothing here shows that the CUDA path works.
