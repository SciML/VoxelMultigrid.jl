# API

```@docs
VoxelMultigrid
```

## Laws

```@docs
DiffusionLaw
ExchangeLaw
ElasticLaw
element_matrix
```

A new symmetric physics is a subtype of `VoxelMultigrid.CellLaw`. It is not exported, so extend it by its qualified
name, together with `VoxelMultigrid.nfields` and `VoxelMultigrid.law_energy`.

```@docs
VoxelMultigrid.CellLaw
```

## Solving

```@docs
hierarchy
update_hierarchy!
solve!
VoxelSolveError
```

## SciML problems

```@docs
VoxelSystem
VoxelDiscretization
```

## Krylov and LinearSolve.jl

```@docs
linear_operator
MultigridCG
VCycle
```

## Checks

```@docs
assemble
```
