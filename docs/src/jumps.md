# Jumps in the property

A property that jumps by orders of magnitude from voxel to voxel is what the averaged coarse grids represent worst.
The counts below are the conjugate gradient iterations to a
relative residual of `1e-8`, on the unit cube with `n^3` voxels, the face `x = 0` held and a load of `1/n^3` on every
free dof; elasticity with Poisson ratio 0.3. The property is 1 or `J`:

  - checkerboard: cubes of 4 voxels on a side, alternating;
  - random: 1 or `J` in every voxel with equal odds;
  - layers: layers across `z`, 4 or 3 voxels thick.

The package builds a coarse operator by averaging the property over the voxels that make a coarse one (the arithmetic
mean) and integrating the element matrix again.

## Diffusion

| property | `J` | `n = 32` | `n = 64` | `n = 128` |
|:---|---:|---:|---:|---:|
| uniform | 1 | 4 | 4 | 4 |
| checkerboard | 1e3 | 10 | 10 | 11 |
| checkerboard | 1e6 | 10 | 10 | 11 |
| random | 1e6 | 11 | 12 | 19 |
| layers of 4 | 1e6 | 10 | 28 | 63 |
| layers of 3 | 1e6 | 19 | 56 | 132 |

## Elasticity

| property | `J` | `n = 32` | `n = 64` |
|:---|---:|---:|---:|
| uniform | 1 | 11 | 11 |
| checkerboard | 1e3 | 21 | 21 |
| checkerboard | 1e6 | 21 | 22 |
| random | 1e6 | 147 | 257 |
| layers of 4 | 1e6 | 137 | 773 |
| layers of 3 | 1e6 | 301 | over 1000 |

At `n = 128` elasticity takes 11 iterations for a uniform property and 22 for the checkerboard with `J = 1e6`; the other
patterns were not run there.

## Other coarse operators

Two alternatives were measured and neither is in the package.

**Another mean of the property.** The geometric and harmonic means are far worse than the arithmetic one: for diffusion
at `n = 64` with random jumps of 1e6, 12 iterations with the arithmetic mean, 219 with the geometric and over 1000 with
the harmonic.

**Galerkin coarse operators** `P' A P`, with the same trilinear interpolation `P`. For diffusion they change the counts
by at most 6 in every case above (132 to 126). For elasticity the table compares them with averaged operators under the same
smoother, whose eigenvalue bound on the coarse grids is estimated from the assembled matrix, so that only the operator
differs. The estimate alone accounts for part of the difference to the first table (773 against 668 for the layers of 4):

| `n = 64`, elasticity | `J` | averaged | Galerkin |
|:---|---:|---:|---:|
| uniform | 1 | 10 | 10 |
| checkerboard | 1e6 | 19 | 19 |
| random | 1e6 | 257 | 227 |
| layers of 4 | 1e6 | 668 | 656 |

At `n = 128` the checkerboard went from 22 to 19 and the uniform property from 11 to 10, against the package as it is.
That is at most 12 % fewer iterations at `n = 64`. The price is a stored operator: 27 blocks of `F x F` numbers per coarse node for
`F` fields, about 80 MB for elasticity at `n = 64`, on top of the 57 MB of the whole hierarchy now, and a setup that
multiplies element matrices for every coarse voxel instead of averaging one number. The growth with the grid under
layered and random jumps stays. It comes from the interpolation, which does not follow the jumps; operator-dependent
interpolation or algebraic multigrid would be needed for that. At `n = 64` the layers of 3 take over 1000 iterations either way.
