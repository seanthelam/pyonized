# pyonized

Forward modelling of optical line emission from diffuse ionized gas through 3D dust.

pyonized connects atomic physics in each voxel to what a survey such as WHAM or the
SDSS-V Local Volume Mapper sees. You describe the gas and choose a dust model. It predicts
intrinsic and dust-attenuated line maps, ratios and velocity profiles, measures how
dust *geometry* biases nebular diagnostics, and can work backwards from observed maps to
where the gas lies.

## Example

```python
import numpy as np
import pyonized as py

grid = py.Grid.healpix(nside=32, distances=np.linspace(0, 3000, 61))   # pc
gas = py.GasModel([py.diffuse_gas(), py.hii_region(l=80, b=2, distance=1000, radius=60, n=2)])
dust = py.DensityDust(lambda p: 1.0 * np.exp(-np.abs(p.Z) / 100))      # A_V per kpc
# dust = py.MapDust("edenhofer2023")                                   # or a real map

result = py.ForwardModel(grid, gas, dust).run()
result.intensity("Ha")                    # observed map, Rayleighs
result.ratio("NII6583", "Ha", observed=False)
py.geometry_bias(result)["oiii_hb"]       # error left after a Balmer correction, dex
```

## What it does

| Task | Where |
|---|---|
| 1D sightlines, 2D slices, sky patches, all-sky HEALPix | `Grid` |
| PyNeb emissivities for 16 lines, plus your own | `emissivity`, `register_line` |
| Gas phases, clumping, abundance gradients, custom ionization (function or Cloudy table) | `GasComponent`, `TabulatedIonization` |
| Bayestar, DECaPS, Edenhofer, analytic and combined dust | `MapDust`, `DensityDust`, `CompositeDust` |
| Light scattered into the beam by dust | `scattered_light` |
| Velocity profiles | `Result.spectrum` |
| BPT shifts and errors after screen correction | `geometry_bias`, `plotting.plot_bpt` |
| Recovering the 3D gas, with calibrated errors | `infer_emission` |

## Install

```
git clone https://github.com/Deech08/pyonized.git
cd pyonized
pip install -e ".[test,notebooks]"
```

3D dust maps need `pip install -e ".[dustmaps]"`. **On Windows** that fails because `healpy`
has no Windows build; see [docs/installing.rst](docs/installing.rst) for the two-line alternative.

## Notebooks

Executed examples are in [notebooks/](notebooks/). They contain assertions, so running them
is also a check:

1. `01_sightline_1d`: atomic physics, mixed dust, velocity profiles
2. `02_dust_geometry_bpt`: how 3D dust moves points on a BPT diagram
3. `03_all_sky_and_custom_ionization`: synthetic sky, scattered light, ionization tables
4. `04_inference`: recovering gas along the line of sight, and its limits
5. `05_edenhofer_dust`: a real 3D dust map (needs a 3.25 GB download)

## Limits to know about

- Ionization is an input, not solved for. For self-consistent photoionization use CMACIONIZE,
  Cloudy or SKIRT and pass the result in. The built-in ion fractions are illustrative.
- One integrated line gives about one constraint per sightline. Any detailed 3D structure
  from such data comes from the prior. `infer_emission` reports how much is data.
- Dust-map uncertainties are not yet propagated, and the velocity field is assumed known.
- Gas is sampled at cell centres. Use cells well below the size of your structures.

## Test

```
pytest
```

The tests compare against analytic radiative transfer, direct PyNeb calls and published values.

## Credit

Written by Sean D. Lam and Dhanesh Krishnarao (DK). BSD 3-clause licence. If you use it, also
cite PyNeb (Luridiana et al. 2015) and the dust map and extinction law you choose.
