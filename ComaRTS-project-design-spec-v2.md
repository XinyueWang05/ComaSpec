# ComaRTS Project Design Specification — v2

## 1. Purpose

**ComaRTS** (Coma Atmospheric Radiative Transfer Simulator) — a modular radiative transfer simulator for cometary atmospheres and planetary plume ejecta, with extensible solvers and high-performance computing.

ComaRTS is a Python framework for non-LTE molecular excitation and spectral-line radiative transfer in expanding cometary comae.

The numerical core is array-oriented. A single `Coma` object owns the radial grid, macroscopic coma profiles, fractional level populations, and level number densities. Spectroscopic objects own molecular and transition constants. Solver objects own numerical algorithms and configuration.

ComaRTS v1 implements:

- `LocalEscapeProbabilitySolver`;
- `SphericalLambdaSolver`;
- `StatisticalEquilibriumSolver`;
- `SphericalFormalSolver`.

The following public extension classes exist but raise `NotImplementedError`:

- `MonteCarloRadiationFieldSolver`;
- `SphericalLambdaSolver`;
- `PlaneParallelDisortSolver`.

Population-coupling solvers use profile-integrated transition quantities and do not own a frequency grid. Only `SphericalFormalSolver` owns the observer-frame frequency or velocity bins used to synthesize the final spectrum.

---

## 2. Design principles

### 2.1 Object-oriented boundaries, array-oriented numerical core

Public calls use physical context objects such as `coma`, `molecule`, `line`, and `observer`. Inside performance-critical calculations, solvers operate directly on validated, contiguous NumPy arrays.

### 2.2 Clear data ownership

- `Coma` owns the spatial grid, gas profiles, fractional level populations, and level number densities.
- `Molecule` owns molecular mass, levels, radiative transitions, and collision datasets.
- `MolecularLine` owns line constants and its line-profile model.
- `RTSolvers` compute radiation fields or emergent spectra.
- `StatisticalEquilibriumSolver` computes populations from all radiative and collisional rates.
- Result objects own outputs, diagnostics, convergence state, and metadata.

### 2.3 No duplicated primitive arguments

A public solver shall not request loose values such as `A_ul`, `nu_ul`, temperature arrays, velocity arrays, or density arrays when those values already belong to `MolecularLine`, `Molecule`, or `Coma`.

### 2.4 Explicit shapes, units, and memory order

Every public array has a documented shape and unit. Core floating-point arrays use:

```python
np.float64
```

and are C-contiguous unless a backend explicitly requires another layout.

### 2.5 Stable solver substitution

All population-coupling RT solvers return the same profile-integrated radiation-field contract. This permits Local EP and the spherical Λ solver to be exchanged without changing the rate-equation or iteration logic.

---

## 3. Project layout

```text
ComaRTS/
├── __init__.py
│
├── Core/
│   ├── Coma.py
│   ├── BackgroundGas.py
│   ├── ComaFactory.py
│   ├── Nucleus.py
│   ├── Molecule.py
│   └── Observer.py
│
├── Profiles/
│   ├── DensityProfile.py
│   ├── TemperatureProfile.py
│   ├── VelocityProfile.py
│   └── ElectronProfile.py
│
├── Geometry/
│   ├── SphericalRayTracer.py
│   ├── Ray.py
│   ├── RaySegment.py
│   └── BeamGeometry.py
│
├── Spectroscopy/
│   ├── EnergyLevel.py
│   ├── MolecularLine.py
│   ├── BuiltinLines.py
│   ├── Lamda.py
│   ├── Psg.py
│   ├── Hitran.py
│   ├── CDMS.py
│   ├── CollisionData.py
│   ├── SolarPumpingMatrix.py
│   ├── BuiltinPumping.py
│   ├── LineProfile.py
│   ├── GaussianLineProfile.py
│   ├── LineOptics.py
│   └── MolecularData.py
│
├── Rates/
│   ├── TransitionMechanism.py
│   ├── SpontaneousEmission.py
│   ├── StimulatedEmission.py
│   ├── RadiativeAbsorption.py
│   ├── MolecularCollision.py
│   ├── ThermalizingCollision.py
│   ├── ElectronCollision.py
│   ├── SolarPumping.py
│   ├── PhotochemicalRates.py
│   └── RateMatrixBuilder.py
│
├── Populations/
│   ├── StatisticalEquilibriumSolver.py
│   ├── PopulationInitializer.py
│   └── NonLTESolver.py
│
├── RTSolvers/
│   ├── RTSolver.py
│   ├── FormalRTSolver.py
│   ├── LocalEscapeProbabilitySolver.py
│   ├── SphericalLambdaSolver.py
│   ├── SphericalFormalSolver.py
│   ├── MonteCarloRadiationFieldSolver.py
│   ├── SphericalLambdaSolver.py
│   └── PlaneParallelDisortSolver.py
│
├── Results/
│   ├── MeanRadiationField.py
│   ├── NonLTESolution.py
│   ├── FormalSolution.py
│   └── Spectrum.py
│
├── Instruments/
│   ├── Instrument.py
│   ├── BeamPattern.py
│   ├── GaussianBeam.py
│   ├── SpectralWindow.py
│   ├── MIROInstrument.py
│   └── ALMAInstrument.py
│
├── Utils/
│   ├── Constants.py
│   ├── Indices.py
│   ├── Numerics.py
│   ├── Units.py
│   └── Validation.py
│
└── Tests/
    ├── Unit/
    ├── Integration/
    └── Benchmarks/
```

Python files and primary classes use PascalCase names, one primary class per file. Public methods, function parameters, and `coma` attributes use snake_case (`solve`, `evaluate`, `make_coma`, `coma.heliocentric_distance`). Abstract base classes take the plain domain name with no prefix (`RTSolver`, `FormalRTSolver`, `TransitionMechanism`, `Instrument`, `LineProfile`); concrete subclasses are named for what specializes them. Physical-quantity attributes follow literature symbols and may carry capitals; per-level quantities spell the subscript out (`level_lower`, `g_upper`, `E_lower`, `n_upper`) while per-transition quantities keep the compact pair subscript (`nu_ul`, `A_ul`, `B_lu`) — that notation rule takes precedence over snake_case for physics symbols.

---

## 4. `Coma` state definition

## 4.1 Required dimensions

```python
ncell: int
nprops: int = 5
nlevel: int
```

The first working H2O 557 GHz model may use `nlevel = 2`, but the internal storage and statistical-equilibrium solver must support arbitrary `nlevel >= 2`.

## 4.2 Radial grid

```python
xcell: np.ndarray   # shape (ncell,), m
xbound: np.ndarray  # shape (ncell + 1,), m
```

Requirements:

- `xcell` and `xbound` are finite `float64` arrays;
- `xbound` is strictly monotonic, either increasing or decreasing;
- every adjacent pair of boundaries defines a nonzero-width cell;
- `xcell[i]` lies between `xbound[i]` and `xbound[i+1]`;
- user-supplied ordering is preserved;
- solvers must not assume that index zero is always the nucleus-facing or observer-facing cell.

A helper shall return traversal indices for:

- inner-to-outer order;
- outer-to-inner order;
- observer-to-back-boundary order along an individual ray.

## 4.3 Physical profile storage

All macroscopic profiles are stored in one contiguous array:

```python
props: np.ndarray  # shape (nprops, ncell), float64, C-contiguous
```

Shared indices:

```python
ITEMP = 0  # gas kinetic temperature, K
IDEN  = 1  # total modeled-species or neutral gas number density, m^-3
IVEL  = 2  # radial expansion velocity, m s^-1
IELE  = 3  # electron number density, m^-3
ITEL  = 4  # electron temperature, K
```

The storage convention is property-major:

```text
props[property_index, cell_index]
```

This provides contiguous radial profiles for vectorized rate and optical calculations.

Convenience read-only properties may expose:

```python
coma.gas_temperature     -> props[ITEMP]
coma.total_density       -> props[IDEN]
coma.radial_velocity     -> props[IVEL]
coma.electron_density    -> props[IELE]
coma.electron_temperature -> props[ITEL]
```

They are views, not duplicated arrays.

## 4.4 Population storage

Fractional level populations:

```python
frac: np.ndarray  # shape (ncell, nlevel), float64, C-contiguous
```

Level number densities:

```python
population: np.ndarray  # shape (ncell, nlevel), m^-3, float64, C-contiguous
```

Conventions:

```text
frac[cell_index, level_index]
population[cell_index, level_index]
```

For every cell:

\[
\sum_i x_i = 1,
\qquad x_i \ge 0,
\]

where `x_i = frac[cell, i]`.

The conversion from fractional to level number density is:

\[
n_i(r_c)=x_i(r_c)n_{\rm tot}(r_c),
\]

implemented as:

```python
population[:, :] = frac * props[IDEN, :, None]
```

The reverse conversion is:

```python
props[IDEN, :] = population.sum(axis=1)
frac[:, :] = population / props[IDEN, :, None]
```

Zero-total-density cells require an explicit policy, preferably setting all level fractions to zero and excluding the cell from population solves.

## 4.5 Source-wide context

`Coma` also owns source properties used by multiple physics modules:

```python
heliocentric_distance: float | None  # AU
production_rate: float | None        # molecules s^-1
```

Optional metadata may include nucleus radius, gas composition fractions, epoch, and model provenance.

## 4.6 Typical `Coma` data structure

```python
class Coma:
    ncell: int
    nprops: int
    nlevel: int

    xcell: np.ndarray
    xbound: np.ndarray
    props: np.ndarray
    frac: np.ndarray
    population: np.ndarray

    heliocentric_distance: float | None
    production_rate: float | None

    def fraction_to_population(self) -> None:
        ...

    def population_to_fraction(self) -> None:
        ...

    def validate(self) -> None:
        ...
```

This section defines the physical data model only. The exact constructor signature is left to the ComaRTS implementation rather than copied from an earlier project.

---

## 5. Constructing coma profiles

## 5.1 Construction sequence

A standard factory follows this order:

1. construct radial boundaries;
2. derive cell centers;
3. calculate radial velocity;
4. calculate gas temperature;
5. calculate neutral density consistently with velocity;
6. calculate electron density and temperature;
7. initialize level fractions;
8. generate level number densities;
9. validate all arrays and physical constraints.

## 5.2 Radial grid

For a coma spanning many orders of magnitude, logarithmic boundaries are recommended:

```python
xbound = np.geomspace(r_nucleus, r_outer, ncell + 1)
xcell = np.sqrt(xbound[:-1] * xbound[1:])
```

The geometric mean is appropriate for logarithmically spaced spherical shells.

## 5.3 Velocity profile

A typical accelerating radial outflow law is:

\[
v(r)=v_0\tanh\left(\frac{r}{r_v}\right),
\]

or a shifted form ensuring a finite surface velocity:

\[
v(r)=v_{\infty}\left[1-a\exp\left(-\frac{r-r_N}{r_v}\right)\right].
\]

The profile must satisfy:

- finite values;
- nonnegative outward speed for the default radial model;
- no division by zero in density calculations;
- sufficient smoothness if Local Sobolev EP uses `dv/dr`.

## 5.4 Neutral-density profile

For a steady isotropic outflow with photodestruction:

\[
n(r)=\frac{Q}{4\pi r^2v(r)}
\exp\left[-\int_{r_N}^{r}\frac{\beta(r')}{v(r')}dr'\right].
\]

For constant outflow speed and a photodestruction rate scaled by heliocentric distance, the standard Haser form measures the attenuation from the nucleus centre (`r_N` bounds the grid but does not offset the exponent):

\[
n(r)=\frac{Q}{4\pi r^2v(r)}
\exp\left[-\frac{\beta_{1\,\mathrm{AU}}}{r_h^2}\frac{r}{v(r)}\right].
\]

This profile populates:

```python
props[IDEN, :] = neutral_density
```

For a multi-species coma, `props[IDEN]` must have a documented meaning. Recommended v1 convention:

> `props[IDEN]` is the total number density of the species whose populations are stored in `frac` and `population` for the current non-LTE solve.

A future multi-species state may hold one population block per species while retaining shared gas profiles.

## 5.5 Temperature profile

A typical radial law is:

\[
T_g(r)=T_0\left(a\frac{r_0}{r}+b\right),
\]

or another positive empirical/thermochemical profile.

It populates:

```python
props[ITEMP, :] = gas_temperature
```

## 5.6 Electron profiles

Electron density and temperature are computed from a selected coma electron model:

```python
props[IELE, :] = electron_density
props[ITEL, :] = electron_temperature
```

The model must return finite, nonnegative arrays. Electron profiles are independent inputs to electron-impact transition rates and need not be fixed fractions of neutral density.

## 5.7 Population initialization

Supported initializations should include:

### Ground-state initialization

```python
frac[:, :] = 0.0
frac[:, ground_level_index] = 1.0
```

### LTE initialization

\[
x_i(r)=\frac{g_i\exp[-E_i/(k_BT_g(r))]}{Z[T_g(r)]}.
\]

### Previous-solution initialization

A converged population field from a nearby production rate, epoch, or model parameter set may be reused.

After initialization:

```python
coma.fraction_to_population()
```

## 5.8 Typical profile factory example

```python
import numpy as np


def make_coma(
    *,
    ncell: int,
    r_nucleus: float,
    r_outer: float,
    production_rate: float,
    heliocentric_distance: float,
    nlevel: int,
):
    xbound = np.geomspace(r_nucleus, r_outer, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])

    v_terminal = 700.0
    scale = 2.0e4
    velocity = v_terminal * (
        1.0 - 0.65 * np.exp(-(xcell - r_nucleus) / scale)
    )
    velocity = np.maximum(velocity, 100.0)

    temperature = 25.0 + 90.0 * (r_nucleus / xcell) ** 0.4

    beta_1au = 1.0e-5
    beta = beta_1au / heliocentric_distance**2
    density = (
        production_rate
        / (4.0 * np.pi * xcell**2 * velocity)
        * np.exp(-beta * xcell / velocity)
    )

    electron_density = 1.0e-5 * density
    electron_temperature = np.maximum(temperature, 100.0)

    props = np.empty((5, ncell), dtype=np.float64, order="C")
    props[ITEMP] = temperature
    props[IDEN] = density
    props[IVEL] = velocity
    props[IELE] = electron_density
    props[ITEL] = electron_temperature

    frac = np.zeros((ncell, nlevel), dtype=np.float64, order="C")
    frac[:, 0] = 1.0

    population = np.ascontiguousarray(
        frac * props[IDEN, :, None],
        dtype=np.float64,
    )

    return xcell, xbound, props, frac, population
```

The actual `ComaFactory` may wrap this logic in a convenience constructor, but the core `Coma` remains a validated state container rather than a profile-calculation engine.

---

## 6. Molecules, levels, and transitions

## 6.1 Energy levels

Each level owns:

```python
index: int
label: str
energy: float       # J or cm^-1 with explicit unit convention
degeneracy: float
```

All transitions refer to level indices in the molecule's level array.

## 6.2 Radiative bound-bound transition

A line transition owns:

```python
level_lower: int
level_upper: int
frequency: float       # Hz
A_ul: float             # s^-1
g_lower: float
g_upper: float
mass: float   # kg
line_profile: LineProfile
```

Einstein coefficients obey:

\[
B_{ul}=\frac{A_{ul}c^2}{2h\nu_{ul}^3},
\]

\[
g_lB_{lu}=g_uB_{ul}.
\]

## 6.3 Transition mechanisms

The rate equation must support additive mechanisms. At minimum:

1. spontaneous radiative decay;
2. stimulated emission;
3. radiative absorption;
4. neutral-collider excitation and de-excitation;
5. electron-impact excitation and de-excitation;
6. solar or external-continuum pumping;
7. optional photochemical level-specific production and destruction;
8. optional advection through the radial flow.

Each mechanism contributes rates in `s^-1` to the same rate matrix.

### Spontaneous emission

For `u -> l`:

\[
R^{\rm sp}_{u\rightarrow l}=A_{ul}.
\]

### Stimulated emission

\[
R^{\rm stim}_{u\rightarrow l}=B_{ul}\bar J_{ul}.
\]

### Absorption

\[
R^{\rm abs}_{l\rightarrow u}=B_{lu}\bar J_{ul}.
\]

### Neutral collisions

For collider `c`:

\[
C^{(c)}_{i\rightarrow j}(r)
=n_c(r)k^{(c)}_{ij}[T_g(r)].
\]

The total collisional rate is:

\[
C_{ij}(r)=\sum_c C^{(c)}_{ij}(r).
\]

Detailed balance for a thermal collider is:

\[
k_{lu}(T)=k_{ul}(T)\frac{g_u}{g_l}
\exp\left(-\frac{E_u-E_l}{k_BT}\right).
\]

### Electron collisions

\[
C^{(e)}_{ij}(r)=n_e(r)k^{(e)}_{ij}[T_e(r)].
\]

Electron rates use `props[IELE]` and `props[ITEL]`, not the neutral temperature unless the collision dataset explicitly assumes it.

### External or solar pumping

For a radiatively pumped transition `l -> u`:

\[
R^{\odot}_{l\rightarrow u}(r)=B_{lu}\bar J^{\odot}_{lu}(r).
\]

The external field may include heliocentric dilution and attenuation. Source distance is read from `coma.heliocentric_distance`.

### Photochemical source and sink

A generalized time-dependent equation may include:

\[
P_i(r)-D_i(r)n_i(r).
\]

These terms are optional in the v1 stationary statistical-equilibrium solve but the rate representation should allow them later.

---

## 7. Rate equation

## 7.1 General time-dependent equation

For level `i` in a moving coma:

\[
\frac{Dn_i}{Dt}
=\sum_{j\ne i}n_jP_{ji}
-n_i\sum_{j\ne i}P_{ij}
+P_i^{\rm chem}-D_i^{\rm chem}n_i.
\]

For a steady radial flow:

\[
v(r)\frac{dn_i}{dr}
=\sum_{j\ne i}n_jP_{ji}
-n_i\sum_{j\ne i}P_{ij}
+P_i^{\rm chem}-D_i^{\rm chem}n_i.
\]

ComaRTS v1 uses the local stationary statistical-equilibrium approximation unless an outflow population integrator is explicitly selected:

\[
0=\sum_{j\ne i}n_jP_{ji}
-n_i\sum_{j\ne i}P_{ij}.
\]

with normalization:

\[
\sum_i n_i=n_{\rm tot}.
\]

## 7.2 Total transition rate

For each ordered pair `i -> j`:

\[
P_{ij}=R_{ij}^{\rm line}
+C_{ij}^{\rm neutral}
+C_{ij}^{e}
+R_{ij}^{\rm pump}
+R_{ij}^{\rm other}.
\]

For one bound-bound line `u <-> l`:

\[
P_{ul}=A_{ul}+B_{ul}\bar J_{ul}+C_{ul},
\]

\[
P_{lu}=B_{lu}\bar J_{ul}+C_{lu}.
\]

## 7.3 Matrix construction

For each cell independently, construct `M` such that:

\[
\mathbf M\mathbf n=0.
\]

For row `i`:

\[
M_{ii}=-\sum_{j\ne i}P_{ij},
\qquad
M_{ij}=P_{ji}\quad(i\ne j).
\]

Replace one row with normalization:

\[
\sum_i n_i=n_{\rm tot}.
\]

The right-hand side is zero except for the normalization row, whose value is `n_tot`.

Expected working arrays:

```python
rate_matrix.shape == (ncell, nlevel, nlevel)
rhs.shape == (ncell, nlevel)
new_density.shape == (ncell, nlevel)
```

For memory efficiency, cells may be solved sequentially or in batches; a full three-dimensional matrix need not be permanently stored.

## 7.4 Two-level closed form for validation

For two levels without chemistry:

\[
n_lP_{lu}=n_uP_{ul},
\qquad n_l+n_u=n_{\rm tot}.
\]

Therefore:

\[
n_u=n_{\rm tot}\frac{P_{lu}}{P_{lu}+P_{ul}},
\]

\[
n_l=n_{\rm tot}\frac{P_{ul}}{P_{lu}+P_{ul}}.
\]

This provides a unit-test reference for `StatisticalEquilibriumSolver`.

---

## 8. Gaussian line profile

## 8.1 Thermal and microturbulent width

For molecular mass `m` and gas temperature `T`:

\[
\sigma_v(r)=\sqrt{\frac{k_BT(r)}{m}+\sigma_{v,\rm turb}^2(r)}.
\]

Using the standard-deviation convention, the frequency width is:

\[
\sigma_\nu(r)=\frac{\nu_0}{c}\sigma_v(r).
\]

If the project instead adopts the Doppler-width convention

\[
\Delta v_D=\sqrt{2}\sigma_v,
\]

then all profile formulas and tests must use that convention consistently. The standard-deviation form is recommended because it maps directly to NumPy Gaussian expressions.

## 8.2 Doppler-shifted local line center

For observer-frame line-of-sight velocity `v_los`:

\[
\nu_c(r)=\nu_0\left(1-\frac{v_{\rm los}(r)}{c}\right)
\]

to first order in `v/c`.

For a spherical radial flow:

\[
v_{\rm los}=v_r(r)\mu,
\qquad \mu=\cos\theta.
\]

## 8.3 Normalized Gaussian

\[
\phi_\nu(\nu;r)
=\frac{1}{\sqrt{2\pi}\sigma_\nu(r)}
\exp\left[-\frac{(\nu-\nu_c(r))^2}{2\sigma_\nu^2(r)}\right].
\]

Units:

```text
phi: Hz^-1
```

Normalization:

\[
\int_{-\infty}^{\infty}\phi_\nu\,d\nu=1.
\]

## 8.4 Array shapes

Scalar-frequency evaluation:

```python
phi.shape == (ncell,)
```

Formal-solver grid evaluation for one ray segment set:

```python
phi.shape == (nsegment, nbin)
```

or, for a radial diagnostic grid:

```python
phi.shape == (ncell, nbin)
```

Frequency is the last axis so each cell or segment spectrum is contiguous.

## 8.5 Bin-integrated profile weights

For finite observer bins `[nu_edge[k], nu_edge[k+1]]`:

\[
w_{ik}=\int_{\nu_{k-1/2}}^{\nu_{k+1/2}}
\phi_i(\nu)d\nu.
\]

For a Gaussian, use the error function to avoid center-sampling error:

\[
w_{ik}=\frac12\left[
\operatorname{erf}\left(\frac{\nu_{k+1/2}-\nu_{c,i}}{\sqrt2\sigma_{\nu,i}}\right)
-
\operatorname{erf}\left(\frac{\nu_{k-1/2}-\nu_{c,i}}{\sqrt2\sigma_{\nu,i}}\right)
\right].
\]

A finite grid may normalize the retained weights:

```python
profile_weight /= profile_weight.sum(axis=-1, keepdims=True)
```

but the result metadata must report that finite-grid renormalization occurred.

---

## 9. Line optics

For transition `u -> l`, level densities are:

```python
n_lower = coma.population[:, line.level_lower]
n_upper = coma.population[:, line.level_upper]
```

## 9.1 Emissivity

\[
j_\nu=\frac{h\nu_0}{4\pi}n_uA_{ul}\phi_\nu.
\]

Units:

```text
W m^-3 sr^-1 Hz^-1
```

## 9.2 Absorption coefficient

\[
\alpha_\nu=\frac{h\nu_0}{4\pi}
\left(n_lB_{lu}-n_uB_{ul}\right)\phi_\nu.
\]

Units:

```text
m^-1
```

Negative opacity is physically allowed for population inversion. The code must not silently clip it, though solvers may reject maser conditions if unsupported.

## 9.3 Source function

\[
S_\nu=\frac{j_\nu}{\alpha_\nu}
=\frac{n_uA_{ul}}{n_lB_{lu}-n_uB_{ul}}
\]

for an isolated line with identical emission and absorption profiles.

The implementation must handle near-zero opacity robustly without producing untracked NaNs.

## 9.4 Excitation temperature

\[
T_{\rm ex}=\frac{h\nu_0/k_B}
{\ln\left(\frac{n_lg_u}{n_ug_l}\right)}.
\]

`Tex` is diagnostic and is not a replacement for the actual level populations.

---

## 10. Radiation-field solvers

## 10.1 Common profile-integrated result

Local EP and the spherical Λ solver return:

```python
jBar.shape == (ncell, ntransition)
```

where:

\[
\bar J_{ul}(r)=\int J_\nu(r)\phi_{ul}(r,\nu)d\nu.
\]

No explicit frequency grid is exposed by these v1 population-coupling solvers.

## 10.2 `LocalEscapeProbabilitySolver`

Uses a local spherical/Sobolev escape probability:

\[
\bar J_{ul,i}
=(1-\beta_{ul,i})S_{ul,i}
+\beta_{ul,i}\bar J^{\rm ext}_{ul,i}.
\]

For radial velocity `v(r)`, the directional LOS gradient is:

\[
\frac{dv_{\rm los}}{ds}
=\mu^2\frac{dv}{dr}+(1-\mu^2)\frac{v}{r}.
\]

The angularly averaged spherical beta is:

\[
\beta=\frac12\int_{-1}^{1}
\frac{1-e^{-\tau_S(\mu)}}{\tau_S(\mu)}d\mu.
\]

## 10.3 `SphericalLambdaSolver`

Computes profile-integrated shell-to-shell coupling:

\[
\bar J_{ul,i}
=\sum_j\Lambda^{ul}_{ij}S_{ul,j}
+\bar J^{\rm boundary}_{ul,i}.
\]

The coupling coefficients include spherical chord geometry, attenuation, angular averaging, and the adopted profile-integrated frequency approximation.

## 10.4 Deferred radiation-field solvers

These classes obey the same broad physical role but raise `NotImplementedError` in v1:

- `MonteCarloRadiationFieldSolver`;
- `SphericalLambdaSolver`;
- `PlaneParallelDisortSolver`.

---

## 11. Statistical-equilibrium and non-LTE iteration

The iteration controller performs:

```text
current coma.population
        ↓
RT solver computes jBar
        ↓
rate mechanisms compute Pij
        ↓
StatisticalEquilibriumSolver solves each cell
        ↓
update coma.population and coma.frac
        ↓
convergence test
```

A recommended relative population residual is:

\[
\epsilon=
\max_{c,i}
\frac{|n^{k+1}_{ci}-n^k_{ci}|}
{\max(n^{k+1}_{ci},n_{\rm floor})}.
\]

Under-relaxation may be used:

\[
n^{k+1}\leftarrow
(1-\omega)n^k+\omega n_{\rm SE}^{k+1},
\qquad 0<\omega\le1.
\]

Every accepted update must preserve:

- finite level densities;
- nonnegative level densities, unless a numerical diagnostic mode is active;
- per-cell total density;
- normalized `frac`.

---

## 12. `SphericalFormalSolver`

## 12.1 Purpose

After populations converge, the formal solver computes the spectrum seen by an observer. It does not update level populations.

## 12.2 Frequency or velocity bins

The solver owns a common observer-frame grid:

```python
velocity_bins.shape == (nbin,)
```

or:

```python
frequency_bins.shape == (nbin,)
```

All ray segments use the same bins. Local velocity changes only the Doppler-shifted profile evaluated on those bins.

## 12.3 Ray solution

Along each spherical ray:

\[
\frac{dI_\nu}{ds}=-\alpha_\nu I_\nu+j_\nu.
\]

For a homogeneous segment:

\[
I_{\nu,\rm out}=I_{\nu,\rm in}e^{-\Delta\tau_\nu}
+S_\nu\left(1-e^{-\Delta\tau_\nu}\right).
\]

The ray tracer supplies shell indices, path lengths, radial positions, and LOS velocity projections.

## 12.4 Output

The physical formal result may include:

```python
intensity.shape == (nray, nbin)
```

After projected-area integration and instrument/beam processing, the principal MIRO output is:

```python
spectrum.ta.shape == (nbin,)
```

Therefore:

\[
\boxed{\operatorname{len}(T_A)=\operatorname{len}(\text{bins})}.
\]

Recommended `Spectrum` members:

```python
frequency
velocity
ta
tb
flux_density
metadata
```

Only quantities actually calculated need to be populated.

---

## 13. Interface design logic

## 13.1 Core solver boundary

Population-coupling RT solvers consume the current coma state and the molecule's spectroscopy, and return profile-integrated `jBar`.

Conceptual contract:

```python
radiation_field = rt_solver.solve(
    coma=coma,
    molecule=molecule,
)
```

The public boundary passes context objects. Internally, the solver binds direct array views:

```python
props = coma.props
population = coma.population
xcell = coma.xcell
xbound = coma.xbound
```

## 13.2 Statistical-equilibrium boundary

```python
new_populations = statistical_equilibrium_solver.solve(
    coma=coma,
    molecule=molecule,
    radiation_field=radiation_field,
)
```

The solver reads all enabled transition mechanisms and returns a complete updated population field rather than mutating individual cells unpredictably.

## 13.3 Formal-solution boundary

```python
spectrum = formal_solver.solve(
    coma=coma,
    molecule=molecule,
    line=line,
    observer=observer,
    bins=bins,
)
```

The formal solver owns the bin-by-bin transfer. The converged populations are reused across all bins.

## 13.4 Why the data arrays stay inside `Coma`

Keeping `props`, `frac`, and `population` together provides:

- one validated spatial state;
- no duplicated profile arrays across solvers;
- direct vectorized access;
- straightforward checkpointing;
- simple population updates;
- stable memory shapes for compiled backends.

## 13.5 Why transition physics stays outside `Coma`

Einstein coefficients, level energies, collision datasets, and line profiles belong to `Molecule` and `MolecularLine`. `Coma` therefore carries no molecular data, and `MolecularLine` holds no back-reference to its molecule; `coma`, `molecule`, and `line` travel as sibling arguments. This allows the same coma profile to be solved for different molecules without rebuilding the macroscopic state.

---

## 14. End-to-end workflow

```python
coma = make_coma(
    ncell=200,
    r_nucleus=1.7e3,
    r_outer=1.0e9,
    production_rate=1.0e26,
    heliocentric_distance=2.5,
    nlevel=h2o.nlevel,
)

rt_solver = SphericalLambdaSolver(...)
population_solver = StatisticalEquilibriumSolver(...)

solution = NonLTESolver(
    rt_solver=rt_solver,
    population_solver=population_solver,
    tolerance=1.0e-6,
    max_iterations=200,
).solve(
    coma=coma,
    molecule=h2o,
)

velocity_bins = np.linspace(-3000.0, 3000.0, 241)

spectrum = SphericalFormalSolver(...).solve(
    coma=solution.coma,
    molecule=h2o,
    line=h2o.get_transition("1_10-1_01"),
    observer=miro,
    bins=velocity_bins,
)

assert spectrum.ta.shape == velocity_bins.shape
```

Local EP can replace the spherical Λ solver without changing the population or formal-solution calls.

---

## 15. Validation requirements

### Coma arrays

- correct shapes;
- `float64`;
- C-contiguous `props`, `frac`, and `population`;
- finite values;
- positive temperatures;
- nonnegative densities;
- monotonic boundaries;
- centers inside boundaries;
- level fractions sum to one.

### Profiles

- density obeys the selected continuity/photodestruction law;
- velocity never produces a hidden division by zero;
- profile laws are vectorized;
- changing radial cell order preserves physical results after explicit traversal handling.

### Rates

- Einstein relations are satisfied;
- collisional detailed balance is verified;
- two-level analytical populations match the matrix solver;
- disabling one mechanism removes only its rates;
- all rates have units `s^-1`.

### Gaussian line profile

- numerical or analytic integral is unity;
- correct units `Hz^-1`;
- center shifts with `v_los` using the declared sign convention;
- width scales as `sqrt(T/m)`;
- bin-integrated weights sum to unity over a sufficiently wide grid.

### Formal solver

- zero opacity returns transmitted boundary intensity;
- uniform source slab matches the analytic segment solution;
- reversing stored cell order does not change the spectrum;
- `ta.shape == (nbin,)`;
- grid refinement produces converged spectra.

---

## 16. Explicit v1 approximations

ComaRTS v1 assumes:

- spherical radial coma profiles;
- isolated molecular lines;
- Gaussian local line profiles;
- no explicit line overlap;
- profile-integrated Local EP or the spherical Λ solver during population iteration;
- stationary local statistical equilibrium by default;
- observer-frame bins only in the formal spectrum calculation;
- no implemented Monte Carlo, full spherical Lambda, or plane-parallel DISORT backend.

These are declared physical approximations, not hidden implementation details.

---

## 17. Recommended implementation order

1. shared indices and validation;
2. `Coma` array state and conversions;
3. profile functions and `ComaFactory`;
4. levels, transitions, and Einstein coefficients;
5. Gaussian line profile;
6. line opacity, emissivity, source function, and `Tex`;
7. transition mechanisms and rate matrix;
8. two-level and multilevel statistical equilibrium;
9. Local EP;
10. spherical Λ solver;
11. non-LTE iteration controller;
12. spherical ray tracer and formal solver;
13. beam convolution and `T_A`;
14. deferred solver stubs and compatibility tests.
