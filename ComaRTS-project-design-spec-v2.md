# ComaRTS Project Design Specification — v2

## 1. Purpose

**ComaRTS** is a Python framework for non-LTE molecular excitation and spectral-line radiative transfer in expanding cometary comae.

The numerical core is array-oriented. A single `Coma` object owns the radial grid, macroscopic coma profiles, fractional level populations, and level number densities. Spectroscopic objects own molecular and transition constants. Solver objects own numerical algorithms and configuration.

ComaRTS v1 implements:

- `LocalEscapeProbabilitySolver`;
- `SphericalCoupledEscapeProbabilitySolver`;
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

Public calls use physical context objects such as `coma`, `species`, `line`, and `observer`. Inside performance-critical calculations, solvers operate directly on validated, contiguous NumPy arrays.

### 2.2 Clear data ownership

- `Coma` owns the spatial grid, gas profiles, fractional level populations, and level number densities.
- `Species` owns molecular levels, radiative transitions, and collision datasets.
- `Transition` owns line constants and its line-profile model.
- `RTSolvers` compute radiation fields or emergent spectra.
- `StatisticalEquilibriumSolver` computes populations from all radiative and collisional rates.
- Result objects own outputs, diagnostics, convergence state, and metadata.

### 2.3 No duplicated primitive arguments

A public solver shall not request loose values such as `Aul`, `nu0`, temperature arrays, velocity arrays, or density arrays when those values already belong to `Transition` or `Coma`.

### 2.4 Explicit shapes, units, and memory order

Every public array has a documented shape and unit. Core floating-point arrays use:

```python
np.float64
```

and are C-contiguous unless a backend explicitly requires another layout.

### 2.5 Stable solver substitution

All population-coupling RT solvers return the same profile-integrated radiation-field contract. This permits Local EP and spherical CEP to be exchanged without changing the rate-equation or iteration logic.

---

## 3. Project layout

```text
ComaRTS/
├── __init__.py
│
├── Core/
│   ├── Coma.py
│   ├── ComaFactory.py
│   ├── Nucleus.py
│   ├── Species.py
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
│   ├── Transition.py
│   ├── TransitionMechanism.py
│   ├── CollisionData.py
│   ├── LineProfile.py
│   ├── GaussianLineProfile.py
│   ├── LineOptics.py
│   └── MolecularData.py
│
├── Rates/
│   ├── RateEquation.py
│   ├── RateMatrixBuilder.py
│   ├── RadiativeRates.py
│   ├── CollisionRates.py
│   ├── SolarPumpingRates.py
│   ├── ElectronImpactRates.py
│   └── PhotochemicalRates.py
│
├── Populations/
│   ├── StatisticalEquilibriumSolver.py
│   ├── PopulationInitializer.py
│   └── NonLTEIterationController.py
│
├── RTSolvers/
│   ├── AbcRTSolver.py
│   ├── AbcFormalSolver.py
│   ├── LocalEscapeProbabilitySolver.py
│   ├── SphericalCoupledEscapeProbabilitySolver.py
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
│   ├── AbcInstrument.py
│   ├── BeamPattern.py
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

Python files and primary classes use PascalCase names. Public methods use lower camel case.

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
props[propertyIndex, cellIndex]
```

This provides contiguous radial profiles for vectorized rate and optical calculations.

Convenience read-only properties may expose:

```python
coma.gasTemperature     -> props[ITEMP]
coma.totalDensity       -> props[IDEN]
coma.radialVelocity     -> props[IVEL]
coma.electronDensity    -> props[IELE]
coma.electronTemperature -> props[ITEL]
```

They are views, not duplicated arrays.

## 4.4 Population storage

Fractional level populations:

```python
prim: np.ndarray  # shape (ncell, nlevel), float64, C-contiguous
```

Level number densities:

```python
density: np.ndarray  # shape (ncell, nlevel), m^-3, float64, C-contiguous
```

Conventions:

```text
prim[cellIndex, levelIndex]
density[cellIndex, levelIndex]
```

For every cell:

\[
\sum_i x_i = 1,
\qquad x_i \ge 0,
\]

where `x_i = prim[cell, i]`.

The conversion from fractional to level number density is:

\[
n_i(r_c)=x_i(r_c)n_{\rm tot}(r_c),
\]

implemented as:

```python
density[:, :] = prim * props[IDEN, :, None]
```

The reverse conversion is:

```python
props[IDEN, :] = density.sum(axis=1)
prim[:, :] = density / props[IDEN, :, None]
```

Zero-total-density cells require an explicit policy, preferably setting all level fractions to zero and excluding the cell from population solves.

## 4.5 Source-wide context

`Coma` also owns source properties used by multiple physics modules:

```python
heliocentricDistance: float | None  # AU
productionRate: float | None        # molecules s^-1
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
    prim: np.ndarray
    density: np.ndarray

    heliocentricDistance: float | None
    productionRate: float | None

    def primitiveToConservation(self) -> None:
        ...

    def conservativeToPrimitive(self) -> None:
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
xbound = np.geomspace(rNucleus, rOuter, ncell + 1)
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

For constant outflow speed and a photodestruction rate scaled by heliocentric distance:

\[
n(r)=\frac{Q}{4\pi r^2v(r)}
\exp\left[-\frac{\beta_{1\,\mathrm{AU}}}{r_h^2}\frac{r-r_N}{v(r)}\right].
\]

This profile populates:

```python
props[IDEN, :] = neutralDensity
```

For a multi-species coma, `props[IDEN]` must have a documented meaning. Recommended v1 convention:

> `props[IDEN]` is the total number density of the species whose populations are stored in `prim` and `density` for the current non-LTE solve.

A future multi-species state may hold one population block per species while retaining shared gas profiles.

## 5.5 Temperature profile

A typical radial law is:

\[
T_g(r)=T_0\left(a\frac{r_0}{r}+b\right),
\]

or another positive empirical/thermochemical profile.

It populates:

```python
props[ITEMP, :] = gasTemperature
```

## 5.6 Electron profiles

Electron density and temperature are computed from a selected coma electron model:

```python
props[IELE, :] = electronDensity
props[ITEL, :] = electronTemperature
```

The model must return finite, nonnegative arrays. Electron profiles are independent inputs to electron-impact transition rates and need not be fixed fractions of neutral density.

## 5.7 Population initialization

Supported initializations should include:

### Ground-state initialization

```python
prim[:, :] = 0.0
prim[:, groundLevelIndex] = 1.0
```

### LTE initialization

\[
x_i(r)=\frac{g_i\exp[-E_i/(k_BT_g(r))]}{Z[T_g(r)]}.
\]

### Previous-solution initialization

A converged population field from a nearby production rate, epoch, or model parameter set may be reused.

After initialization:

```python
coma.primitiveToConservation()
```

## 5.8 Typical profile factory example

```python
import numpy as np


def buildTypicalComaProfiles(
    *,
    ncell: int,
    rNucleus: float,
    rOuter: float,
    productionRate: float,
    heliocentricDistance: float,
    nlevel: int,
):
    xbound = np.geomspace(rNucleus, rOuter, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])

    terminalVelocity = 700.0
    accelerationScale = 2.0e4
    velocity = terminalVelocity * (
        1.0 - 0.65 * np.exp(-(xcell - rNucleus) / accelerationScale)
    )
    velocity = np.maximum(velocity, 100.0)

    temperature = 25.0 + 90.0 * (rNucleus / xcell) ** 0.4

    beta1Au = 1.0e-5
    beta = beta1Au / heliocentricDistance**2
    density = (
        productionRate
        / (4.0 * np.pi * xcell**2 * velocity)
        * np.exp(-beta * (xcell - rNucleus) / velocity)
    )

    electronDensity = 1.0e-5 * density
    electronTemperature = np.maximum(temperature, 100.0)

    props = np.empty((5, ncell), dtype=np.float64, order="C")
    props[ITEMP] = temperature
    props[IDEN] = density
    props[IVEL] = velocity
    props[IELE] = electronDensity
    props[ITEL] = electronTemperature

    prim = np.zeros((ncell, nlevel), dtype=np.float64, order="C")
    prim[:, 0] = 1.0

    levelDensity = np.ascontiguousarray(
        prim * props[IDEN, :, None],
        dtype=np.float64,
    )

    return xcell, xbound, props, prim, levelDensity
```

The actual `ComaFactory` may wrap this logic in a convenience constructor, but the core `Coma` remains a validated state container rather than a profile-calculation engine.

---

## 6. Species, levels, and transitions

## 6.1 Energy levels

Each level owns:

```python
index: int
label: str
energy: float       # J or cm^-1 with explicit unit convention
degeneracy: float
```

All transitions refer to level indices in the species-level array.

## 6.2 Radiative bound-bound transition

A line transition owns:

```python
lowerLevel: int
upperLevel: int
frequency: float       # Hz
Aul: float             # s^-1
gLower: float
gUpper: float
molecularMass: float   # kg
lineProfile: LineProfile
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

The external field may include heliocentric dilution and attenuation. Source distance is read from `coma.heliocentricDistance`.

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

The right-hand side is zero except for the normalization row, whose value is `nTot`.

Expected working arrays:

```python
rateMatrix.shape == (ncell, nlevel, nlevel)
rhs.shape == (ncell, nlevel)
newDensity.shape == (ncell, nlevel)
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

For observer-frame line-of-sight velocity `vLos`:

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
phiNu: Hz^-1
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

For finite observer bins `[nuEdge[k], nuEdge[k+1]]`:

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
profileWeight /= profileWeight.sum(axis=-1, keepdims=True)
```

but the result metadata must report that finite-grid renormalization occurred.

---

## 9. Line optics

For transition `u -> l`, level densities are:

```python
nLower = coma.density[:, lowerLevel]
nUpper = coma.density[:, upperLevel]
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

Local EP and spherical CEP return:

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

## 10.3 `SphericalCoupledEscapeProbabilitySolver`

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
current coma.density
        ↓
RT solver computes jBar
        ↓
rate mechanisms compute Pij
        ↓
StatisticalEquilibriumSolver solves each cell
        ↓
update coma.density and coma.prim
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
- normalized `prim`.

---

## 12. `SphericalFormalSolver`

## 12.1 Purpose

After populations converge, the formal solver computes the spectrum seen by an observer. It does not update level populations.

## 12.2 Frequency or velocity bins

The solver owns a common observer-frame grid:

```python
velocityBins.shape == (nbin,)
```

or:

```python
frequencyBins.shape == (nbin,)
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
fluxDensity
metadata
```

Only quantities actually calculated need to be populated.

---

## 13. Interface design logic

## 13.1 Core solver boundary

Population-coupling RT solvers consume the current coma state and species spectroscopy, and return profile-integrated `jBar`.

Conceptual contract:

```python
radiationField = rtSolver.solve(
    coma=coma,
    species=species,
)
```

The public boundary passes context objects. Internally, the solver binds direct array views:

```python
props = coma.props
density = coma.density
xcell = coma.xcell
xbound = coma.xbound
```

## 13.2 Statistical-equilibrium boundary

```python
newPopulations = statisticalEquilibriumSolver.solve(
    coma=coma,
    species=species,
    radiationField=radiationField,
)
```

The solver reads all enabled transition mechanisms and returns a complete updated population field rather than mutating individual cells unpredictably.

## 13.3 Formal-solution boundary

```python
spectrum = formalSolver.solve(
    coma=coma,
    species=species,
    line=line,
    observer=observer,
    bins=bins,
)
```

The formal solver owns the bin-by-bin transfer. The converged populations are reused across all bins.

## 13.4 Why the data arrays stay inside `Coma`

Keeping `props`, `prim`, and `density` together provides:

- one validated spatial state;
- no duplicated profile arrays across solvers;
- direct vectorized access;
- straightforward checkpointing;
- simple population updates;
- stable memory shapes for compiled backends.

## 13.5 Why transition physics stays outside `Coma`

Einstein coefficients, level energies, collision datasets, and line profiles belong to `Species` and `Transition`. This allows the same coma profile to be solved for different molecules without rebuilding the macroscopic state.

---

## 14. End-to-end workflow

```python
coma = makeComa(
    ncell=200,
    rNucleus=1.7e3,
    rOuter=1.0e9,
    productionRate=1.0e26,
    heliocentricDistance=2.5,
    nlevel=h2o.nlevel,
)

radiationSolver = SphericalCoupledEscapeProbabilitySolver(...)
populationSolver = StatisticalEquilibriumSolver(...)

solution = NonLTEIterationController(
    radiationSolver=radiationSolver,
    populationSolver=populationSolver,
    tolerance=1.0e-6,
    maxIterations=200,
).solve(
    coma=coma,
    species=h2o,
)

velocityBins = np.linspace(-3000.0, 3000.0, 241)

spectrum = SphericalFormalSolver(...).solve(
    coma=solution.coma,
    species=h2o,
    line=h2o.getTransition("1_10-1_01"),
    observer=miroGeometry,
    bins=velocityBins,
)

assert spectrum.ta.shape == velocityBins.shape
```

Local EP can replace spherical CEP without changing the population or formal-solution calls.

---

## 15. Validation requirements

### Coma arrays

- correct shapes;
- `float64`;
- C-contiguous `props`, `prim`, and `density`;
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
- center shifts with `vLos` using the declared sign convention;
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
- profile-integrated Local EP or spherical CEP during population iteration;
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
10. spherical CEP;
11. non-LTE iteration controller;
12. spherical ray tracer and formal solver;
13. beam convolution and `T_A`;
14. deferred solver stubs and compatibility tests.
