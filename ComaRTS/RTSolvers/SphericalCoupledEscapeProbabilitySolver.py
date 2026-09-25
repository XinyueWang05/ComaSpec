"""`SphericalCoupledEscapeProbabilitySolver` — shell-to-shell coupling by ray tracing.

The local model lets each cell see only itself. Here every cell sees every
other cell along straight rays through the spherical shells, and the result is
written as a linear operator on the source functions,

    ``jBar_i = sum_j Λ_ij S_j + jBar^boundary_i``,

``Λ_ij`` being the fraction of cell ``i``'s profile-weighted, angle-averaged
mean intensity that originates in cell ``j`` and survives the gas in between.

**Geometry.** From the center of receiving cell ``i`` (radius ``r_i``), follow
a ray backwards along ``d``, ``eta = d·r_hat`` its direction cosine. At path
length ``s`` it is at radius

    ``R(s) = sqrt(r_i^2 + 2 r_i eta s + s^2)``,

crossing each shell boundary ``R_k`` at ``s = -r_i eta ± sqrt(R_k^2 - b^2)`` with
impact parameter ``b = r_i sqrt(1 - eta^2)``. Rays with
``eta < -sqrt(1 - (R_N/r_i)^2)`` hit the nucleus, the rest leave through the
outer boundary; the two families are integrated separately so the nucleus
shadow edge is a quadrature boundary, not a discontinuity inside one. Each
chord between two crossings lies in one shell and is split into `n_sub` pieces.

**Velocity.** The gas velocity projected on the photon's direction of
propagation (``-d``) is ``u(s) = -v(R) (r_i eta + s)/R``. Within a piece `u` is
taken linear in `s`, which makes the profile average along the piece exact:

    ``<phi_v>_piece Δs = Δs/(u_b - u_a) · [Φ((y-u_a)/sigma) - Φ((y-u_b)/sigma)]``

with `Φ` the normal CDF. This is the Sobolev-within-a-piece formula: it tends
to the static ``Δs phi_v(y - u)`` as the velocity change vanishes and to the
Sobolev resonance length as it grows, so the result does not depend on whether
the grid resolves the Sobolev length. In particular the receiving cell's own
half-chord — the self-coupling ``Λ_ii`` — is treated the same way.

**Transfer.** At velocity-space frequency `y` a piece has
``Δτ = K <phi_v> Δs`` and emits ``S (1 - e^-Δτ) = E <phi_v> Δs · beta(Δτ)``, and
the intensity reaching the receiving point is

    ``I(y) = sum_pieces e^-τ_before · S (1 - e^-Δτ) + I_bnd e^-τ_total``.

`I_bnd` is the background ``B_nu(T_bg)`` for rays leaving the coma and also for
rays that end on the nucleus: the nucleus blocks the coma behind it but is not
given a thermal spectrum of its own.

**Averaging.** ``jBar_i = (1/2)∫ d eta ∫ dy phi_v,i(y) I(y)``: Gauss–Legendre in
the polar angle ``theta = arccos(eta)`` on each ray family (see
`LocalEscapeProbabilitySolver` for why `theta` and not `eta`), and
probabilists' Gauss–Hermite in `y` about the receiving cell's own line center
``u_i = v_i mu``. Frequencies exist only as
quadrature nodes inside one receiving cell's computation and are never stored.

`jBar` is accumulated from `E` (no division by the opacity); ``Λ`` and the
boundary term are returned as diagnostics, with ``Λ S + boundary = jBar``
wherever `S` is defined.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from ..Results.MeanRadiationField import MeanRadiationField
from ..Utils.Validation import ValidationError
from .RTSolver import T_CMB, RTSolver, escape_beta

_SQRT_2PI = np.sqrt(2.0 * np.pi)


class SphericalCoupledEscapeProbabilitySolver(RTSolver):
    """``jBar_i = sum_j Λ_ij S_j + jBar^boundary_i`` from rays through the shells.

    Directions are Gauss–Legendre in the polar angle: `n_mu` nodes each for the
    outward rays and for the inward rays that miss the nucleus, `n_mu_nucleus`
    for those that end on it. `n_freq` Gauss–Hermite nodes sample the
    receiving profile, and each shell chord is split into `n_sub` pieces for
    the linear-velocity approximation. The defaults hold `jBar` to a few 0.1 %
    on the example comae.
    """

    def __init__(self, *, n_mu=16, n_mu_nucleus=8, n_freq=12, n_sub=3,
                 background_temperature=T_CMB):
        super().__init__(background_temperature=background_temperature)
        for label, value in (("n_mu", n_mu), ("n_mu_nucleus", n_mu_nucleus),
                             ("n_freq", n_freq), ("n_sub", n_sub)):
            if int(value) < 1:
                raise ValidationError(f"{label} must be at least 1")
        self.n_mu = int(n_mu)
        self.n_mu_nucleus = int(n_mu_nucleus)
        self.n_freq = int(n_freq)
        self.n_sub = int(n_sub)
        self._legendre = np.polynomial.legendre.leggauss(self.n_mu)
        self._legendre_nucleus = np.polynomial.legendre.leggauss(self.n_mu_nucleus)
        x, w = np.polynomial.hermite_e.hermegauss(self.n_freq)
        self.x_freq = x                       # in units of the receiving sigma_v
        self.w_freq = w / w.sum()             # sum to one: the profile is normalized

    # --- public ---------------------------------------------------------------

    def solve(self, coma, molecule):
        self.check_inputs(coma, molecule)
        ncell, ntrans = coma.ncell, molecule.ntransition
        order = coma.inner_to_outer_indices()           # sorted position -> storage index
        grid = _SortedGrid(coma, order)

        states = [self.line_state(coma, molecule, line) for line in molecule.transitions]
        sigma = states[0].sigma_v[order]                # velocity-space width: line-independent
        K = np.stack([s.K[order] for s in states], axis=-1)        # (ncell, ntrans)
        E = np.stack([s.E[order] for s in states], axis=-1)
        J_ext = np.array([s.J_ext for s in states])

        jBar = np.zeros((ncell, ntrans))
        boundary = np.zeros((ncell, ntrans))
        lam = np.zeros((ncell, ncell, ntrans))

        for k in range(ncell):
            rays = self._rays(grid, k)
            D, shell = self._profile_path(grid, sigma, rays, k)     # (nray, npiece, nfreq)
            wr = rays["weight"][:, None]
            for t in range(ntrans):
                dtau = K[shell, t][..., None] * D
                tau_before = np.cumsum(dtau, axis=1) - dtau
                attenuation = np.exp(-tau_before)
                emitted = E[shell, t][..., None] * D * escape_beta(dtau)
                tau_total = tau_before[:, -1, :] + dtau[:, -1, :]
                intensity = (attenuation * emitted).sum(axis=1)                 # (nray, nfreq)
                transmitted = np.exp(-tau_total)

                jBar[k, t] = np.sum(wr * (intensity + J_ext[t] * transmitted) @ self.w_freq)
                boundary[k, t] = np.sum(wr * transmitted @ self.w_freq) * J_ext[t]
                coupling = (attenuation * -np.expm1(-dtau)) @ self.w_freq       # (nray, npiece)
                lam[k, :, t] = np.bincount(shell.ravel(), weights=(wr * coupling).ravel(),
                                           minlength=ncell)

        # Back to storage order on both cell axes of Λ.
        inverse = np.empty_like(order)
        inverse[order] = np.arange(ncell)
        lam = lam[inverse][:, inverse]
        jBar, boundary = jBar[inverse], boundary[inverse]
        escape = boundary / J_ext if np.all(J_ext > 0.0) else None

        return MeanRadiationField(
            jBar,
            jBar_external=np.broadcast_to(J_ext, (ncell, ntrans)),
            escape_probability=escape,
            lambda_star=np.einsum("iit->it", lam),
            lambda_operator=lam,
            inverted=np.stack([s.inverted for s in states], axis=-1),
            metadata={"solver": self.name, "n_mu": self.n_mu,
                      "n_mu_nucleus": self.n_mu_nucleus, "n_freq": self.n_freq,
                      "n_sub": self.n_sub,
                      "background_temperature": self.background_temperature,
                      "boundary": boundary},
        )

    # --- geometry -------------------------------------------------------------

    def _rays(self, grid, k):
        """Directions, weights and path endpoints for receiving cell `k` (sorted)."""

        r_i = grid.r[k]
        R_N, R_out = grid.rb[0], grid.rb[-1]
        eta_c = -np.sqrt(max(0.0, 1.0 - (R_N / r_i) ** 2))

        def family(nodes_weights, lo, hi):
            # Gauss-Legendre in the polar angle theta of d (eta = cos theta) on
            # [lo, hi]; the solid-angle weight (1/2) sin(theta) dtheta averages
            # over the sphere.
            nodes, weights = nodes_weights
            half = 0.5 * (hi - lo)
            theta = lo + half * (nodes + 1.0)
            return np.cos(theta), 0.5 * half * weights * np.sin(theta)

        # Three families, each with its own rule so its edges are quadrature
        # boundaries: outward rays, inward rays that miss the nucleus, and rays
        # that end on it (theta beyond the shadow edge theta_c).
        theta_c = np.arccos(eta_c)
        eta_out, w_out = family(self._legendre, 0.0, 0.5 * np.pi)
        eta_in, w_in = family(self._legendre, 0.5 * np.pi, theta_c)
        eta_nuc, w_nuc = family(self._legendre_nucleus, theta_c, np.pi)
        eta = np.concatenate([eta_nuc, eta_in, eta_out])
        hits = np.zeros(eta.size, bool)
        hits[: eta_nuc.size] = True

        b2 = r_i**2 * (1.0 - eta**2)
        s_c = -r_i * eta
        s_end = np.where(
            hits,
            s_c - np.sqrt(np.maximum(R_N**2 - b2, 0.0)),
            s_c + np.sqrt(np.maximum(R_out**2 - b2, 0.0)),
        )
        return {"eta": eta, "weight": np.concatenate([w_nuc, w_in, w_out]),
                "s_c": s_c, "b2": b2, "s_end": s_end, "r_i": r_i}

    def _profile_path(self, grid, sigma, rays, k):
        """Return ``<phi_v> Δs`` per ray, piece and frequency node, and each piece's shell."""

        r_i, eta, s_c, b2, s_end = (rays[key] for key in ("r_i", "eta", "s_c", "b2", "s_end"))

        disc = grid.rb[None, :] ** 2 - b2[:, None]
        root = np.sqrt(np.maximum(disc, 0.0))
        crossings = np.concatenate([s_c[:, None] - root, s_c[:, None] + root], axis=1)
        limit = s_end[:, None] * (1.0 - 1.0e-12)
        real = np.concatenate([disc > 0.0, disc > 0.0], axis=1)
        valid = real & (crossings > 0.0) & (crossings < limit)
        crossings = np.where(valid, crossings, s_end[:, None])   # pad with zero-length segments
        points = np.sort(np.concatenate(
            [np.zeros((eta.size, 1)), crossings, s_end[:, None]], axis=1), axis=1)
        points = points[:, : int(valid.sum(axis=1).max()) + 2]     # drop all-padding columns

        # Split every chord into n_sub pieces.
        a, b = points[:, :-1], points[:, 1:]
        f = np.arange(self.n_sub) / self.n_sub
        s_a = (a[..., None] + (b - a)[..., None] * f).reshape(eta.size, -1)
        s_b = (a[..., None] + (b - a)[..., None] * (f + 1.0 / self.n_sub)).reshape(eta.size, -1)
        ds = s_b - s_a

        radius = lambda s: np.sqrt(np.maximum(r_i**2 + 2.0 * r_i * eta[:, None] * s + s**2, 0.0))
        R_a, R_b, R_m = radius(s_a), radius(s_b), radius(0.5 * (s_a + s_b))
        shell = np.clip(np.searchsorted(grid.rb, R_m, side="right") - 1, 0, grid.ncell - 1)
        u_a = -grid.velocity(R_a) * (r_i * eta[:, None] + s_a) / R_a
        u_b = -grid.velocity(R_b) * (r_i * eta[:, None] + s_b) / R_b

        # Receiving profile: y nodes about the cell's own projected velocity u_i = -v_i eta.
        y = (-grid.v[k] * eta)[:, None] + sigma[k] * self.x_freq[None, :]      # (nray, nfreq)
        sig = sigma[shell][..., None]
        z_a = (y[:, None, :] - u_a[..., None]) / sig
        z_b = (y[:, None, :] - u_b[..., None]) / sig
        du = (u_b - u_a)[..., None]

        # Φ(z_a) - Φ(z_b) = Φ(-z_b) - Φ(-z_a): evaluate in the lower tail, where
        # the CDF is small and the difference keeps its precision.
        flip = np.where((z_a + z_b) > 0.0, -1.0, 1.0)
        cdf_diff = flip * (ndtr(flip * z_a) - ndtr(flip * z_b))
        static = np.abs(du) < 1.0e-4 * sig
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_phi = cdf_diff / du
        if np.any(static):
            # Velocity change negligible across the piece: the profile at its midpoint.
            z_m = 0.5 * (z_a + z_b)
            phi_mid = np.exp(-0.5 * z_m**2) / (_SQRT_2PI * sig)
            mean_phi = np.where(static, phi_mid, mean_phi)
        return mean_phi * ds[..., None], shell

    def __repr__(self) -> str:
        return (f"{self.name}(n_mu={self.n_mu}, n_mu_nucleus={self.n_mu_nucleus}, "
                f"n_freq={self.n_freq}, n_sub={self.n_sub}, "
                f"background_temperature={self.background_temperature})")


class _SortedGrid:
    """The coma's radial grid in inner-to-outer order, with ``v(R)`` interpolation."""

    def __init__(self, coma, order):
        self.order = order
        self.ncell = coma.ncell
        self.r = coma.xcell[order]
        self.v = coma.radial_velocity[order]
        self.rb = np.sort(coma.xbound)

    def velocity(self, R):
        """Radial velocity at any radius: linear between cell centers, flat beyond."""

        return np.interp(R, self.r, self.v)


__all__ = ["SphericalCoupledEscapeProbabilitySolver"]
