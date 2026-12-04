#!/usr/bin/env python3
"""Quasi-static simulation of the optical properties of metal nanoparticles (MNP).

The module is self-contained (numpy + scipy) and provides

1. User-defined dielectric functions:
   - Drude + arbitrary number of Lorentz oscillators  (``DrudeLorentz``)
   - tabulated / constant permittivities
2. Arbitrary geometry built from triangulated closed surfaces:
   - sphere, ellipsoid / spheroid (nanorod), cylinder, box
   - arbitrary aggregates (dimers, trimers, ...) and core-shell particles
   - OBJ import
3. A quasi-static boundary-element method (surface-charge BEM) that solves,
   for each photon energy and polarization, the Laplace equation with the
   correct field-continuity conditions on every surface.  This yields the full
   polarizability tensor, extinction / absorption / scattering cross sections
   and near-field maps.
4. Exact Mie theory for spheres (validation and reference).

Physics / limits
----------------
The solver works in the quasi-static (long-wavelength) limit, i.e. particle
size << wavelength of light in the surrounding medium.  This is the standard
regime for plasmonic nanoparticles below ~30-50 nm and gives the familiar
size-independent plasmon resonances.  Retardation (and therefore radiative
damping) is neglected; use ``mie_cross_sections`` for large spheres.

Units
-----
- lengths: nanometres (nm)
- photon energy: electron-volts (eV), wavelength = 1239.841984 / E
- permittivities: relative, dimensionless
- cross sections: nm^2

Conventions
-----------
Time dependence exp(-i w t); a passive medium has Im(eps) > 0.  Each surface
normal points from its "inside" region to its "outside" region.

Typical usage
-------------
>>> au = gold_dl()
>>> solver = BEM([Boundary(sphere(10.0, 28, 56), au, Constant(1.0))])
>>> wl = np.linspace(400, 800, 81)
>>> c_ext, c_abs, c_sca = solver.cross_sections(wl)

Command line
------------
    python mnp_optics.py selftest     # compare BEM with Mie / analytic theory
    python mnp_optics.py demo         # write example spectra to figures/
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Callable, Iterable, Sequence

import numpy as np

HBAR_C_EV_NM = 1239.841984  # h*c in eV*nm
FOUR_PI = 4.0 * np.pi


# ===========================================================================
# 1. Dielectric functions
# ===========================================================================
class Material:
    """Base class: relative permittivity vs photon energy (eV)."""

    def eps(self, energy_ev):
        raise NotImplementedError

    def __call__(self, energy_ev):
        return self.eps(energy_ev)


class Constant(Material):
    """Energy-independent permittivity (e.g. a transparent embedding medium)."""

    def __init__(self, eps=1.0, name: str | None = None):
        self.value = complex(eps)
        self.name = name or f"const({self.value})"

    def eps(self, energy_ev):
        e = np.asarray(energy_ev, dtype=float)
        return np.full(e.shape, self.value, dtype=complex)

    def __repr__(self):
        return self.name


class DrudeLorentz(Material):
    """Drude term plus an arbitrary number of Lorentz oscillators.

    .. math::

        \\varepsilon(\\omega) = \\varepsilon_\\infty
            - \\frac{\\omega_p^2}{\\omega^2 + i\\gamma_p\\omega}
            + \\sum_j \\frac{f_j \\omega_j^2}
                            {\\omega_j^2 - \\omega^2 - i\\gamma_j\\omega}

    All frequencies/dampings are in eV, ``f_j`` (oscillator strength) is
    dimensionless.

    Parameters
    ----------
    eps_inf : float
        High-frequency dielectric constant.
    plasma_energy : float
        Drude plasma energy ``wp`` in eV.
    damping : float
        Drude damping ``gamma_p`` in eV.
    oscillators : sequence of (f, w0, gamma)
        Lorentz oscillator strength, resonance energy (eV) and linewidth (eV).
    name : str, optional
        Label used in plots/printing.
    """

    def __init__(
        self,
        eps_inf: float = 1.0,
        plasma_energy: float = 9.0,
        damping: float = 0.07,
        oscillators: Sequence[tuple[float, float, float]] | None = None,
        name: str | None = None,
    ):
        self.eps_inf = float(eps_inf)
        self.plasma_energy = float(plasma_energy)
        self.damping = float(damping)
        self.oscillators = tuple(
            (float(f), float(w0), float(g)) for f, w0, g in (oscillators or ())
        )
        self.name = name or "Drude-Lorentz"

    def eps(self, energy_ev):
        w = np.asarray(energy_ev, dtype=float)
        out = np.full(w.shape, complex(self.eps_inf), dtype=complex)
        if self.plasma_energy > 0.0:
            out = out - self.plasma_energy**2 / (w**2 + 1j * self.damping * w)
        for f, w0, g in self.oscillators:
            out = out + f * w0**2 / (w0**2 - w**2 - 1j * g * w)
        return out

    def __repr__(self):
        return (
            f"{self.name}(eps_inf={self.eps_inf:g}, wp={self.plasma_energy:g} eV, "
            f"gamma={self.damping:g} eV, n_osc={len(self.oscillators)})"
        )


class TabulatedMaterial(Material):
    """Permittivity interpolated from tabulated ``(energy, eps)`` data.

    Data are stored internally as a function of photon energy, so the input can
    be given either in energy or in wavelength.
    """

    def __init__(self, energy_ev, eps, name: str = "tabulated"):
        e = np.asarray(energy_ev, dtype=float)
        v = np.asarray(eps, dtype=complex)
        if e.shape != v.shape:
            raise ValueError("energy and permittivity arrays must have the same shape")
        order = np.argsort(e)
        self.energy = e[order]
        self.eps_real = v[order].real
        self.eps_imag = v[order].imag
        self.name = name

    @classmethod
    def from_wavelength(cls, wavelength_nm, eps, name: str = "tabulated"):
        wl = np.asarray(wavelength_nm, dtype=float)
        return cls(HBAR_C_EV_NM / wl, eps, name=name)

    @classmethod
    def from_nk(cls, wavelength_nm, n, k, name: str = "tabulated"):
        wl = np.asarray(wavelength_nm, dtype=float)
        eps = (np.asarray(n, dtype=float) + 1j * np.asarray(k, dtype=float)) ** 2
        return cls(HBAR_C_EV_NM / wl, eps, name=name)

    @classmethod
    def from_file(
        cls,
        path: str,
        kind: str = "eps",
        wavelength: bool = True,
        name: str | None = None,
    ):
        """Load a two/three-column text file.

        kind = "eps": columns (wavelength_nm, eps1, eps2)
        kind = "nk" : columns (wavelength_nm, n, k)
        Set ``wavelength=False`` if the first column is the photon energy (eV).
        Lines starting with '#' are ignored.
        """
        data = np.loadtxt(path, comments="#")
        x = data[:, 0]
        energy = HBAR_C_EV_NM / x if wavelength else x
        if kind == "eps":
            eps = data[:, 1] + 1j * data[:, 2]
        elif kind == "nk":
            eps = (data[:, 1] + 1j * data[:, 2]) ** 2
        else:
            raise ValueError("kind must be 'eps' or 'nk'")
        return cls(energy, eps, name=name or os.path.basename(path))

    def eps(self, energy_ev):
        e = np.asarray(energy_ev, dtype=float)
        return np.interp(e, self.energy, self.eps_real) + 1j * np.interp(
            e, self.energy, self.eps_imag
        )

    def __repr__(self):
        return f"{self.name}(tabulated, {len(self.energy)} points)"


# --- example parameter sets (approximate; override with your own data) ------
def gold_dl() -> DrudeLorentz:
    """Compact effective Drude-Lorentz model for gold in the visible.

    ``eps_inf`` is an effective high-frequency screening constant that lumps
    the interband response; a weak broad Lorentz oscillator accounts for the
    residual interband absorption.  This is a starting-point model only - for
    quantitative work use a fit to your preferred data set or
    ``TabulatedMaterial``.
    """
    return DrudeLorentz(
        eps_inf=9.5,
        plasma_energy=9.03,
        damping=0.07,
        oscillators=[(0.15, 2.70, 0.60)],
        name="Au (effective)",
    )


def silver_dl() -> DrudeLorentz:
    """Compact effective Drude-Lorentz model for silver."""
    return DrudeLorentz(
        eps_inf=4.0,
        plasma_energy=9.17,
        damping=0.025,
        oscillators=[(0.10, 4.00, 0.50)],
        name="Ag (effective)",
    )


def _as_eps_function(obj) -> Callable[[float], complex]:
    """Turn a Material / callable / constant into a scalar eps(E) function."""
    if isinstance(obj, Material):
        return lambda e: complex(obj.eps(e))
    if callable(obj):
        return lambda e: complex(obj(e))
    return lambda e: complex(obj)


# ===========================================================================
# 2. Geometry: closed triangulated surfaces
# ===========================================================================
class Mesh:
    """Triangulated closed surface with per-vertex normals and areas.

    Parameters
    ----------
    vertices : (N, 3) array
    faces : (M, 3) int array
    """

    def __init__(self, vertices, faces, name: str = "mesh"):
        self.vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=int).reshape(-1, 3)
        self.name = name
        self._finalize()

    def _finalize(self):
        v = self.vertices
        f = self.faces
        tri = v[f]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

        # Make the surface orientation consistent (outward for closed shapes).
        volume = np.einsum(
            "ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])
        ).sum() / 6.0
        if volume < 0.0:
            f = f[:, ::-1]
            tri = v[f]
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.faces = f

        face_areas = 0.5 * np.linalg.norm(cross, axis=1)
        normals = np.zeros_like(v)
        areas = np.zeros(len(v))
        for k in range(3):
            np.add.at(normals, f[:, k], cross)       # area-weighted normals
            np.add.at(areas, f[:, k], face_areas / 3.0)

        length = np.linalg.norm(normals, axis=1)
        length[length == 0.0] = 1.0
        self.normals = normals / length[:, None]
        self.areas = areas
        self.face_areas = face_areas

    def copy(self, name: str | None = None) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy(), name or self.name)

    def __repr__(self):
        return (
            f"Mesh('{self.name}', vertices={len(self.vertices)}, "
            f"faces={len(self.faces)})"
        )


def sphere(
    radius: float = 10.0,
    n_theta: int = 28,
    n_phi: int = 56,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "sphere",
) -> Mesh:
    """UV-sphere surface.  ``n_theta``/``n_phi`` control the mesh resolution."""
    if n_theta < 3 or n_phi < 3:
        raise ValueError("n_theta and n_phi must be >= 3")

    vertices = [np.array([0.0, 0.0, radius])]
    for i in range(1, n_theta):
        theta = math.pi * i / n_theta
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            vertices.append(
                radius * np.array([st * math.cos(phi), st * math.sin(phi), ct])
            )
    vertices.append(np.array([0.0, 0.0, -radius]))

    def idx(i, j):
        return 1 + (i - 1) * n_phi + (j % n_phi)

    faces = []
    for j in range(n_phi):
        faces.append((0, idx(1, j), idx(1, j + 1)))
    for i in range(1, n_theta - 1):
        for j in range(n_phi):
            a = idx(i, j)
            b = idx(i, j + 1)
            c = idx(i + 1, j)
            d = idx(i + 1, j + 1)
            faces.append((a, b, d))
            faces.append((a, d, c))
    south = len(vertices) - 1
    for j in range(n_phi):
        faces.append((south, idx(n_theta - 1, j + 1), idx(n_theta - 1, j)))

    return Mesh(np.array(vertices) + np.asarray(center, dtype=float),
                np.array(faces), name)


def ellipsoid(
    semi_axes: Sequence[float] = (10.0, 10.0, 10.0),
    n_theta: int = 28,
    n_phi: int = 56,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "ellipsoid",
) -> Mesh:
    """Ellipsoid / spheroid.  Use ``(a, b, b)`` for a prolate nanorod."""
    base = sphere(1.0, n_theta, n_phi)
    vertices = base.vertices * np.asarray(semi_axes, dtype=float)
    return Mesh(vertices + np.asarray(center, dtype=float), base.faces, name)


def cylinder(
    radius: float = 10.0,
    height: float = 40.0,
    n_phi: int = 64,
    n_z: int = 8,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "cylinder",
) -> Mesh:
    """Cylinder along z with flat end caps (sharp edges: results are approximate)."""
    if n_phi < 3 or n_z < 1:
        raise ValueError("n_phi must be >= 3 and n_z >= 1")

    vertices = []
    zs = np.linspace(-0.5 * height, 0.5 * height, n_z + 1)
    for z in zs:
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            vertices.append([radius * math.cos(phi), radius * math.sin(phi), z])

    def idx(i, j):
        return i * n_phi + (j % n_phi)

    faces = []
    for i in range(n_z):
        for j in range(n_phi):
            a, b = idx(i, j), idx(i, j + 1)
            c, d = idx(i + 1, j), idx(i + 1, j + 1)
            faces.append((a, b, d))
            faces.append((a, d, c))

    bottom_center = len(vertices)
    vertices.append([0.0, 0.0, -0.5 * height])
    top_center = len(vertices)
    vertices.append([0.0, 0.0, 0.5 * height])
    for j in range(n_phi):
        j2 = (j + 1) % n_phi
        faces.append((bottom_center, idx(0, j2), idx(0, j)))
        faces.append((top_center, idx(n_z, j), idx(n_z, j2)))

    return Mesh(np.array(vertices) + np.asarray(center, dtype=float),
                np.array(faces), name)


def box(
    size: Sequence[float] = (20.0, 20.0, 20.0),
    center: Sequence[float] = (0.0, 0.0, 0.0),
    name: str = "box",
) -> Mesh:
    """Rectangular box (sharp edges: BEM accuracy is reduced at the edges)."""
    sx, sy, sz = 0.5 * np.asarray(size, dtype=float)
    vertices = np.array(
        [
            [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
            [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz],
        ]
    )
    faces = np.array(
        [
            (0, 2, 1), (0, 3, 2),   # -z
            (4, 5, 6), (4, 6, 7),   # +z
            (0, 1, 5), (0, 5, 4),   # -y
            (3, 7, 6), (3, 6, 2),   # +y
            (0, 4, 7), (0, 7, 3),   # -x
            (1, 2, 6), (1, 6, 5),   # +x
        ]
    )
    return Mesh(vertices + np.asarray(center, dtype=float), faces, name)


def combine(
    meshes: Sequence[Mesh],
    shifts: Sequence[Sequence[float]] | None = None,
    name: str = "combined",
) -> Mesh:
    """Merge several surfaces into one mesh (aggregates / dimers)."""
    if shifts is None:
        shifts = [(0.0, 0.0, 0.0)] * len(meshes)
    vertices, faces, offset = [], [], 0
    for mesh, shift in zip(meshes, shifts):
        vertices.append(mesh.vertices + np.asarray(shift, dtype=float))
        faces.append(mesh.faces + offset)
        offset += len(mesh.vertices)
    return Mesh(np.vstack(vertices), np.vstack(faces), name)


def load_obj(path: str, scale: float = 1.0, name: str | None = None) -> Mesh:
    """Minimal Wavefront-OBJ loader (vertices + polygonal faces, triangulated)."""
    vertices, faces = [], []
    with open(path, "r") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                index = []
                for token in line.split()[1:]:
                    index.append(int(token.split("/")[0]))
                index = [i - 1 if i > 0 else len(vertices) + i for i in index]
                for k in range(1, len(index) - 1):
                    faces.append((index[0], index[k], index[k + 1]))
    if not vertices or not faces:
        raise ValueError(f"no vertices/faces found in {path}")
    return Mesh(np.asarray(vertices) * scale, np.asarray(faces),
                name or os.path.basename(path))


# ===========================================================================
# 3. Quasi-static boundary-element solver
# ===========================================================================
class Boundary:
    """One closed surface separating an inside and an outside material.

    The normal of ``mesh`` must point from ``eps_in`` towards ``eps_out``;
    all meshes produced by this module already satisfy that.
    """

    def __init__(self, mesh: Mesh, eps_in: Material, eps_out: Material):
        self.mesh = mesh
        self.eps_in = eps_in
        self.eps_out = eps_out

    def __repr__(self):
        return f"Boundary({self.mesh}, in={self.eps_in!r}, out={self.eps_out!r})"


class BEM:
    """Quasi-static boundary-element solver for a set of closed surfaces.

    The induced surface charge density ``sigma`` on all surfaces is obtained
    from the discretized boundary-integral equation

        (c I + K) sigma = -E0 . n ,    c = (eps_out + eps_in) / (2 (eps_out - eps_in))

    with ``K`` the (frequency-independent) surface-derivative matrix of the
    Coulomb Green function.  After solving, the dipole moment is
    ``p = sum_i sigma_i a_i r_i`` and the polarizability ``alpha = p / (4 pi)``.
    """

    def __init__(
        self,
        boundaries: Iterable[Boundary],
        medium: Material | None = None,
        block: int = 256,
        curvature_correction: bool = True,
        verbose: bool = False,
    ):
        self.boundaries = list(boundaries)
        if not self.boundaries:
            raise ValueError("at least one Boundary is required")

        counts = [len(b.mesh.vertices) for b in self.boundaries]
        self.counts = counts
        self.vertices = np.vstack([b.mesh.vertices for b in self.boundaries])
        self.normals = np.vstack([b.mesh.normals for b in self.boundaries])
        self.areas = np.concatenate([b.mesh.areas for b in self.boundaries])
        self._boundary_of_vertex = np.repeat(np.arange(len(self.boundaries)), counts)

        offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
        self.faces = np.vstack(
            [b.mesh.faces + off for b, off in zip(self.boundaries, offsets)]
        )

        # The surrounding medium is the outside material of the first surface
        # (order boundaries with the outermost surface first).
        self.medium = medium if medium is not None else self.boundaries[0].eps_out

        self.K = self._interaction_matrix(block=block, verbose=verbose)
        if curvature_correction:
            # Local-curvature self term: makes the collocation scheme converge
            # as O(h) instead of O(1) on curved surfaces (see _self_term).
            self.K[np.diag_indices_from(self.K)] += self._self_term()
        self._build_quadrature()

    # -- geometry / matrix --------------------------------------------------
    def _self_term(self) -> np.ndarray:
        """Curvature correction for the diagonal of K.

        For a smooth surface the principal-value integral over the local cap
        contributes ``eps * H / 4`` at each vertex, with ``H`` the mean
        curvature and ``eps`` the local mesh size.  Both are estimated from
        the triangular mesh (cotangent Laplacian / equivalent-disc radius).
        """
        vertices = self.vertices
        normals = self.normals
        areas = self.areas
        faces = self.faces
        tri = vertices[faces]  # (M, 3, 3)

        # cotangent of the angle at each triangle vertex
        cot = np.empty((len(faces), 3))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            u = tri[:, i] - tri[:, k]
            w = tri[:, j] - tri[:, k]
            sine = np.linalg.norm(np.cross(u, w), axis=1)
            sine[sine == 0.0] = 1.0
            cot[:, k] = np.einsum("ij,ij->i", u, w) / sine

        # accumulate sum_j w_ij (r_i - r_j) . n_i
        accum = np.zeros(len(vertices))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            vi, vj = tri[:, i], tri[:, j]
            ni, nj = normals[faces[:, i]], normals[faces[:, j]]
            np.add.at(
                accum,
                faces[:, i],
                cot[:, k] * np.einsum("ij,ij->i", vi - vj, ni),
            )
            np.add.at(
                accum,
                faces[:, j],
                cot[:, k] * np.einsum("ij,ij->i", vj - vi, nj),
            )

        mean_curvature = accum / (4.0 * areas)
        local_size = np.sqrt(areas / np.pi)
        return local_size * mean_curvature / 4.0

    def _build_quadrature(self):
        """7-point symmetric quadrature on each triangle (for near fields)."""
        tri = self.vertices[self.faces]  # (M, 3, 3)
        bary = np.array(
            [
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [0.0597158717, 0.4701420641, 0.4701420641],
                [0.4701420641, 0.0597158717, 0.4701420641],
                [0.4701420641, 0.4701420641, 0.0597158717],
                [0.7974269853, 0.1012865073, 0.1012865073],
                [0.1012865073, 0.7974269853, 0.1012865073],
                [0.1012865073, 0.1012865073, 0.7974269853],
            ]
        )
        weights = np.array(
            [0.225, 0.1323941527, 0.1323941527, 0.1323941527,
             0.1259391805, 0.1259391805, 0.1259391805]
        )
        area = 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        self._quad_points = np.einsum("qk,mkd->mqd", bary, tri)
        self._quad_weights = area[:, None] * weights[None, :]

    def _interaction_matrix(self, block: int = 256, verbose: bool = False) -> np.ndarray:
        vertices = self.vertices
        normals = self.normals
        areas = self.areas
        n = len(vertices)
        K = np.empty((n, n), dtype=float)
        if verbose:
            print(f"  assembling {n}x{n} BEM matrix ...", end="", flush=True)

        for start in range(0, n, block):
            stop = min(start + block, n)
            diff = vertices[start:stop, None, :] - vertices[None, :, :]
            r2 = np.einsum("ijk,ijk->ij", diff, diff)
            rows = np.arange(stop - start)
            cols = np.arange(start, stop)
            r2[rows, cols] = 1.0  # avoid division by zero at self terms
            r = np.sqrt(r2)
            numerator = np.einsum("ijk,ik->ij", diff, normals[start:stop])
            K[start:stop] = numerator / (FOUR_PI * r * r2) * areas[None, :]
            K[rows, cols] = 0.0
        if verbose:
            print(" done")
        return K

    # -- material bookkeeping ----------------------------------------------
    def _eps_vertices(self, energy: float) -> tuple[np.ndarray, np.ndarray]:
        eps_in = np.empty(len(self._boundary_of_vertex), dtype=complex)
        eps_out = np.empty_like(eps_in)
        for k, boundary in enumerate(self.boundaries):
            mask = self._boundary_of_vertex == k
            eps_in[mask] = complex(boundary.eps_in.eps(energy))
            eps_out[mask] = complex(boundary.eps_out.eps(energy))
        return eps_in, eps_out

    # -- solve --------------------------------------------------------------
    def solve(self, energy: float, directions=None):
        """Solve for the surface charge and the dipole moments.

        Parameters
        ----------
        energy : float
            Photon energy in eV.
        directions : (M, 3) array, optional
            Incident polarization directions (default: x, y, z).

        Returns
        -------
        sigma : (N, M) complex array
            Surface charge density on each vertex for every polarization.
        p : (3, M) complex array
            Induced dipole moment (before the 1/4pi normalization).
        """
        if directions is None:
            directions = np.eye(3)
        directions = np.atleast_2d(np.asarray(directions, dtype=float))

        eps_in, eps_out = self._eps_vertices(energy)
        c = (eps_out + eps_in) / (2.0 * (eps_out - eps_in))
        matrix = self.K + np.diag(c)

        rhs = -(self.normals @ directions.T)  # -E0 . n  for each polarization
        sigma = np.linalg.solve(matrix, rhs)
        p = self.vertices.T @ (sigma * self.areas[:, None])
        return sigma, p

    def polarizability(self, energy: float) -> np.ndarray:
        """Full polarizability tensor (3x3, nm^3) at a single energy."""
        _, p = self.solve(energy)
        return p / FOUR_PI

    # -- spectra ------------------------------------------------------------
    def cross_sections_axes(self, wavelengths_nm):
        """Per-axis cross sections for incident polarization along x, y, z.

        Returns
        -------
        c_ext, c_sca : arrays of shape (3, len(wavelengths)), in nm^2
        """
        wavelengths = np.atleast_1d(np.asarray(wavelengths_nm, dtype=float))
        c_ext = np.empty((3, len(wavelengths)))
        c_sca = np.empty((3, len(wavelengths)))

        for i, wl in enumerate(wavelengths):
            energy = HBAR_C_EV_NM / wl
            _, p = self.solve(energy)
            alpha = p / FOUR_PI

            eps_medium = complex(self.medium.eps(energy))
            k = 2.0 * math.pi * math.sqrt(eps_medium.real) / wl

            for j in range(3):
                c_ext[j, i] = FOUR_PI * k * np.imag(alpha[j, j])
                c_sca[j, i] = (8.0 * math.pi / 3.0) * k**4 * np.sum(
                    np.abs(alpha[:, j]) ** 2
                )
        return c_ext, c_sca

    def cross_sections(self, wavelengths_nm, polarization: str = "avg"):
        """Extinction / absorption / scattering cross sections (nm^2).

        Parameters
        ----------
        wavelengths_nm : array-like
            Vacuum wavelengths in nm.
        polarization : {'avg', 'x', 'y', 'z'}
            'avg' averages over random orientations (1/3 of the tensor trace).

        Returns
        -------
        (c_ext, c_abs, c_sca) : three arrays in nm^2
        """
        ext_axes, sca_axes = self.cross_sections_axes(wavelengths_nm)

        axis = {"x": 0, "y": 1, "z": 2}
        if polarization == "avg":
            c_ext = ext_axes.mean(axis=0)
            c_sca = sca_axes.mean(axis=0)
        elif polarization in axis:
            c_ext = ext_axes[axis[polarization]]
            c_sca = sca_axes[axis[polarization]]
        else:
            raise ValueError("polarization must be 'avg', 'x', 'y' or 'z'")

        c_abs = c_ext - c_sca
        return c_ext, c_abs, c_sca

    # -- near field ---------------------------------------------------------
    def near_field(
        self,
        energy: float,
        points,
        direction: Sequence[float] = (0.0, 0.0, 1.0),
        block: int = 64,
    ) -> np.ndarray:
        """Total electric field at external points, for unit incident amplitude.

        The induced field is integrated over each triangle with a 7-point
        quadrature, which is accurate down to roughly one mesh spacing from
        the surface.

        Returns an array with the same leading shape as ``points``.
        """
        points = np.atleast_2d(np.asarray(points, dtype=float))
        direction = np.asarray(direction, dtype=float)
        sigma, _ = self.solve(energy, [direction])

        # piecewise-constant charge on each triangle, distributed over the
        # quadrature points
        sigma_face = sigma[self.faces, 0].mean(axis=1)
        charge = sigma_face[:, None] * self._quad_weights  # (M, 7)

        field = np.tile(direction, (len(points), 1)).astype(complex)
        for start in range(0, len(points), block):
            stop = min(start + block, len(points))
            diff = (
                points[start:stop, None, None, :]
                - self._quad_points[None, :, :, :]
            )
            r2 = np.einsum("bmqk,bmqk->bmq", diff, diff)
            r2 = np.maximum(r2, 1e-12)
            field[start:stop] += (
                charge[None, :, :, None]
                * diff
                / (FOUR_PI * r2[:, :, :, None] ** 1.5)
            ).sum(axis=(1, 2))
        return field


# ===========================================================================
# 4. Exact Mie theory for a homogeneous sphere
# ===========================================================================
def mie_cross_sections(
    radius_nm: float,
    wavelengths_nm,
    eps_particle,
    eps_medium=1.0,
):
    """Exact Mie extinction/scattering cross sections of a sphere (nm^2).

    Parameters
    ----------
    radius_nm : float
    wavelengths_nm : array-like
        Vacuum wavelengths in nm.
    eps_particle : Material | callable | complex
        Particle permittivity vs energy (eV).
    eps_medium : Material | callable | complex
        Surrounding-medium permittivity (default 1).

    Returns
    -------
    (c_ext, c_abs, c_sca) : three arrays in nm^2
    """
    eps_p = _as_eps_function(eps_particle)
    eps_m = _as_eps_function(eps_medium)
    wavelengths = np.atleast_1d(np.asarray(wavelengths_nm, dtype=float))
    c_ext = np.zeros_like(wavelengths)
    c_sca = np.zeros_like(wavelengths)

    for i, wl in enumerate(wavelengths):
        energy = HBAR_C_EV_NM / wl
        em = complex(eps_m(energy))
        ep = complex(eps_p(energy))
        m = np.sqrt(ep / em)
        k = 2.0 * math.pi * math.sqrt(em.real) / wl
        x = k * radius_nm
        if x <= 0.0:
            continue
        nmax = int(math.ceil(x + 4.0 * x ** (1.0 / 3.0) + 2.0))
        nmax = max(nmax, 4)

        total_ext = 0.0 + 0.0j
        total_sca = 0.0
        for n in range(1, nmax + 1):
            # Riccati-Bessel functions and their derivatives
            psi_x = x * spherical_jn(n, x)
            dpsi_x = spherical_jn(n, x) + x * spherical_jn(n, x, derivative=True)
            xi_x = x * (spherical_jn(n, x) + 1j * spherical_yn(n, x))
            dxi_x = (
                spherical_jn(n, x)
                + 1j * spherical_yn(n, x)
                + x
                * (
                    spherical_jn(n, x, derivative=True)
                    + 1j * spherical_yn(n, x, derivative=True)
                )
            )
            mx = m * x
            psi_mx = mx * spherical_jn(n, mx)
            dpsi_mx = spherical_jn(n, mx) + mx * spherical_jn(
                n, mx, derivative=True
            )

            an = (m * psi_mx * dpsi_x - psi_x * dpsi_mx) / (
                m * psi_mx * dxi_x - xi_x * dpsi_mx
            )
            bn = (psi_mx * dpsi_x - m * psi_x * dpsi_mx) / (
                psi_mx * dxi_x - m * xi_x * dpsi_mx
            )

            total_ext += (2 * n + 1) * (an + bn)
            total_sca += (2 * n + 1) * (abs(an) ** 2 + abs(bn) ** 2)

        prefactor = 2.0 * math.pi / k**2
        c_ext[i] = prefactor * total_ext.real
        c_sca[i] = prefactor * total_sca

    c_abs = c_ext - c_sca
    return c_ext, c_abs, c_sca


def spherical_jn(n, z, derivative=False):
    """Wrapper around scipy with a clearer import location."""
    from scipy.special import spherical_jn as _jn

    return _jn(n, z, derivative=derivative)


def spherical_yn(n, z, derivative=False):
    from scipy.special import spherical_yn as _yn

    return _yn(n, z, derivative=derivative)


# ===========================================================================
# 5. Validation and demo
# ===========================================================================
def _analytic_sphere_alpha(radius: float, eps_particle: complex, eps_medium=1.0):
    """Quasi-static sphere polarizability volume (nm^3)."""
    return radius**3 * (eps_particle - eps_medium) / (eps_particle + 2.0 * eps_medium)


def selftest(verbose: bool = True):
    """Compare the BEM against analytic quasi-static theory and Mie theory."""
    au = gold_dl()
    medium = Constant(1.0)
    radius = 10.0

    # --- (1) polarizability vs analytic sphere at a few energies ----------
    solver = BEM([Boundary(sphere(radius, 28, 56), au, medium)])
    energies = [1.6, 2.0, 2.4, 3.0]
    if verbose:
        print("BEM vs analytic quasi-static sphere polarizability")
        print("  E(eV)   Re a_BEM    Im a_BEM    Re a_exact  Im a_exact   rel.err")
    max_err_alpha = 0.0
    for energy in energies:
        alpha_bem = solver.polarizability(energy)
        alpha_exact = _analytic_sphere_alpha(radius, complex(au.eps(energy)))
        err = abs(alpha_bem[2, 2] - alpha_exact) / abs(alpha_exact)
        max_err_alpha = max(max_err_alpha, err)
        if verbose:
            print(
                f"  {energy:5.2f}  {alpha_bem[2,2].real:10.4f} "
                f"{alpha_bem[2,2].imag:10.4f}  {alpha_exact.real:10.4f} "
                f"{alpha_exact.imag:10.4f}  {err:7.2%}"
            )

    # --- (2) spectra vs exact Mie theory ---------------------------------
    # Use a small sphere: the quasi-static solver neglects retardation, and
    # the remaining BEM-Mie difference grows with the size parameter kR.
    radius_mie = 5.0
    mie_solver = BEM([Boundary(sphere(radius_mie, 28, 56), au, medium)])
    wavelengths = np.linspace(400.0, 800.0, 41)
    c_ext, _, _ = mie_solver.cross_sections(wavelengths)
    mie_ext, _, _ = mie_cross_sections(radius_mie, wavelengths, au, 1.0)
    scale = max(np.max(mie_ext), 1e-12)
    rel = np.abs(c_ext - mie_ext) / scale
    if verbose:
        print("\nBEM vs exact Mie (quasi-static limit)")
        print(
            f"  R = {radius_mie:g} nm: peak at {HBAR_C_EV_NM/wavelengths[np.argmax(c_ext)]:.3f} eV "
            f"(Mie {HBAR_C_EV_NM/wavelengths[np.argmax(mie_ext)]:.3f} eV)"
        )
        print(
            f"  max |Cext(BEM)-Cext(Mie)| / max Cext(Mie) = {rel.max():.2%} "
            f"({len(mie_solver.vertices)} vertices; residual is retardation)"
        )
    return max_err_alpha, rel.max()


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    return plt


def demo(outdir: str = "figures"):
    """Generate example spectra for a sphere, a nanorod, a dimer and a core-shell."""
    os.makedirs(outdir, exist_ok=True)
    plt = _setup_matplotlib()
    au = gold_dl()
    medium = Constant(1.0)

    # --- 1. sphere: BEM vs Mie -------------------------------------------
    radius = 5.0
    sphere_solver = BEM([Boundary(sphere(radius, 24, 48), au, medium)])
    wl = np.linspace(350.0, 900.0, 81)
    c_ext, c_abs, c_sca = sphere_solver.cross_sections(wl)
    mie_ext, mie_abs, mie_sca = mie_cross_sections(radius, wl, au, 1.0)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(wl, c_ext, "k-", lw=2.0, label="BEM  $C_{ext}$")
    ax.plot(wl, c_abs, "b--", lw=1.3, label="BEM  $C_{abs}$")
    ax.plot(wl, c_sca, "r:", lw=1.3, label="BEM  $C_{sca}$")
    ax.plot(wl, mie_ext, "o", ms=3.0, mfc="none", mec="0.4",
            label="Mie  $C_{ext}$")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Cross section (nm$^2$)")
    ax.set_title(f"Au sphere, R = {radius:g} nm (quasi-static)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "demo_sphere.png"))
    plt.close(fig)
    sphere_peak = wl[np.argmax(c_ext)]

    # --- 2. prolate spheroid (nanorod) ------------------------------------
    a, b = 22.0, 8.0
    rod = ellipsoid((a, b, b), 22, 44, name="nanorod")
    rod_solver = BEM([Boundary(rod, au, medium)])
    wl = np.linspace(400.0, 1100.0, 81)
    ext_axes, _ = rod_solver.cross_sections_axes(wl)
    ext_long, ext_trans = ext_axes[0], ext_axes[1]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(wl, ext_long, "r-", lw=2.0, label="E along major axis")
    ax.plot(wl, ext_trans, "b-", lw=2.0, label="E across minor axis")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("$C_{ext}$ (nm$^2$)")
    ax.set_title(f"Au spheroid, semi-axes ({a:g}, {b:g}, {b:g}) nm")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "demo_nanorod.png"))
    plt.close(fig)
    rod_peak = wl[np.argmax(ext_long)]

    # --- 3. dimer coupling vs monomer -------------------------------------
    r = 10.0
    gap = 2.0
    shift = r + 0.5 * gap
    monomer = sphere(r, 20, 40, name="monomer")
    dimer = combine(
        [sphere(r, 20, 40, name="left"), sphere(r, 20, 40, name="right")],
        shifts=[(-shift, 0.0, 0.0), (shift, 0.0, 0.0)],
        name="dimer",
    )
    mono_solver = BEM([Boundary(monomer, au, medium)])
    dimer_solver = BEM([Boundary(dimer, au, medium)])
    wl = np.linspace(350.0, 1000.0, 81)
    mono_ext, _, _ = mono_solver.cross_sections(wl, polarization="x")
    dimer_ext, _, _ = dimer_solver.cross_sections(wl, polarization="x")

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(wl, mono_ext, "0.5", lw=1.6, label="monomer (R=10 nm)")
    ax.plot(wl, dimer_ext, "r-", lw=2.0,
            label=f"dimer (gap = {gap:g} nm), E || axis")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("$C_{ext}$ (nm$^2$)")
    ax.set_title("Near-field coupling in an Au dimer")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "demo_dimer.png"))
    plt.close(fig)
    dimer_peak = wl[np.argmax(dimer_ext)]
    mono_peak = wl[np.argmax(mono_ext)]

    # --- 4. Au@SiO2 core-shell vs bare Au core ----------------------------
    core_radius, shell_radius = 8.0, 14.0
    silica = Constant(2.1, name="SiO2")
    bare = sphere(core_radius, 20, 40, name="Au core")
    core = sphere(core_radius, 20, 40, name="core")
    shell = sphere(shell_radius, 22, 44, name="shell")
    bare_solver = BEM([Boundary(bare, au, medium)])
    shell_solver = BEM(
        [
            Boundary(shell, silica, medium),   # outermost surface first
            Boundary(core, au, silica),
        ]
    )
    wl = np.linspace(350.0, 1000.0, 81)
    bare_ext, _, _ = bare_solver.cross_sections(wl)
    shell_ext, _, _ = shell_solver.cross_sections(wl)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(wl, bare_ext, "0.5", lw=1.6, label=f"bare Au core, R={core_radius:g} nm")
    ax.plot(wl, shell_ext, "r-", lw=2.0,
            label=f"Au@SiO$_2$, shell R={shell_radius:g} nm")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("$C_{ext}$ (nm$^2$)")
    ax.set_title("Dielectric-shell induced redshift")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "demo_core_shell.png"))
    plt.close(fig)
    core_peak = wl[np.argmax(shell_ext)]
    bare_peak = wl[np.argmax(bare_ext)]

    print("\nSummary")
    print(f"  sphere      : peak at {sphere_peak:.0f} nm")
    print(f"  nanorod     : longitudinal peak at {rod_peak:.0f} nm")
    print(f"  dimer       : peak at {dimer_peak:.0f} nm (monomer {mono_peak:.0f} nm)")
    print(f"  core-shell  : peak at {core_peak:.0f} nm (bare core {bare_peak:.0f} nm)")
    print(f"  figures written to '{outdir}'")


# ===========================================================================
# 6. Command line interface
# ===========================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Quasi-static BEM simulation of metal-nanoparticle optics"
    )
    sub = parser.add_subparsers(dest="command")

    p_test = sub.add_parser("selftest", help="validate BEM against analytic/Mie theory")
    p_test.add_argument("-q", "--quiet", action="store_true")

    p_demo = sub.add_parser("demo", help="generate example spectra (PNG files)")
    p_demo.add_argument("--outdir", default="figures", help="output directory")

    args = parser.parse_args(argv)
    if args.command == "selftest":
        selftest(verbose=not args.quiet)
    elif args.command == "demo":
        demo(args.outdir)
    else:
        parser.print_help()
        print(
            "\nExamples:\n"
            "  python mnp_optics.py selftest\n"
            "  python mnp_optics.py demo --outdir figures\n"
        )


if __name__ == "__main__":
    main()
