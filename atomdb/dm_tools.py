# This file is part of AtomDB.
#
# AtomDB is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# AtomDB is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
# for more details.
#
# You should have received a copy of the GNU General Public License
# along with AtomDB. If not, see <http://www.gnu.org/licenses/>.

r"""Rebuild local properties of a species from its basis set and 1-RDM.

Datasets computed in a Gaussian basis can store the basis set and the spin resolved
one-electron reduced density matrices (1-RDMs) instead of local functions on a grid.
The functions in this module use gbasis to evaluate the spherically averaged density,
its radial derivatives, the kinetic energy density and the Hartree (Coulomb) potential
of the electrons from those two pieces of data.

gbasis, grid and iodata are optional dependencies of AtomDB, so they are imported
only when a property is evaluated.
"""

import numpy as np

__all__ = [
    "density_matrix",
    "eval_radial",
    "has_density_matrix",
    "pack_basis",
    "unpack_basis",
]


# Lebedev degree used to spherically average the properties, same as the Gaussian dataset
DEGREE = 21

PROPERTIES = ("dens", "d_dens", "dd_dens", "ked", "hartree")


def pack_basis(obasis):
    r"""Store an iodata ``MolecularBasis`` of a single atom as plain Python types.

    Parameters
    ----------
    obasis : iodata.basis.MolecularBasis
        Basis set of the atom. All shells must be centered on the atom.

    Returns
    -------
    dict
        Shells, conventions and primitive normalization of the basis. The dictionary only
        holds lists, strings and numbers, so it can be written with msgpack or JSON.

    """
    shells = []
    for shell in obasis.shells:
        shells.append(
            {
                "angmoms": [int(i) for i in shell.angmoms],
                "kinds": list(shell.kinds),
                "exponents": np.asarray(shell.exponents, dtype=float).tolist(),
                "coeffs": np.asarray(shell.coeffs, dtype=float).tolist(),
            }
        )
    conventions = [
        [int(angmom), kind, list(names)] for (angmom, kind), names in obasis.conventions.items()
    ]
    return {
        "shells": shells,
        "conventions": conventions,
        "primitive_normalization": obasis.primitive_normalization,
    }


def unpack_basis(data):
    r"""Rebuild the gbasis shells of a basis stored with :func:`pack_basis`.

    The atom sits at the origin, as in the radial grids of AtomDB.

    Parameters
    ----------
    data : dict
        Basis set as returned by :func:`pack_basis`.

    Returns
    -------
    list of gbasis.contractions.GeneralizedContractionShell
        Shells in the same order and with the same conventions as the stored basis, so
        the stored density matrices can be used with them directly.

    """
    from gbasis.wrappers import from_iodata
    from iodata import IOData
    from iodata.basis import MolecularBasis, Shell

    shells = [
        Shell(
            0,
            np.array(shell["angmoms"]),
            list(shell["kinds"]),
            np.array(shell["exponents"], dtype=float),
            np.array(shell["coeffs"], dtype=float).reshape(len(shell["exponents"]), -1),
        )
        for shell in data["shells"]
    ]
    conventions = {(angmom, kind): names for angmom, kind, names in data["conventions"]}
    obasis = MolecularBasis(shells, conventions, data["primitive_normalization"])
    mol = IOData(atcoords=np.zeros((1, 3)), atnums=np.array([1]), obasis=obasis)
    return from_iodata(mol)


def has_density_matrix(species):
    r"""Return True if the species stores a basis set and spin resolved 1-RDMs."""
    data = species._data
    return bool(data.obasis) and np.size(data.dm1_a) > 0 and np.size(data.dm1_b) > 0


def density_matrix(species, spin="t"):
    r"""Return the 1-RDM of a species in its atomic orbital basis.

    Parameters
    ----------
    species : atomdb.Species
        Species with a stored basis set and 1-RDMs.
    spin : str, default="t"
        "t" for alpha + beta, "a" for alpha, "b" for beta, or "m" for alpha - beta.

    Returns
    -------
    np.ndarray(K, K)
        Density matrix in the basis of :func:`unpack_basis`.

    """
    if spin not in ("t", "a", "b", "m"):
        raise ValueError(f"Invalid `spin` parameter '{spin}'; choose one of ('t'| 'a' | 'b' | 'm')")
    if not has_density_matrix(species):
        raise ValueError(f"Dataset '{species.dataset}' does not store a basis set and 1-RDMs.")
    dm_a, dm_b = np.asarray(species._data.dm1_a), np.asarray(species._data.dm1_b)
    if species.spinpol == -1:
        dm_a, dm_b = dm_b, dm_a
    return {"t": dm_a + dm_b, "a": dm_a, "b": dm_b, "m": dm_a - dm_b}[spin]


def eval_radial(species, prop="dens", rs=None, spin="t", degree=DEGREE):
    r"""Evaluate a spherically averaged property of a species from its 1-RDM.

    Parameters
    ----------
    species : atomdb.Species
        Species with a stored basis set and 1-RDMs.
    prop : str, default="dens"
        One of "dens" (electron density), "d_dens" (first radial derivative of the
        density), "dd_dens" (second radial derivative of the density), "ked" (positive
        definite kinetic energy density) or "hartree" (Coulomb potential of the electrons).
    rs : np.ndarray(N,), optional
        Radial points in bohr. By default the radial grid of the species is used.
    spin : str, default="t"
        "t" for alpha + beta, "a" for alpha, "b" for beta, or "m" for alpha - beta.
    degree : int, default=21
        Degree of the Lebedev grid used for the spherical average.

    Returns
    -------
    np.ndarray(N,)
        Spherical average of the property at each radial point.

    """
    from gbasis.evals.density import (
        evaluate_density,
        evaluate_density_laplacian,
        evaluate_posdef_kinetic_energy_density,
    )
    from gbasis.evals.electrostatic_potential import electrostatic_potential
    from grid.angular import AngularGrid

    from atomdb.datasets.tools import eval_radial_d_density, eval_radial_dd_density

    if prop not in PROPERTIES:
        raise ValueError(f"Unknown property '{prop}'; choose one of {PROPERTIES}")
    rs = np.asarray(species._data.rs if rs is None else rs, dtype=float)
    dm = density_matrix(species, spin=spin)
    basis = unpack_basis(species._data.obasis)

    # Points on spheres of radius r, one sphere per radial point
    angular = AngularGrid(degree=degree)
    weights = angular.weights / angular.weights.sum()
    points = (rs[:, None, None] * angular.points[None, :, :]).reshape(-1, 3)

    if not np.any(dm):
        return np.zeros_like(rs)

    # The radial direction is not defined at the nucleus. There the spherical average of the
    # first radial derivative goes to 0 and that of the second one to the laplacian / 3.
    at_nucleus = rs == 0
    if prop in ("d_dens", "dd_dens") and np.any(at_nucleus):
        values = np.zeros_like(rs)
        if not np.all(at_nucleus):
            values[~at_nucleus] = eval_radial(species, prop, rs[~at_nucleus], spin, degree)
        if prop == "dd_dens":
            values[at_nucleus] = evaluate_density_laplacian(dm, basis, np.zeros((1, 3)))[0] / 3
        return values

    if prop == "dens":
        values = evaluate_density(dm, basis, points)
    elif prop == "d_dens":
        values = eval_radial_d_density(dm, basis, points)
    elif prop == "dd_dens":
        values = eval_radial_dd_density(dm, basis, points)
    elif prop == "ked":
        values = evaluate_posdef_kinetic_energy_density(dm, basis, points)
    else:
        # gbasis returns the potential of the nuclei minus that of the electrons, so passing
        # no nuclei leaves minus the Hartree potential (a zero charge at the origin would
        # give 0 / 0 at r = 0)
        values = -electrostatic_potential(basis, dm, points, np.empty((0, 3)), np.empty(0))
    return values.reshape(len(rs), -1) @ weights
