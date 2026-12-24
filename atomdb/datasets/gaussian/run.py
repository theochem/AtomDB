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

r"""Gaussian density compile function."""

import os

import numpy as np
from gbasis.evals.density import evaluate_density as eval_dens
from gbasis.wrappers import from_iodata
from grid.atomgrid import AtomGrid
from grid.onedgrid import UniformInteger
from grid.rtransform import ExpRTransform
from iodata import load_one

import atomdb
from atomdb.dm_tools import pack_basis
from atomdb.periodic import Element

__all__ = [
    "run",
]


# Parameters to generate an atomic grid from uniform radial grid
# Use 170 points, lmax = 21 for the Lebedev grid since our basis
# don't go beyond l=10 in the spherical harmonics.
BOUND = (1e-30, 2e1)  # (r_min, r_max)

NPOINTS = 1000

SIZE = 170  # Lebedev grid sizes

DEGREE = 21  #  Lebedev grid degrees


DOCSTRING = """Gaussian basis densities (UHF) Dataset

Electronic structure and density properties evaluated with def2-svpd basis set.
Stores the energy, frontier orbital estimates of the IP, mu and eta, the orbital energies and
occupations, the total density, the basis set and the spin resolved 1-RDMs. The density
derivatives and the kinetic energy density are rebuilt from the 1-RDMs (see atomdb.dm_tools).

"""


def _load_fchk(n_atom, element, n_elec, multi, basis_name, data_path):
    r"""Load Gaussian fchk file and return the iodata object

    This function finds the fchk file in the data directory corresponding to the given parameters,
    loads it and returns the iodata object.

    Parameters
    ----------
    n_atom : int
        Atomic number
    element : str
        Chemical symbol of the species
    n_elec : int
        Number of electrons
    multi : int
        Multiplicity
    basis_name : str
        Basis set name
    data_path : str
        Path to the data directory

    Returns
    -------
    iodata : iodata.IOData
        Iodata object containing the data from the fchk file
    """
    bname = basis_name.lower().replace("-", "").replace("*", "p").replace("+", "d")
    prefix = f"atom_{str(n_atom).zfill(3)}_{element}"
    tag = f"N{str(n_elec).zfill(2)}_M{multi}"
    method = f"uhf_{bname}_g09"
    # fchkpath = os.path.join(os.path.dirname(__file__), f"raw/{prefix}_{tag}_{method}.fchk")
    fchkpath = os.path.join(data_path, f"gaussian/raw/{prefix}_{tag}_{method}.fchk")
    return load_one(fchkpath)


def run(elem, charge, mult, nexc, dataset, datapath):
    r"""Compile the AtomDB database entry for densities from Gaussian wfn."""
    # Check arguments
    if nexc != 0:
        raise ValueError("Nonzero value of `nexc` is not currently supported")

    # Set up internal variables
    elem = atomdb.element_symbol(elem)
    atnum = atomdb.element_number(elem)
    nelec = atnum - charge
    nspin = mult - 1
    n_up = (nelec + nspin) // 2
    n_dn = (nelec - nspin) // 2

    # Load data from fchk
    obasis_name = "def2-svpd"
    if nelec == 0:
        # For zero-electron case. use 1-electron case as a base
        data = _load_fchk(atnum, elem, 1, 2, obasis_name, datapath)
    else:
        data = _load_fchk(atnum, elem, nelec, mult, obasis_name, datapath)

    # Unrestricted Hartree-Fock SCF results
    energy = data.energy
    norba = data.mo.norba
    mo_e_up = data.mo.energies[:norba]
    mo_e_dn = data.mo.energies[norba:]
    occs_up = data.mo.occs[:norba]
    occs_dn = data.mo.occs[norba:]
    mo_coeffs = data.mo.coeffs  # ndarray(nbasis, norba + norbb)
    coeffs_a = mo_coeffs[:, :norba]
    coeffs_b = mo_coeffs[:, norba:]

    # check for inconsistencies in filenames
    if nelec != 0 and not np.allclose([n_up, n_dn], [sum(occs_up), sum(occs_dn)]):
        raise ValueError(f"Inconsistent data in fchk file for N: {atnum}, M: {mult} CH: {charge}")

    # Prepare data for computing Species properties
    # density matrix in AO basis
    dm1_up = np.dot(coeffs_a * occs_up, coeffs_a.T)
    dm1_dn = np.dot(coeffs_b * occs_dn, coeffs_b.T)
    dm1_tot = data.one_rdms["scf"]

    # Make grid
    onedg = UniformInteger(NPOINTS)  # number of uniform grid points.
    rgrid = ExpRTransform(*BOUND).transform_1d_grid(onedg)  # radial grid
    atgrid = AtomGrid(rgrid, degrees=[DEGREE], sizes=[SIZE], center=np.array([0.0, 0.0, 0.0]))

    # Evaluate the total density on the grid and spherically average it. The other local
    # properties (density derivatives, kinetic energy density, Hartree potential) are not
    # stored; atomdb.dm_tools rebuilds them from the basis set and the 1-RDMs.
    obasis = from_iodata(data)
    dens_tot = eval_dens(dm1_tot, obasis, atgrid.points, transform=None)
    rs = rgrid.points
    dens_avg_tot = atgrid.spherical_average(dens_tot)(rs)

    # Get information about the element
    atom = Element(elem)
    atmass = atom.mass
    cov_radius, vdw_radius, at_radius, polarizability, dispersion = [
        None,
    ] * 5
    # overwrite values for neutral atomic species
    if charge == 0:
        cov_radius, vdw_radius, at_radius = (atom.cov_radius, atom.vdw_radius, atom.at_radius)
        polarizability = atom.pold
        dispersion = {"C6": atom.c6}

    # Conceptual-DFT properties from the frontier orbital energies (Koopmans' theorem)
    # The HOMO can be a beta orbital (O, F, Mn, ...), so take the highest occupied spin orbital
    if nelec != 0:
        occupied = np.concatenate([mo_e_up[:n_up], mo_e_dn[:n_dn]])
        ip = -occupied.max()  # - energy of the highest occupied spin orbital
        virtuals = np.concatenate([mo_e_up[n_up:], mo_e_dn[n_dn:]])
        ea = -virtuals.min()  # - energy of the lowest unoccupied spin orbital
        mu = -(ip + ea) / 2
        eta = ip - ea
    else:
        ip = ea = mu = eta = 0.0

    # Set appropriate values to zero for zero-electron case
    if nelec == 0:
        energy = 0.0
        mo_e_up[...] = 0
        mo_e_dn[...] = 0
        occs_up[...] = 0
        occs_dn[...] = 0
        dens_avg_tot[...] = 0
        # Density matrices
        dm1_up = np.zeros_like(dm1_up)
        dm1_dn = np.zeros_like(dm1_dn)

    # Return Species instance
    fields = dict(
        elem=elem,
        atnum=atnum,
        obasis_name=obasis_name,
        obasis=pack_basis(data.obasis),
        dm1_a=dm1_up,
        dm1_b=dm1_dn,
        nelec=nelec,
        nspin=nspin,
        nexc=nexc,
        atmass=atmass,
        cov_radius=cov_radius,
        vdw_radius=vdw_radius,
        at_radius=at_radius,
        polarizability=polarizability,
        dispersion=dispersion,
        energy=energy,
        mo_energy_a=mo_e_up,
        mo_energy_b=mo_e_dn,
        mo_occs_a=occs_up,
        mo_occs_b=occs_dn,
        ip=ip,
        # ea=ea,
        mu=mu,
        eta=eta,
        rs=rs,
        # Density
        dens_tot=dens_avg_tot,
    )
    return atomdb.Species(dataset, fields)
