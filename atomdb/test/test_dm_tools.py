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

import os
import shutil

import numpy as np
import pytest
from importlib_resources import files
from scipy.integrate import cumulative_trapezoid

from atomdb import dm_tools, dump, load

# these tests compile Gaussian species, which needs gbasis, grid and iodata
pytestmark = pytest.mark.dev

TEST_DATAPATH = os.fspath(files("atomdb.test.data")._paths[0])

# (element, charge, multiplicity, fchk file in the test data)
SPECIES = [
    ("H", -1, 1, "atom_001_H_N02_M1_uhf_def2svpd_g09.fchk"),
    ("Ar", 0, 1, "atom_018_Ar_N18_M1_uhf_def2svpd_g09.fchk"),
]


@pytest.fixture(scope="module", params=SPECIES, ids=[s[0] for s in SPECIES])
def compiled(request, tmp_path_factory):
    r"""Compile a Gaussian species from the test fchk file and return it with its data path."""
    from atomdb.datasets.gaussian.run import run

    elem, charge, mult, fchk = request.param
    datapath = tmp_path_factory.mktemp(f"gaussian_{elem}")
    os.makedirs(datapath / "gaussian" / "raw")
    shutil.copy(os.path.join(TEST_DATAPATH, "gaussian", fchk), datapath / "gaussian" / "raw")
    return run(elem, charge, mult, 0, "gaussian", str(datapath)), str(datapath)


@pytest.mark.parametrize(
    "prop, field",
    [
        ("dens", "dens_tot"),
        ("d_dens", "d_dens_tot"),
        ("dd_dens", "dd_dens_tot"),
        ("ked", "ked_tot"),
    ],
)
def test_eval_radial_matches_stored_grids(compiled, prop, field):
    # the properties rebuilt from the basis and 1-RDMs match the grids the dataset stores
    sp, _ = compiled
    rs = sp._data.rs
    mask = (rs > 1e-3) & (rs < 15)
    ref = getattr(sp._data, field)
    values = dm_tools.eval_radial(sp, prop)
    assert values.shape == rs.shape
    assert np.allclose(values[mask], ref[mask], rtol=0, atol=1e-7 * np.abs(ref[mask]).max())


@pytest.mark.parametrize("spin", ["a", "b"])
def test_eval_radial_spin_density(compiled, spin):
    # the alpha and beta densities match the sum of the stored orbital densities
    sp, _ = compiled
    rs = sp._data.rs
    stored = getattr(sp._data, f"mo_dens_{spin}").reshape(-1, len(rs)).sum(axis=0)
    values = dm_tools.eval_radial(sp, "dens", spin=spin)
    assert np.allclose(values, stored, rtol=0, atol=1e-8 * stored.max())


def test_eval_radial_hartree(compiled):
    # the Hartree potential agrees with the radial integral of the spherical density
    sp, _ = compiled
    rs, rho = sp._data.rs, sp._data.dens_tot
    charge = cumulative_trapezoid(4 * np.pi * rs**2 * rho, rs, initial=0)
    outer = cumulative_trapezoid(4 * np.pi * rs * rho, rs, initial=0)
    v_radial = charge / np.where(rs > 0, rs, 1) + (outer[-1] - outer)
    idx = [np.argmin(np.abs(rs - r)) for r in (0.1, 1.0, 5.0, 10.0)]
    values = dm_tools.eval_radial(sp, "hartree", rs=rs[idx])
    assert np.allclose(values, v_radial[idx], rtol=5e-3)
    # far from the atom the potential is that of a point charge with the electron count
    far = dm_tools.eval_radial(sp, "hartree", rs=np.array([40.0]))
    assert np.allclose(far * 40.0, sp.nelec, rtol=1e-6)


def test_density_matrix_dump_and_load(compiled):
    # the basis and the 1-RDMs survive writing and reading the msgpack file
    sp, datapath = compiled
    dump(sp, datapath=datapath)
    loaded = load(sp.elem, sp.charge, sp.mult, dataset="gaussian", datapath=datapath)
    assert dm_tools.has_density_matrix(loaded)
    assert np.allclose(loaded._data.dm1_a, sp._data.dm1_a)
    assert np.allclose(loaded._data.dm1_b, sp._data.dm1_b)
    assert np.allclose(dm_tools.eval_radial(loaded, "dens"), dm_tools.eval_radial(sp, "dens"))


def test_density_matrix_traces_to_electron_count(compiled):
    # Tr(D S) gives the number of electrons of each spin
    from gbasis.integrals.overlap import overlap_integral

    sp, _ = compiled
    olp = overlap_integral(dm_tools.unpack_basis(sp._data.obasis))
    n_a = np.trace(dm_tools.density_matrix(sp, "a") @ olp)
    n_b = np.trace(dm_tools.density_matrix(sp, "b") @ olp)
    assert np.isclose(n_a, sp._data.mo_occs_a.sum())
    assert np.isclose(n_b, sp._data.mo_occs_b.sum())


def test_species_without_density_matrix():
    # datasets that do not store the 1-RDMs give a clear error
    sp = load("Be", 0, 1, dataset="gaussian", datapath=TEST_DATAPATH)
    assert not dm_tools.has_density_matrix(sp)
    with pytest.raises(ValueError, match="does not store"):
        dm_tools.eval_radial(sp, "dens")


def test_eval_radial_rejects_unknown_input(compiled):
    sp, _ = compiled
    with pytest.raises(ValueError, match="Unknown property"):
        dm_tools.eval_radial(sp, "esp")
    with pytest.raises(ValueError, match="Invalid `spin`"):
        dm_tools.eval_radial(sp, "dens", spin="x")
