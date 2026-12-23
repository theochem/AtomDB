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
    fchk = os.path.join(TEST_DATAPATH, "gaussian", fchk)
    shutil.copy(fchk, datapath / "gaussian" / "raw")
    return run(elem, charge, mult, 0, "gaussian", str(datapath)), str(datapath), fchk


@pytest.fixture(scope="module")
def reference(compiled):
    r"""Spherically averaged properties computed from the fchk file on an atomic grid.

    This is how the Gaussian dataset used to build its stored grids, so the values from
    the stored 1-RDMs must agree with these.
    """
    from gbasis.evals.density import evaluate_density, evaluate_posdef_kinetic_energy_density
    from gbasis.wrappers import from_iodata
    from grid.atomgrid import AtomGrid
    from grid.onedgrid import UniformInteger
    from grid.rtransform import ExpRTransform
    from iodata import load_one

    from atomdb.datasets.gaussian.run import BOUND, NPOINTS, SIZE
    from atomdb.datasets.tools import eval_radial_d_density, eval_radial_dd_density

    sp, _, fchk = compiled
    data = load_one(fchk)
    basis = from_iodata(data)
    norba = data.mo.norba
    coeffs, occs = data.mo.coeffs, data.mo.occs
    dm_a = (coeffs[:, :norba] * occs[:norba]) @ coeffs[:, :norba].T
    dm_b = (coeffs[:, norba:] * occs[norba:]) @ coeffs[:, norba:].T
    rgrid = ExpRTransform(*BOUND).transform_1d_grid(UniformInteger(NPOINTS))
    atgrid = AtomGrid(rgrid, sizes=[SIZE], center=np.zeros(3))
    pts, rs = atgrid.points, rgrid.points
    assert np.allclose(rs, sp._data.rs)

    def average(values):
        return atgrid.spherical_average(values)(rs)

    dm_t = dm_a + dm_b
    return {
        ("dens", "t"): average(evaluate_density(dm_t, basis, pts)),
        ("dens", "a"): average(evaluate_density(dm_a, basis, pts)),
        ("dens", "b"): average(evaluate_density(dm_b, basis, pts)),
        ("dens", "m"): average(evaluate_density(dm_a - dm_b, basis, pts)),
        ("d_dens", "t"): average(eval_radial_d_density(dm_t, basis, pts)),
        ("dd_dens", "t"): average(eval_radial_dd_density(dm_t, basis, pts)),
        ("ked", "t"): average(evaluate_posdef_kinetic_energy_density(dm_t, basis, pts)),
        ("ked", "a"): average(evaluate_posdef_kinetic_energy_density(dm_a, basis, pts)),
    }


def _close(values, ref, rs, tol=1e-7):
    mask = (rs > 1e-3) & (rs < 15)
    scale = max(np.abs(ref[mask]).max(), 1e-12)
    return np.allclose(values[mask], ref[mask], rtol=0, atol=tol * scale)


def test_gaussian_stores_only_compact_data(compiled):
    # the dataset keeps the total density, the scalars, the orbital energies and occupations,
    # the basis set and the 1-RDMs, and no other local functions
    sp, _, _ = compiled
    data = sp._data
    assert data.dens_tot.shape == data.rs.shape
    assert dm_tools.has_density_matrix(sp)
    for field in (
        "mo_dens_a",
        "mo_dens_b",
        "mo_d_dens_a",
        "mo_d_dens_b",
        "d_dens_tot",
        "mo_dd_dens_a",
        "mo_dd_dens_b",
        "dd_dens_tot",
        "mo_ked_a",
        "mo_ked_b",
        "ked_tot",
    ):
        assert np.size(getattr(data, field)) == 0, field
    for scalar in ("energy", "ip", "mu", "eta"):
        assert isinstance(getattr(sp, scalar), float), scalar


@pytest.mark.parametrize(
    "prop, spin",
    [
        ("dens", "t"),
        ("dens", "a"),
        ("dens", "b"),
        ("dens", "m"),
        ("d_dens", "t"),
        ("dd_dens", "t"),
        ("ked", "t"),
        ("ked", "a"),
    ],
)
def test_eval_radial_matches_atomic_grid(compiled, reference, prop, spin):
    # the properties rebuilt from the stored basis and 1-RDMs match the atomic grid values
    sp, _, _ = compiled
    values = dm_tools.eval_radial(sp, prop, spin=spin)
    assert values.shape == sp._data.rs.shape
    assert _close(values, reference[(prop, spin)], sp._data.rs)


def test_stored_density_matches_atomic_grid(compiled, reference):
    # the stored density comes from the total 1-RDM in the fchk file, which is printed with
    # fewer digits than the MO coefficients, so the two agree to about 1e-9
    sp, _, _ = compiled
    assert _close(sp._data.dens_tot, reference[("dens", "t")], sp._data.rs)


@pytest.mark.parametrize(
    "method, prop, spin",
    [
        ("dens_func", "dens", "t"),
        ("dens_func", "dens", "a"),
        ("dens_func", "dens", "b"),
        ("d_dens_func", "d_dens", "t"),
        ("dd_dens_func", "dd_dens", "t"),
        ("ked_func", "ked", "t"),
        ("ked_func", "ked", "a"),
    ],
)
def test_species_splines_use_density_matrix(compiled, reference, method, prop, spin):
    # the usual Species splines still work for the properties that are no longer stored
    sp, _, _ = compiled
    rs = sp._data.rs
    spline = getattr(sp, method)(spin=spin)
    assert _close(spline(rs), reference[(prop, spin)], rs)


def test_species_laplacian_uses_density_matrix(compiled, reference):
    sp, _, _ = compiled
    rs = sp._data.rs
    mask = (rs > 1e-2) & (rs < 15)
    lapl = reference[("dd_dens", "t")] + 2 * reference[("d_dens", "t")] / rs
    values = sp.dd_dens_lapl_func()(rs)
    assert np.allclose(values[mask], lapl[mask], rtol=0, atol=1e-7 * np.abs(lapl[mask]).max())


def test_species_orbital_index_needs_orbitals(compiled):
    # orbital resolved properties need the MO coefficients, which are not stored
    sp, _, _ = compiled
    with pytest.raises(ValueError, match="orbital resolved"):
        sp.dens_func(spin="a", index=[0])


def test_conceptual_dft_from_frontier_orbitals(compiled):
    sp, _, _ = compiled
    data = sp._data
    n_a, n_b = round(data.mo_occs_a.sum()), round(data.mo_occs_b.sum())
    homo = max(data.mo_energy_a[:n_a].max(), data.mo_energy_b[:n_b].max(initial=-np.inf))
    lumo = min(data.mo_energy_a[n_a:].min(), data.mo_energy_b[n_b:].min())
    assert np.isclose(sp.ip, -homo)
    assert np.isclose(sp.mu, (homo + lumo) / 2)
    assert np.isclose(sp.eta, lumo - homo)
    assert sp.eta > 0


def test_eval_radial_hartree(compiled):
    # the Hartree potential agrees with the radial integral of the spherical density
    sp, _, _ = compiled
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


@pytest.mark.parametrize("prop", dm_tools.PROPERTIES)
@pytest.mark.parametrize("spin", ["t", "a"])
def test_eval_radial_at_nucleus(compiled, prop, spin):
    # r = 0 gives the limit of each property, the same as a point next to the nucleus
    sp, _, _ = compiled
    values = dm_tools.eval_radial(sp, prop, rs=np.array([0.0, 1e-30, 1.0]), spin=spin)
    assert np.all(np.isfinite(values))
    assert np.allclose(values[0], values[1], rtol=1e-10, atol=1e-12)
    only_nucleus = dm_tools.eval_radial(sp, prop, rs=np.array([0.0]), spin=spin)
    assert np.allclose(only_nucleus, values[:1], rtol=1e-10, atol=1e-12)


def test_density_matrix_dump_and_load(compiled):
    # the basis and the 1-RDMs survive writing and reading the msgpack file
    sp, datapath, _ = compiled
    dump(sp, datapath=datapath)
    loaded = load(sp.elem, sp.charge, sp.mult, dataset="gaussian", datapath=datapath)
    assert dm_tools.has_density_matrix(loaded)
    assert np.allclose(loaded._data.dm1_a, sp._data.dm1_a)
    assert np.allclose(loaded._data.dm1_b, sp._data.dm1_b)
    assert np.isclose(loaded.mu, sp.mu) and np.isclose(loaded.eta, sp.eta)
    rs = sp._data.rs
    assert np.allclose(loaded.ked_func()(rs), sp.ked_func()(rs))


def test_density_matrix_traces_to_electron_count(compiled):
    # Tr(D S) gives the number of electrons of each spin
    from gbasis.integrals.overlap import overlap_integral

    sp, _, _ = compiled
    olp = overlap_integral(dm_tools.unpack_basis(sp._data.obasis))
    n_a = np.trace(dm_tools.density_matrix(sp, "a") @ olp)
    n_b = np.trace(dm_tools.density_matrix(sp, "b") @ olp)
    assert np.isclose(n_a, sp._data.mo_occs_a.sum())
    assert np.isclose(n_b, sp._data.mo_occs_b.sum())


def test_species_without_density_matrix():
    # files written before this change keep their grids and still load and work
    sp = load("Be", 0, 1, dataset="gaussian", datapath=TEST_DATAPATH)
    assert not dm_tools.has_density_matrix(sp)
    rs = sp._data.rs[:5]
    assert np.allclose(sp.dens_func(spin="a")(rs), sp.dens_func(spin="b")(rs))
    with pytest.raises(ValueError, match="does not store"):
        dm_tools.eval_radial(sp, "dens")


def test_eval_radial_rejects_unknown_input(compiled):
    sp, _, _ = compiled
    with pytest.raises(ValueError, match="Unknown property"):
        dm_tools.eval_radial(sp, "esp")
    with pytest.raises(ValueError, match="Invalid `spin`"):
        dm_tools.eval_radial(sp, "dens", spin="x")
