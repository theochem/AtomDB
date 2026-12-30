# AtomDB is an extended periodic table database containing experimental
# and/or computational information on stable ground state
# and/or excited states of neutral and charged atomic species.
#
# Copyright (C) 2014-2015 The AtomDB Development Team
#
# This file is part of AtomDB.
#
# AtomDB is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 3
# of the License, or (at your option) any later version.
#
# AtomDB is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, see <http://www.gnu.org/licenses/>
#
# --

import os
from numbers import Number

import numpy as np
import numpy.testing as npt
import pytest

from atomdb import make_promolecule, species
from atomdb.utils import DEFAULT_REMOTE

TEST_DATAPATH = os.path.join(os.path.dirname(__file__), "data")


TEST_CASES_MAKE_PROMOLECULE = [
    pytest.param(
        {
            "atnums": [1, 1],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "dataset": "slater",
        },
        id="H2 default charge/mult",
    ),
    pytest.param(
        {
            "atnums": [6, 6],
            "charges": [1, -1],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "dataset": "slater",
        },
        id="C2 +/-1 charge, default mult",
    ),
    pytest.param(
        {
            "atnums": [6, 6],
            "charges": [1.0, -1.0],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "dataset": "slater",
        },
        id="C2 +/-1.0 float charge, default mult",
    ),
    pytest.param(
        {
            "atnums": [1, 1],
            "charges": np.zeros(2),
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "dataset": "slater",
        },
        id="H2 numpy float zero charges, default mult",
    ),
    pytest.param(
        {
            "atnums": [6, 6],
            "charges": [0.5, -0.5],
            "mults": [1, -1],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "dataset": "slater",
        },
        id="C2 +/-0.5 charge",
    ),
    pytest.param(
        {
            "atnums": [4],
            "charges": [1.2],
            "mults": [1.2],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                ],
                dtype=float,
            ),
            "dataset": "uhf_augccpvdz",
        },
        id="Be floating point charge/floating point mult",
    ),
    pytest.param(
        {
            "atnums": 4,
            "charges": 1.2,
            "mults": 1.2,
            "coords": np.asarray([0.0, 0.0, 0.0], dtype=float),
            "dataset": "uhf_augccpvdz",
        },
        id="Be floating point charge/floating point mult",
    ),
    pytest.param(
        {
            "atnums": [4],
            "charges": [1.2],
            "mults": [1],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                ],
                dtype=float,
            ),
            "dataset": "uhf_augccpvdz",
        },
        id="Be floating point charge/integer mult",
    ),
    pytest.param(
        {
            "atnums": [4],
            "charges": [1.2],
            "mults": [-1.2],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                ],
                dtype=float,
            ),
            "dataset": "uhf_augccpvdz",
        },
        id="Be floating point charge/floating point mult (neg)",
    ),
    pytest.param(
        {
            "atnums": [4],
            "charges": [1.2],
            "mults": [-1],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                ],
                dtype=float,
            ),
            "dataset": "uhf_augccpvdz",
        },
        id="Be floating point charge/integer mult (neg)",
    ),
    pytest.param(
        {
            "atnums": [6],
            "charges": [0],
            "mults": [2.5],
            "coords": np.asarray([[0.0, 0.0, 0.0]], dtype=float),
            "dataset": "nist",
        },
        id="C floating point mult, nist has no energy for C2-",
    ),
    pytest.param(
        {
            "atnums": [3, 1],
            "charges": [0, 1],
            "mults": [2, 1],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
            "dataset": "gaussian",
        },
        id="LiH with zero electrons on the hydrogen center",
    ),
    pytest.param(
        {
            "atnums": [3, 3],
            "charges": [0, 0],
            "mults": [2, 2],
            "coords": np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 5.0],
                ],
                dtype=float,
            ),
            "dataset": "gaussian",
        },
        id="Li2 with two doublet atoms",
    ),
]


@pytest.mark.parametrize("case", TEST_CASES_MAKE_PROMOLECULE)
def test_make_promolecule(case, slater_datapath):
    r"""
    Test ``make_promolecule()`` function.

    """
    atnums = case.get("atnums")
    coords = case.get("coords")
    charges = case.get("charges", None)
    mults = case.get("mults", None)
    units = case.get("units", None)
    dataset = case.get("dataset", None)

    # the slater files are not in the test data, they are downloaded from AtomDBdata
    if dataset == "slater":
        datapath, remotepath = slater_datapath, DEFAULT_REMOTE
    elif dataset == "gaussian":
        # some gaussian files (e.g. neutral Li) are downloaded from AtomDBdata into the test data
        datapath, remotepath = TEST_DATAPATH, DEFAULT_REMOTE
    else:
        datapath, remotepath = TEST_DATAPATH, None

    promol = make_promolecule(
        atnums,
        coords,
        charges=charges,
        mults=mults,
        units=units,
        dataset=dataset,
        datapath=datapath,
        remotepath=remotepath,
    )

    if isinstance(atnums, (Number, str)):
        atnums = [atnums]
    if isinstance(charges, Number):
        charges = [charges]
    if isinstance(mults, Number):
        mults = [mults]

    # Check that coefficients add up to (# centers)
    npt.assert_allclose(sum(promol.coeffs), len(atnums))

    # Check that electron number and charge are recovered
    if charges is not None:
        assert np.allclose(sum(atnums) - sum(charges), promol.nelec(), rtol=1e-7)
        assert np.allclose(sum(charges), promol.charge(), rtol=1e-7)

    # Check that spin number and multiplicity are recovered
    if mults is not None:
        assert np.allclose(sum(np.sign(m) * (abs(m) - 1) for m in mults), promol.nspin(), rtol=1e-7)
        assert np.allclose(
            abs(sum(np.sign(m) * (abs(m) - 1) for m in mults)) + 1, promol.mult(), rtol=1e-7
        )


class _StubAtom:
    def __init__(self, mu):
        self.mu = mu
        self.nelec = 2


@pytest.mark.parametrize("p", [1, 2, 3, -1])
def test_intensive_property_keeps_the_sign_of_negative_values(p):
    r"""The chemical potential is negative, so its p-mean must be a negative real number."""
    from atomdb.promolecule import _intensive_property

    values = [-0.2, -0.4]
    atoms = [_StubAtom(mu) for mu in values]
    mean = _intensive_property(atoms, [1.0, 1.0], lambda atom: atom.mu, p=p)
    expected = -((sum(abs(v) ** p for v in values) / 2) ** (1 / p))
    assert isinstance(mean, float)
    npt.assert_allclose(mean, expected, rtol=1e-12)


def test_intensive_property_rejects_mixed_signs():
    r"""A p-mean with p != 1 is not defined for values of both signs."""
    from atomdb.promolecule import _intensive_property

    atoms = [_StubAtom(-0.2), _StubAtom(0.4)]
    npt.assert_allclose(_intensive_property(atoms, [1.0, 1.0], lambda atom: atom.mu), 0.1)
    with pytest.raises(ValueError):
        _intensive_property(atoms, [1.0, 1.0], lambda atom: atom.mu, p=2)


def test_intensive_property_skips_zero_electron_center():
    r"""A bare nucleus has no ionization potential, so it must not change the mean."""
    coords = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    kwargs = {"dataset": "gaussian", "datapath": TEST_DATAPATH, "remotepath": None}
    be = make_promolecule([4], coords[:1], charges=[0], mults=[1], **kwargs)
    be_proton = make_promolecule([4, 1], coords, charges=[0, 1], mults=[1, 1], **kwargs)
    for p in (1, 2):
        npt.assert_allclose(be_proton.ip(p=p), be.ip(p=p), rtol=1e-12)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"charges": 0},
        {"mults": 3},
        {"charges": [0]},
        {"charges": [0, 0], "mults": [3]},
    ],
)


def test_make_promolecule_wrong_number_of_entries(kwargs):
    r"""Test that ``make_promolecule()`` refuses inputs that do not give one entry per atom."""
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    with pytest.raises(ValueError, match="one entry per atom"):
        make_promolecule([6, 1], coords, dataset="slater", datapath=TEST_DATAPATH, **kwargs)


def test_promolecule_hessian_laplacian_h2(slater_datapath):
    # the slater H density is exact, rho = exp(-2r) / pi, so rho' = -2 rho and rho'' = 4 rho
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
    promol = make_promolecule(
        [1, 1], coords, dataset="slater", datapath=slater_datapath, remotepath=DEFAULT_REMOTE
    )
    points = np.array([[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.3, -0.2, 3.0]])
    ref_hess = np.zeros((len(points), 3, 3))
    for coord in coords:
        dist = points - coord
        r = np.linalg.norm(dist, axis=1)
        rho = np.exp(-2 * r) / np.pi
        u = dist / r[:, None]
        # d2rho/dxi dxj = (rho'' - rho' / r) ui uj + (rho' / r) delta_ij
        ref_hess += (4 * rho + 2 * rho / r)[:, None, None] * u[:, :, None] * u[:, None, :]
        ref_hess -= (2 * rho / r)[:, None, None] * np.eye(3)
    npt.assert_allclose(promol.hessian(points), ref_hess, rtol=0, atol=1e-8)
    npt.assert_allclose(
        promol.laplacian(points), np.trace(ref_hess, axis1=1, axis2=2), rtol=0, atol=1e-8
    )


def test_make_promolecule_linear_combination_uses_remotepath(monkeypatch):
    r"""The species for a fractional multiplicity must come from ``remotepath`` too."""
    urls = []
    retrieve = species.pooch.retrieve

    def spy(url, *args, **kwargs):
        urls.append(url)
        return retrieve(url, *args, **kwargs)

    monkeypatch.setattr(species.pooch, "retrieve", spy)
    kwargs = {"dataset": "nist", "datapath": TEST_DATAPATH, "remotepath": None}
    promol = make_promolecule([6], [[0.0, 0.0, 0.0]], charges=[0], mults=[2.5], **kwargs)
    npt.assert_allclose(promol.nspin(), 1.5)
    assert urls and not any(url.startswith(DEFAULT_REMOTE) for url in urls)
