<!--
This file is part of AtomDB.

AtomDB is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your
option) any later version.

AtomDB is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
for more details.

You should have received a copy of the GNU General Public License
along with AtomDB. If not, see <http://www.gnu.org/licenses/>.
-->


<div style="text-align:left">
  <!-- <h1 style="margin-right: 20px;">The Selector Library</h1> -->
  <img src="https://github.com/theochem/AtomDB/blob/master/website/logo_small.png?raw=true" alt="Logo" width="200">
</div>


[![This project supports Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org/downloads)
[![pytest](https://github.com/theochem/AtomDB/actions/workflows/pytest.yaml/badge.svg?branch=master)](https://github.com/theochem/AtomDB/actions/workflows/pytest.yaml)
[![PyPI](https://img.shields.io/pypi/v/qc-AtomDB.svg)](https://pypi.python.org/pypi/qc-AtomDB/)
![License](https://img.shields.io/github/license/theochem/AtomDB)
[![pages-build-deployment](https://github.com/theochem/AtomDB/actions/workflows/pages/pages-build-deployment/badge.svg)](https://github.com/theochem/AtomDB/actions/workflows/pages/pages-build-deployment)

# AtomDB

## About

AtomDB is a versatile, free, and open-source Python library for accessing and managing atomic and
promolecular properties. It serves as an extended database or periodic table of neutral and charged
atomic properties, offering accurate experimental and computational data for various atomic
charge/multiplicity states. AtomDB is a [QC-Devs](https://qcdevs.org/) project.

## Documentation

AtomDB's documentation, including installation and usage instructions, as well as API documentation, is available at [atomdb.qcdevs.org](https://atomdb.qcdevs.org/).

### Functionality

- **Atomic scalar properties**

  AtomDB provides a wide range of atomic properties for neutral and charged atoms, including: **Atomic number**, **Atomic symbol**, **Atomic mass**, **Atomic radius**, **van der Waals radius**, **Covalent radius**, **Ionization potential**, **Electron affinity**, **Electronegativity**, **Atomic polarizability**.

- **Point dependent properties**

  AtomDB provides functions to calculate point-dependent properties, such as:
  **Electron density** $\rho(r)$,
  **Electron density gradient** $\nabla \rho(r)$,
  **Electron density Laplacian** $\nabla^2 \rho(r)$,
  **Electron density Hessian** $\nabla^2 \rho(r)$ (for these properties, only the radial part is provided),
  and **Kinetic energy density** $ked(r)$.

  The computation of contributions per orbital, set of orbitals, or spin to these properties is also supported.

- **Promolecular properties**

  AtomDB provides the capabilities to create promolecular models, and then estimate molecular properties from the atomic properties.

- **Dumping and loading**

  AtomDB provides the capability to dump and load atomic properties to and from JSON files.

For a complete list of available properties, see [this
table](https://atomdb.qcdevs.org/api/index.html#properties), and explore the full [API documentation](https://atomdb.qcdevs.org/_autosummary/atomdb.html) and [example notebooks](https://atomdb.qcdevs.org/examples/getting_started.html).

### Examples

#### Atomic Properties and Radial Electron Density

```python
import numpy as np
from atomdb import load

# Load neutral triplet carbon from the Slater dataset
carbon = load(elem="C", charge=0, mult=3, dataset="slater")
print(carbon.atnum, carbon.atmass, carbon.ip)

# Evaluate spherically averaged electron density at radial distances (in Bohr)
radii = np.linspace(0.0, 4.0, 5)
density = carbon.dens_func(spin="t")(radii)
print(density)
```

#### Building a Promolecule

```python
import numpy as np
from atomdb import make_promolecule

# Build a Be2 promolecule from atomic numbers and Cartesian coordinates (in Bohr)
coords = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
be2 = make_promolecule(atnums=[4, 4], coords=coords, dataset="slater")

points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
print("Electrons:", be2.nelec(), "Density:", be2.density(points))
```

See the [Getting Started](https://atomdb.qcdevs.org/examples/getting_started.html), [Promolecule Introduction](https://atomdb.qcdevs.org/examples/promolecule_intro.html), and [NCI Analysis](https://atomdb.qcdevs.org/examples/promolecule_nci.html) tutorials for more detailed workflows.

## How People Use AtomDB

- **Computational Chemistry:** Computing promolecular reference densities, kinetic energy densities, and non-covalent interaction (NCI) descriptors.
- **Materials Science:** Estimating molecular and solid-state properties directly from atomic and ionic radii, polarizabilities, and dispersion coefficients.
- **Machine Learning:** Generating physically grounded atomic and promolecular features for molecular property prediction and QSAR/QSPR models.

## Installation

We recommend using Python 3.9 or later. The `qc-grid` is need to run `AtomDB`. You can install it
from source for now:

```bash
pip install git+https://github.com/theochem/grid.git
```

Then,
`qc-AtomDB` can be installed using `pip`:

```bash
pip install qc-AtomDB

```


## Contributing

We welcome any contributions to the AtomDB library in accordance with our [Code of Conduct](https://qcdevs.org/guidelines/qcdevs_code_of_conduct/). Please see our [Contributing Guidelines](https://qcdevs.org/guidelines/).
Please report any issues you encounter while using AtomDB on GitHub Issues.

For further information and inquiries, please contact us at [qcdevs@gmail.com](mailto:qcdevs@gmail.com).

## Citing AtomDB

Please use the following citation in any publication using AtomDB:

```bibtex
@Article{atomdb,
    author  = {S{\'a}nchez D{\'i}az, Gabriela and Richer, Michelle and
               Mart\'{i}nez Gonz\'{a}lez, Marco and van Zyl, Maximilian and
               Pujal, Leila and Tehrani, Alireza and Bianchi, Julianna and
               Chuiko, Valerii and Erhard, Jannis and Ayers, Paul W. and
               Heidar-Zadeh, Farnaz},
    title   = {{AtomDB: A Python Library for Atomic and Promolecular Properties}},
    journal = {-},
    year    = {2024},
    url     = {https://atomdb.qcdevs.org/},
```
