# PEEM Analysis (NanoESCA, ELI-ALPS)
This repository contains scripts, analysis code and example data for measurements from the NanoESCA endstation at the ELI-ALPS beamline in Szeged, Hungary. It covers two things:

1. **Data conversion.** The measured data are converted into standardised and machine-readable files following FAIR (findable, accessible, interoperable, reusable) principles. The data structure follows the NeXus standard defined by the FAIRmat consortium for a variety of microscopy and spectroscopy applications (https://fairmat-nfdi.github.io/nexus_definitions/).
2. **Analysis with a graphical interface.** An ipywidgets application to explore and analyse the converted stacks: static energy-dependent measurements in momentum space and real space, time-resolved RABBITT measurements in momentum space, and the comparison with calculations.

This repository is part of the published research paper https://doi.org/10.1016/j.carbon.2026.122301 and the corresponding data stored at https://doi.org/10.48436/v573m-dsx73.

## Repository layout
| Path | Content |
| --- | --- |
| `data/` | Converted example stacks (`.nxs`), see [data/README.md](data/README.md) |
| `src/` | Application launchers and the original analysis notebooks, see [src/README.md](src/README.md) |
| `src/peem/` | The Python package behind the GUI, see [src/peem/README.md](src/peem/README.md) |
| `2025_ELI_ALPS_List.csv` | Measurement list: positions of the high-symmetry points, kernel size, start values for fits, error correction factors |
| `results/` | Output of the GUI (TIFF, CSV, npy, figures). Created on first use |
| `pyproject.toml`, `uv.lock` | Python version and dependencies |

## Quick start
After the installation below, start the GUI from the `src` folder in one of two ways:

```console
 >cd src
 >uv run run_peem_app.py
```
opens a stand-alone window, or open `src/peem_app.ipynb` in Jupyter or VS Code (select the kernel of this project's `.venv`) and run the single cell. The GUI is described in [src/README.md](src/README.md).

## Install
```console
 >curl -LsSf https://astral.sh/uv/install.sh | sh
 ```
```console
 >brew install uv
 ```
 ```console
 >wget -qO- https://astral.sh/uv/install.sh | sh
 ```
 ```console
 >pip install uv
 ```
 and with powershell on Windows using *irm*
  ```console
 >powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
 ```

 Once, *uv* is available, it is possible to install all the necessary Python libraries and version by executing in the main directory of the folder where the **pyproject.toml** file lives the command
  ```console
 >uv sync
 ```
When running *uv sync* it performs the following steps:
1. Reads **.python-version** to determine which Python version to use (if configured)
2. Reads **pyproject.toml** to identify project dependencies and configurations (e.g. libraries and versions)
3. Creates **.venv/** in your project directory if it does not exist
4. Installs the dependencies specified in your project configurations
5. Updates **uv.lock** if necessary to reflect the resolved dependencies.

As usual, you can activate the environment by running
  ```console
 >source .venv/bin/activate
 ```

 You can install missing packages by running 
   ```console
 >uv add numpy
 ```
for example. This also adds the package to the *pyproject.toml* file. 

You can also run Python scripts using the Python version installed by uv by typing
  ```console
 >uv run EXAMPLE_SCRIPT.py
 ```

Just as a note here: We use Python 3.12.13.

## Contact person for this script
Florian Simperl

## License
See the [LICENSE](LICENSE) file in the main directory. Note that the header cells of the original notebooks in `src/` state the MIT license; please make sure the two statements agree before publishing.
