# CROWD-city: walking pace in cities worldwide

[![Lint](https://github.com/crowd-dataset/crowd-city/actions/workflows/linter.yml/badge.svg?branch=main)](https://github.com/crowd-dataset/crowd-city/actions/workflows/linter.yml)
[![Python 3.10](https://img.shields.io/badge/python-3.10.18-blue.svg)](https://www.python.org/downloads/release/python-31018/)
[![Package manager: uv](https://img.shields.io/badge/package%20manager-uv-green)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)
[![Dataset: CROWD](https://img.shields.io/badge/dataset-CROWD-orange)](https://github.com/crowd-dataset/crowd)

Do people walk faster in larger cities? This repository measures walking pace in dashcam video from the [CROWD dataset](https://github.com/crowd-dataset/crowd) and compares it with city size. It holds the pipeline that detects road crossings and measures pace, and the code behind every figure, table and number of the paper *Walking pace barely changes with city size*.

[![Walking pace against city size](figures/paper/fig_city_size.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/paper/fig_city_size.html)
*Walking pace against city size. Dots are localities; the dashed line is the classic relation from the 1970s. **a**, crossing speed; **b**, **c**, step frequency of people crossing and of people on footpaths; **d**, mean pace by class of city size; **e**, measured slopes as a share of the classic relation. Click a figure to open its interactive version.*

**Main findings**

- Pace was measured in up to 442 localities in 123 countries, in two independent ways: crossing speed, calibrated against lidar, and step frequency.
- Per tenfold increase in population, crossing speed changed by +0.24% (95% confidence interval −1.34 to +1.87), against 19.7% in the classic relation. Step frequency did not rise.
- Both measures did detect slower walking in company and in crowds.

## Contents

[Installation](#installation) · [Usage](#usage) · [Documentation](#documentation) · [Figures](#figures) · [Repository structure](#repository-structure) · [Citation](#citation) · [Contributing and contact](#contributing-and-contact) · [License](#license)

## Installation

The project uses Python 3.10.18 and the package manager [`uv`](https://docs.astral.sh/uv/getting-started/installation/), which also installs the right Python version.

```bash
git clone https://github.com/crowd-dataset/crowd-city
cd crowd-city
uv sync --frozen
```

<details>
<summary>Installing <code>uv</code>, and what to do if it reports "Permission denied"</summary>

**macOS and Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell)**

```powershell
irm https://astral.sh/uv/install.ps1 | iex
```

`uv` stores Python versions in `~/.local/share/uv` (macOS, Linux) or `%LOCALAPPDATA%\uv` (Windows). If another tool created that folder, for example with `sudo`, make it yours again:

```bash
mkdir -p ~/.local/share/uv
chown -R "$(id -un)":"$(id -gn)" ~/.local/share/uv
chmod -R u+rwX ~/.local/share/uv
```

```powershell
New-Item -ItemType Directory -Force "$env:LOCALAPPDATA\uv"
icacls "$env:LOCALAPPDATA\uv" /grant "$($env:UserName):(OI)(CI)F"
```

</details>

## Usage

| To | Run | Needs |
|---|---|---|
| Draw the figures of the paper | `uv run python -m utils.plotting.paper_figures` | nothing more; the data are in [`paper_data/`](paper_data/README.md) |
| Calculate the numbers and tables of the paper | `uv run python paper_analysis/run_all.py` | the input files listed in [`paper_analysis/`](paper_analysis/README.md) |
| Run the pipeline on the footage | `uv run python analysis.py` | `mapping.csv`, the detection files and a `config` file |
| Review crossings by hand | `uv run python -m tools.crossing_review` | access to the video file server |

For the pipeline, copy `default.config` to `config` and set the paths to your data. Every setting is explained in the [configuration guide](docs/configuration.md). Keys for external services go into a file `secret`, formatted like `default.secret`; never commit it.

`mapping.csv` is a copy of the list in the [CROWD repository](https://github.com/crowd-dataset/crowd) (16 December 2026). The paper used the [version of 28 October 2026](https://github.com/crowd-dataset/crowd/blob/b599b9679e6fcff2bef666e56c102c6210dfc0db/mapping.csv), in which the localities have other `id` numbers.

## Documentation

| Page | Content |
|---|---|
| [Configuration](docs/configuration.md) | all settings, choosing cities, road-surface segmentation |
| [Manual verification of crossings](docs/crossing_review.md) | the review tool, the test videos and the precision of the crossing rule |
| [Calibration of the speed model](docs/speed_calibration.md) | accuracy against lidar and what was tried |
| [Numbers and tables of the paper](paper_analysis/README.md) | order of the scripts and the input files |
| [Data behind the figures](paper_data/README.md) | columns, sources and licences |
| [Results for 100 cities](docs/results_100_cities.md) | the pipeline's standard figures from an earlier run |

![Crossings found by the pipeline](docs/images/crossing_samples_good.jpg)
*Crossings found by the pipeline in Catania, Birmingham, Prague and the United States, with the road (red) and footpath (green) found by the segmentation model.*

## Figures

Click a figure to open its interactive version.

[![The localities of the dataset](figures/paper/fig_sample.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/paper/fig_sample.html)
*The localities with footage (**a**), their population (**b**) and the number of tracks per locality (**c**). Filled circles have at least 50 tracks with a crossing speed; open circles have at least 50 tracks with a step frequency only.*

[![Validation of the two measures](figures/paper/fig_validation.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/paper/fig_validation.html)
*Model speed against lidar speed (**a**), step frequency against lidar speed (**b**), agreement of the two measures across localities (**c**), and the effects of walking with a companion and of crowding (**d**).*

[![Variation between localities](figures/paper/fig_variation.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/paper/fig_variation.html)
*Spread of the locality means next to the spread expected from sampling noise alone (**a**), shares of variance (**b**), and reliability of a locality mean against its number of tracks (**c**).*

<details>
<summary><b>Further figures:</b> pace by class of city size, calibration of the speed model</summary>

[![Pace by class of city size](figures/paper/fig_ed_classes.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/paper/fig_ed_classes.html)
*Difference from the overall mean in six classes of urban-centre population, for each measure.*

[![Calibration of the speed model against lidar](figures/paper/fig_ed_calibration.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/paper/fig_ed_calibration.html)
*Model estimate against lidar speed on Waymo (**a**), Argoverse 2 (**b**) and both (**c**), with the slope in each speed bin.*

</details>

### Lidar data in the figures
Two figures (validation of the two measures, calibration of the speed model) and the `lidar_*` files in `paper_data/` contain values for individual pedestrians from the Waymo Open Dataset and Argoverse 2. Each pedestrian is reduced to two numbers (lidar speed, and the speed or step frequency estimated from the video); there are no images, positions, times or recording identifiers. The MIT License of the code does not cover these values, and they are for non-commercial use only:

- **Waymo Open Dataset:** This dataset was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at [waymo.com/open/terms](https://waymo.com/open/terms), and your access and use of such work are governed by the terms and conditions therein.
- **Argoverse 2:** derived from the Argoverse 2 Sensor Dataset, © 2021 Argo AI, LLC, and shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Repository structure

```text
analysis.py         the pipeline: crossings, speeds and city averages
mapping.csv         localities, their footage and indicators
default.config      template of the settings (default.secret: of the keys)
utils/              detection, segmentation, speed model and plots
tools/              separate programs: crossing review, samples, calibration
reference_data/     small tables on countries
paper_analysis/     scripts for the numbers and tables of the paper
paper_data/         data behind the figures of the paper
figures/            paper/, pipeline/ and speed_calibration/
docs/               documentation
tests/              tests (uv run --with pytest python -m pytest tests)
```

## Citation

If you use this code or its results, please cite the paper:

> Alam, M. S., Ebel, P., Martens, M. H., & Bazilinskyy, P. (2026). *Walking pace barely changes with city size*. Manuscript in preparation.

```bibtex
@unpublished{alam2026walking,
  author = {Alam, Md Shadab and Ebel, Patrick and Martens, Marieke H. and Bazilinskyy, Pavlo},
  title  = {Walking pace barely changes with city size},
  year   = {2026},
  note   = {Manuscript in preparation. Code: https://github.com/crowd-dataset/crowd-city}
}
```

If you use the footage or the detections, please also cite the CROWD dataset:

> Alam, M. S., Bazilinska, O., & Bazilinskyy, P. (2026). *A Global Dataset of Continuous Urban Dashcam Driving*. arXiv:2604.01044. <https://doi.org/10.48550/arXiv.2604.01044>

```bibtex
@article{alam2026crowd,
  author  = {Alam, Md Shadab and Bazilinska, Olena and Bazilinskyy, Pavlo},
  title   = {A Global Dataset of Continuous Urban Dashcam Driving},
  journal = {arXiv preprint arXiv:2604.01044},
  year    = {2026},
  doi     = {10.48550/arXiv.2604.01044}
}
```

The same information is in [`CITATION.cff`](CITATION.cff); the button "Cite this repository" on GitHub uses it.

## Contributing and contact

Contributions are welcome: open an issue or a pull request. For questions or collaboration, contact Md Shadab Alam (md_shadab_alam@outlook.com) or Pavlo Bazilinskyy (pavlo.bazilinskyy@gmail.com).

## License

The code is released under the [MIT License](LICENSE). The data in `paper_data/` have their own terms, listed in its [README](paper_data/README.md#sources-and-licences); see also [Lidar data in the figures](#lidar-data-in-the-figures).
