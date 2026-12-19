# `peem` package

Analysis functions and the widget interface. The analysis modules contain no widget code and can be used from a script or notebook:

```python
from peem import io, rabbitt, static
ds = io.index_data("../data")["19EXPII_SCG_IDEA_KS_PE50_S2_4400V_FoV6-XUV-IR_59-8eV-RABBITT"]
data = rabbitt.RabbittData(ds.load_stack(), filter_size=100)
```

All coordinates are `(x, y)` = (column, row) with the origin at the top left. Time is in fs, k in Å⁻¹, real space in µm.

## Analysis modules

### `io.py`: files and exports
| Name | Purpose |
| --- | --- |
| `index_data(root)` | Finds `root/*.nxs` and `root/*/*.nxs`, returns `{name: Dataset}` |
| `open_dataset(path)` / `Dataset` | Reads axes and metadata only. Gives `kind` (static k-space, static real space, RABBITT), `energy`, `x`, `y`, `k_per_px`, `delay`, `polarisation`; `frame(i)`, `mean_frames(i0, i1)`, `energy_index(e)`, `load_stack()` |
| `load_stack(path)` | Whole stack as an `(n, h, w)` array; gzip frames are inflated in parallel |
| `measurement_row(csv, ds)` | Parameters of the matching row of the measurement list (Γ, M, K, kernel size, start values, correction factor); `{}` if there is none |
| `save_tif`, `save_columns` | float32 ImageJ TIFF; text table from equally long columns |

### `rabbitt.py`: time-resolved analysis
| Name | Purpose |
| --- | --- |
| `high_symmetry_points(Γ, M, K)` | The six M and K points by 60° rotations |
| `time_polynomial`, `time_stepped` | Time axes t(x) = c0 + c1·x + c2·x² and the stepped delay stage model |
| `fov_normalise`, `straighten` | Division by the FOV intensity and by a weighted 2nd order polynomial, with error propagation |
| `fit_fixed_time(t, y, err)` | Fits y₀ + A₀·sin(ωt + φ) for a known time axis. Linear least squares, many series at once; same result as `curve_fit` with `absolute_sigma=True` |
| `fit_time(...)`, `TimeFit`, `guess_c1` | Fit with free time coefficients (polynomial or stepped model) and a grid search for the start value |
| `RabbittData` | Stack with background, FOV mask and elliptical kernel. `trace(x, y)` gives all processing stages of a pixel, `average_trace(points)` the mean of several pixels, `filtered(i)` a convolved frame, `phase_maps(t, frames, cf, step)` fits all pixels |
| `circular_mean`, `relative_phases` | Phase statistics of the M or K points |
| `circle_points`, `line_points` | Pixel lists for the path analysis |

Choices that matter for the results: `notebook_fov_error=True` squares the error stack twice in the FOV error, as the notebook does (set to `False` for the corrected error); pixel traces equal the convolution of the whole frame, so single-pixel work needs no full convolution.

### `static.py`: static analysis
| Name | Purpose |
| --- | --- |
| `subtract_background` | Mean of the top-left corner |
| `optical_center`, `fov_radius` | Intensity-weighted centre; field-of-view radius from the smoothed radial mean |
| `symmetrise`, `process_slice` | n-fold rotational average; the full chain background, rotation, symmetrisation, FOV mask (returns a `Processed` with image, centre, radius) |
| `gamma_m_k`, `segment`, `box_average`, `line_cut` | Γ–M and Γ–K endpoints, points along a line and box-averaged cuts (`swap_xy` reproduces the notebook's transposed sampling) |
| `disc_spectrum`, `profile` | Intensity inside a disc versus frame; profile along a line |

### `theory.py`: calculations
`load_bands`/`write_bands` (wannier90 bands), `load_avoided_crossing`, `coupling_vs_k`, `gaussian_weighted_average`, `load_integrated_coupling`, `load_matrix_elements`, `pad_files`, `load_pad`. These read the file layouts used in `static_data_analysis.ipynb`.

## Interface modules
| File | Content |
| --- | --- |
| `app.py` | `make_app()` builds the top-level tabs and the shared context |
| `ui_static.py`, `ui_rabbitt.py`, `ui_theory.py` | One class per main tab (`StaticTab`, `RabbittTab`, `TheoryTab`) |
| `ui_common.py` | Shared helpers: `Context`, `Status` (progress bar, errors), `Figure` (matplotlib canvas with click handling), image and axes helpers |

The usage of the interface is described in [../README.md](../README.md).
