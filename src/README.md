# Using the GUI

The application lets you explore and analyse the converted `.nxs` stacks without writing code. The code behind it is in [peem/](peem/README.md).

## Starting it
From this folder:

```console
 >uv run run_peem_app.py     # stand-alone window (voila + pywebview)
```
or open `peem_app.ipynb` and run its cell (needs the `.venv` kernel). In Jupyter the cell starts with `%matplotlib widget`, which switches on clickable, zoomable plots. Without it the app still works but plots are static and clicking is disabled (a warning appears at the top).

On start the app indexes every stack under `../data/` (`data/*.nxs` and `data/*/*.nxs`). Single-frame files in the subfolders are ignored. To use other locations:

```python
from peem.app import make_app
display(make_app(data_dir="/path/to/data", results_dir="/path/to/results",
                 csv_path="/path/to/list.csv", theory_dir="/path/to/PAD_Data"))
```

Everything you save goes to `results/<dataset name>/` in the main directory, never into the data folder. The first time a stack is used it takes a few seconds to read.

## The three main tabs

### Static (energy)
For the energy scans (k-space and real space). Pick the dataset at the top.

**Viewer**
- *Energy:* move the slider or type a value in the *E [eV]* box (it snaps to the nearest measured energy). *average ± eV* averages all frames in that window.
- *Image:* **raw**, or **symmetrised & corrected** (k-space only; uses the settings of the Symmetrise tab).
- *bg corner* subtracts the mean of the top-left corner. *cmap*, *clim %*, *log scale* and *pixel axes* change the display (axes are in Å⁻¹ for k-space, µm for real space).
- *Click:* in **ROI spectrum** mode a click places a disc (radius in the box) and the right plot shows its intensity versus energy. In **line profile** mode two clicks define a line and the right plot shows the profile averaged over the chosen width.
- Buttons save the current image as TIFF and the spectrum or profile as CSV.

**Symmetrise** (k-space only)
- Pipeline: background subtraction, alignment rotation (default 8.3°), n-fold rotational average (default 6), mask outside the field of view. The field of view is found from the smoothed radial intensity: *FOV threshold* is the fraction of the maximum, *radial smoothing* is in px.
- *extra unrotated copy* reproduces what the notebook does for p-pol data (the unrotated image counted twice). Leave it off normally.
- *Process current energy* shows raw and processed side by side with the centre, the FOV circle and the Γ–M (red) and Γ–K (blue) directions.
- *Gallery* takes energies such as `7.6, 15, 6.7-8.1` (a range is averaged), shows raw and processed images in a grid and saves `gallery.png`. *Save TIFF(s)* writes the processed image(s).

**Line cuts** (k-space only)
- Box-averaged intensity along Γ–M and Γ–K from Γ. Set the lengths in Å⁻¹, the Å⁻¹ per pixel (default from the file), the Γ position, the number of points and the box size.
- *normalise:* none, to max, or to area (trapezoid over the point index).
- *swap row/col* reproduces the notebook's full-path cells, which sample the transposed line. Keep it off for correct paths.
- *Pin for comparison* keeps the cuts so you can compute another dataset or energy and overlay them. *Save cuts TXT* writes all shown cuts into one file. Pinned cuts also appear in the Theory tab.

### RABBITT (time)
Work through the five sub-tabs from left to right.

1. **Frames & points.** Choose the dataset, check *kernel diameter*, *FOV radius* and *bg corner*, and press **Load stack**. View raw, summed, background-subtracted, filtered or filtered-error frames. Γ, M (right) and K (top) are filled from `2025_ELI_ALPS_List.csv` when the run is listed; otherwise default positions are used and a warning is shown, so check them. The other five M and K points follow by 60° rotations. With *Click* set to *set Γ / M / K* a click moves the point; *probe pixel* selects a pixel for the other tabs.
2. **Time axis.** Fits the average of the six M points and sets the time of every frame:
   - *fit polynomial* t = c0 + c1·x + c2·x²,
   - *fit stepped delay stage* (tda, tdb; for the 2024 series where the stage is stepped every 6 images),
   - *delay axis stored in the file* (2025 series),
   - *manual c0, c1, c2*.

   *search c1 start value* runs a grid search first, which avoids poor local minima. *error correction factor* scales the errors; if it is 1 and the box is ticked it is replaced by the χ² of this fit, as in the notebook. *frames* limits the frames used for fits. *Save arrays* writes the `.npy` files of the notebook.
3. **Point fit.** Pick M1…M6, K1…K6, Γ, the average of the M or K points, or any pixel. Shows the kernel mean, the FOV-normalised trace and the straightened trace with the fit (φ, A₀, y₀, χ²), optionally also a fit with free time coefficients. *Save trace CSV* exports the data and fit.
4. **Phase maps.** *Compute maps* fits every pixel (the preview mode every 4th pixel takes a few seconds, every pixel somewhat longer). Show φ, its error, χ², A₀ or y₀; restrict χ² (e.g. `0.5, 2.5`), set a color range, blank a value range, or overlay on the raw image. Click the map to see that pixel's trace and fit on the right. Maps are cached in `results/…/*_maps.npz` (*Load saved maps*); *Save map TIFFs* writes ImageJ TIFFs plus a PNG.
5. **M/K analysis.** Phases of the six M or K points with the circular mean and relative phases; export of the M-point data and fit parameters as CSV; φ (or A₀, y₀, χ²) along a line or around a circle of given radius around Γ, with an optional χ² filter and CSV export.

### Theory comparison
At the moment this is simply for testing with no clear direction. It is possible to use the data from the data repository https://doi.org/10.48436/v573m-dsx73 associated with our publication https://doi.org/10.1016/j.carbon.2026.122301. The window needs the folder with the calculations (default `data/PAD_Data`; change it in the box at the top). If the folder is missing, a note is shown. Sub-tabs: *Band structure* (GW and PBE wannier90 bands), *Avoided crossing* (coupling strength versus k from stabilisation data, Gaussian-averaged at chosen energies), *Compare with cuts* (pinned experimental line cuts together with the coupling strengths), *Matrix elements* (kx-ky weight map and TIFF export) and *PBE PADs* (plot and export of calculated PADs on the detector grid). The PAD `.npy` files are Python pickles: only open files you trust.

## Tips
- Errors and tracebacks appear below each tab, not in the notebook output.
- If you change the kernel size or FOV radius, press **Load stack** again.
- The figures use the standard matplotlib toolbar: pan and zoom tools take priority over clicks.
- Full-pixel maps and the first stack read need a few GB of RAM (about 1 GB per stack, more while the maps are computed).

## Other files in this folder
| File | Purpose |
| --- | --- |
| `peem_app.ipynb`, `run_peem_app.py` | GUI launchers |
