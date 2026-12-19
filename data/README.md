# Example data

Converted measurement stacks from the NanoESCA endstation at ELI-ALPS in the NeXus format (`.nxs`, HDF5). The corresponding published data are at https://doi.org/10.48436/v573m-dsx73. The GUI in `src/` reads these files directly.

## Folder structure
Each measurement sits in a folder named `<date>_<description>_nxs/` and contains
- `<name>.nxs`: the **complete stack** (all energies or delay steps in one file). This is the file the GUI uses.
- `<name>/`: the converted **single-frame files** the stack was built from (one `.nxs` per image or averaged image).

| Folder | Type | Frames | Axis | Details |
| --- | --- | --- | --- | --- |
| `20240217_He_I_nxs` | static, k-space | 351 | 4.00–11.00 eV in 0.02 eV steps | He II lamp measurement, 1024 × 1024 px, 0.0043 Å⁻¹ per pixel |
| `20251008_RS_49-HHG_s-pol_nxs` | static, **real space** | 39 | 3.5–11.1 eV in 0.2 eV steps | s-polarised, field of view 108 µm, axes in µm |
| `20251018_RABBITT_XUV-IR_59-8eV_nxs` | RABBITT, k-space | 360 | 59.8 eV, delay −2.70 to 8.27 fs | p-polarised; the delay axis is the nominal drift of the optics (about 10 fs per hour) |

## Contents of a stack file
```
entry/
  data/
    data          (frames, ky, kx)  uint16 counts, gzip, one chunk per frame
    energy        kinetic energy per frame [eV]
    kx, ky        k axes [1/Å]  (real-space stack: spatial0, spatial1 in µm)
    delay         delay per frame [fs]               (2025 RABBITT only)
    delay_step, delay_stage_position, scan_number     (2024 RABBITT only)
    frame         frame number                       (RABBITT)
    k_origin_pixel, k_per_pixel, k_rotation           (k-space)
    field_of_view                                    (real space)
  instrument/     beam, polarisation, analyser and detector settings
  sample/, user/, method, title, experiment_description
  energy_axis_calibration/, raw_metadata/
  additional_data/preview/   8-bit preview of the stack
```
Conventions for k-space stacks: kx decreases along the image columns and ky along the rows, k = 0 at pixel (512, 512). The detector axes are rotated by 8° with respect to the crystal axes; the data themselves are not rotated. The axis attributes name the dimensions (`axes`), so the order is always `(frame, ky, kx)`.

## Reading a file in Python
```python
import h5py
with h5py.File("20251018_RABBITT_XUV-IR_59-8eV_nxs/19EXPII_SCG_IDEA_KS_PE50_S2_4400V_FoV6-XUV-IR_59-8eV-RABBITT.nxs") as f:
    stack = f["entry/data/data"]          # lazy, nothing is read yet
    frame = stack[100]                    # one 1024 x 1024 image
    delay = f["entry/data/delay"][()]     # fs
    kx = f["entry/data/kx"][()]
```
or with the package: `from peem.io import index_data; datasets = index_data("data")`.

## Measurement list
`../2025_ELI_ALPS_List.csv` (main directory) lists acquisition parameters per run: positions of Γ, M and K in pixels, kernel size, start values and bounds for the fits, and the error correction factor. The GUI matches a stack to its row by the date in the folder name and the run number at the start of the file name. Of the example stacks, only run 19 of 18 October 2025 (`19EXPII…`) has a row; for the others the GUI falls back to default positions and says so.
