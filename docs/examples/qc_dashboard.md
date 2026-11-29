# Cohort Quality Dashboard

The HistoKit Cohort Quality Dashboard is an interactive Streamlit application for exploring whole-slide image (WSI) quality control results. It supports cohort-level analysis, visual inspection of individual slides, and selection of slides for downstream histopathological image analysis.

The dashboard uses previously computed artifact statistics, slide thumbnails, and artifact masks. It does not perform tissue or artifact segmentation itself.

## :material-youtube: Video tutorial

[![HistoKit Dashboard video tutorial](https://img.youtube.com/vi/flFd8zMKkUo/hqdefault.jpg)](https://www.youtube.com/watch?v=flFd8zMKkUo)

[:material-play-circle: Watch the video tutorial](https://www.youtube.com/watch?v=flFd8zMKkUo){ .md-button }

## :material-console: Getting started

### Installation

Install the dashboard dependencies in your HistoKit Python environment:

```bash
pip install --upgrade streamlit pandas plotly pillow
```

### Input data

Prepare the slide-level statistics CSV and, optionally, directories containing slide thumbnails and rendered artifact masks.

```text
outputs/
├── slide_stats.csv
├── thumbnails/
│   ├── slide_001.png
│   └── slide_002.png
└── artifact_masks/
    ├── slide_001.png
    └── slide_002.png
```

### Launching the dashboard

From the directory containing the dashboard script, run:

```bash
streamlit run dashboard.py -- --csv ./outputs/slide_stats.csv --thumbnails ./outputs/thumbnails --masks ./outputs/artifact_masks
```

Open the local URL printed by Streamlit, typically [http://localhost:8501](http://localhost:8501).

!!! note "Script location"

    `dashboard.py` is an example script filename. Replace it with the actual path to the dashboard script in your HistoKit installation. The `--` separator passes the following arguments to the application rather than to Streamlit.

<div class="parameter-table" markdown>

| Argument | Type | Description |
| :--- | :--- | :--- |
| `--csv` | Path | Path to the slide-level statistics CSV. |
| `--thumbnails` | Path | Directory containing slide thumbnail images. |
| `--masks` | Path | Directory containing rendered artifact mask images. |

</div>

!!! warning "Local paths"

    The current script contains machine-specific default paths and a hard-coded logo path. Provide your own input paths and update the sidebar logo path (or remove the logo call) before running it on another machine.

## :material-table: CSV format

Each row represents one slide. At least one of `filepath` or `basename` must be present. If both are present, `filepath` takes precedence. The filename stem is used as the slide identifier.

<div class="parameter-table" markdown>

| Column | Description |
| :--- | :--- |
| `filepath` | Original WSI path. |
| `basename` | Alternative slide identifier. |
| `artifact_pct` | Total artifact percentage among non-background pixels; required for threshold-based filtering. |
| `artifact_free_pct` | Artifact-free percentage; calculated as `100 - artifact_pct` if absent. |
| `non_background_pixels` | Number of non-background pixels. |
| `artifact_pixels` | Number of artifact pixels. |
| `Tissue_Fold_pct` | Tissue fold percentage. |
| `Dark_Spot_Foreign_Object_pct` | Dark spot and foreign object percentage. |
| `Pen_pct` | Pen mark percentage. |
| `Edge_Air_Bubble_pct` | Edge and air bubble percentage. |
| `Out_of_Focus_pct` | Out-of-focus percentage. |

</div>

Example CSV (illustrative data):

```csv
basename,artifact_pct,artifact_free_pct,Tissue_Fold_pct,Dark_Spot_Foreign_Object_pct,Pen_pct,Edge_Air_Bubble_pct,Out_of_Focus_pct
slide_001,8,92,2,1,1,1,3
slide_002,15,85,4,2,1,3,5
```

Percentages are expressed on a 0–100 scale, not as fractions. The dashboard expects artifact percentages to be computed relative to non-background pixels. Additional CSV columns are preserved in the exported data.

### Image matching

The dashboard recursively indexes PNG, JPG, JPEG, and WebP files. Image names are matched case-insensitively against the slide identifier, either by exact stem or by a stem beginning with the identifier followed by `_` or `-`.

For example, `slide_001.png` and `slide_001_overlay.png` can both match `slide_001`. Missing images are reported in the interface without preventing statistical analysis. Use unique slide identifiers and unambiguous image filenames.

## :material-view-dashboard: Dashboard interface

### Cohort Overview

Displays the number of slides, mean artifact-free tissue percentage, mean artifact percentage, box plots of available artifact classes, and a histogram of total artifact burden.

!!! note "Cohort averages"

    Mean percentages are unweighted across slides. Each slide contributes equally, regardless of its tissue area.

### Artifact Trends

Displays interactive line plots of artifact percentages in CSV row order. Users can select visible artifact classes, adjust the artifact threshold, inspect retained and excluded slide counts, and preview a selected slide with its artifact composition.

### Slide Explorer

Displays the selected slide thumbnail and artifact mask side by side, artifact-free and total artifact percentages, a horizontal bar chart of available artifact classes, and an expandable metadata table.

### Download CSV

Filters slides by maximum total artifact percentage and by a case-insensitive slide name search. The filtered table can be exported as `histokit_filtered_stats.csv`. The original CSV is not modified.

## :material-filter-outline: Quality-based cohort selection

The default artifact threshold is 10%. The threshold sliders in Artifact Trends and Download CSV are synchronized.

A slide is excluded when its total artifact percentage exceeds the selected threshold. Slides exactly at the threshold are retained. Slides with missing total artifact percentages are neither counted as retained nor excluded in the trends summary and are omitted by the threshold filter in the export tab.

!!! tip "Selecting a threshold"

    The default 10% threshold is an interactive starting point, not a validated universal quality criterion. Select a threshold appropriate to the downstream task and inspect representative slides before excluding them.

## :material-palette-outline: Artifact colors

<div class="artifact-legend" markdown>

<span style="--artifact-color: #FF6347">Tissue Fold</span>
<span style="--artifact-color: #00FF00">Dark Spot / Foreign Object</span>
<span style="--artifact-color: #FF0000">Pen</span>
<span style="--artifact-color: #FF00FF">Edge / Air Bubble</span>
<span style="--artifact-color: #4B0082">Out of Focus</span>
<span style="--artifact-color: #03DBFC">Total artifacts</span>

</div>

The individual artifact colors follow the HistoKit GrandQC visualization palette. Cyan is used for the aggregate artifact percentage in dashboard charts, not as an additional segmentation class.

## :material-format-quote-close: Citation

If you use the HistoKit Cohort Quality Dashboard in your research, please cite the following conference contribution:

> Merta J, Pietrus M, Gawron I, Marczyk M. 2026. Pre-processing whole-slide histopathology images with HistoKit for endometrial cancer grade classification. In: XXX Gliwice Scientific Meetings, Gliwice, November 19–20, 2026 [Internet]. Gliwice; pp. 117–117.

[:material-file-pdf-box: Conference proceedings (p. 117)](https://gsn.io.gliwice.pl/materials/GSM_2026.pdf)

```bibtex
@inproceedings{merta2026preprocessing,
  author    = {Merta, J. and Pietrus, M. and Gawron, I. and Marczyk, M.},
  title     = {Pre-processing whole-slide histopathology images with {HistoKit} for endometrial cancer grade classification},
  booktitle = {XXX Gliwice Scientific Meetings},
  year      = {2026},
  address   = {Gliwice, Poland},
  pages     = {117},
  url       = {https://gsn.io.gliwice.pl/materials/GSM_2026.pdf}
}
```

When the underlying quality control results are generated using GrandQC, follow its separate citation and licensing requirements as well.