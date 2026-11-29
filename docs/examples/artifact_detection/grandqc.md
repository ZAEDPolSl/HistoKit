# GrandQC-based Artifact Segmentation

[![License](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-blue)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Citation](https://img.shields.io/badge/Citation-Required-red)](https://github.com/cpath-ukk/grandqc#citation)
[![Use](https://img.shields.io/badge/Use-Non--Commercial-yellow)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

HistoKit integrates the artifact segmentation component of [GrandQC](https://github.com/cpath-ukk/grandqc), developed by Weng et al. (2024). It provides pixel-wise detection of common artifacts in H&E-stained whole-slide images (WSIs) using an EfficientNet-B0 encoder and a UNet++ decoder.

!!! warning "Third-party license and required citation"

    GrandQC is distributed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://github.com/cpath-ukk/grandqc/blob/main/LICENSE). Its use is restricted to the permitted academic and non-commercial purposes. The HistoKit license does not override these restrictions.

    If you use GrandQC or its benchmark in your research, cite:

    Weng, Z. et al. GrandQC: A comprehensive solution to quality control problem in digital pathology. *Nature Communications* **15**, 10685 (2024). [https://doi.org/10.1038/s41467-024-54769-y](https://doi.org/10.1038/s41467-024-54769-y).

    See the [official citation instructions](https://github.com/cpath-ukk/grandqc#citation) and original license before use or redistribution.

## Tutorial

[![Open Example](https://img.shields.io/badge/Open-Example-blue?logo=jupyter&logoColor=white)](https://github.com/ZAEDPolSl/HistoKit/blob/main/Examples/Example03_ArtifactSegmentation.ipynb)

## Overview

The original GrandQC framework consists of two modules: tissue-background segmentation and multi-class artifact segmentation. In HistoKit, tissue segmentation can instead be performed using GaMRed-based segmentation, including removal of low-chroma components and marker traces. GrandQC is then applied to the selected regions. If no tissue mask is supplied, the entire slide is processed.

In the original implementation, no overlap between patches was used. HistoKit makes it possible to use overlapping patches and reduce artifacts at patch boundaries. We presented the results in our benchmark paper, where we compared available artifact segmentation methods. This modification resulted in better segmentation performance compared with the original version of GrandQC. See our preprint for details.


> Merta, J., Mendelsohn, D., Schoser, B., Polanska, J., & Marczyk, M. (2026).
> **Benchmarking and Improvement of Artifact Segmentation Methods
> in H&E-Stained Whole Slide Imaging.**
> *arXiv preprint arXiv:2610.24037.*

[:material-file-document-outline: Read the preprint](https://arxiv.org/abs/2610.24037) |
[:material-file-pdf-box: Download PDF](https://arxiv.org/pdf/2610.24037)

??? quote "BibTeX citation"

    ```bibtex
    @misc{Merta2026ArtifactSegmentation,
      author        = {Merta, Julia and Mendelsohn, Daniel and Schoser, Benedikt and Polanska, Joanna and Marczyk, Michal},
      title         = {Benchmarking and Improvement of Artifact Segmentation Methods in {H\&E}-Stained Whole Slide Imaging},
      year          = {2026},
      eprint        = {2610.24037},
      archivePrefix = {arXiv},
      primaryClass  = {eess.IV},
      doi           = {10.48550/arXiv.2610.24037},
      url           = {https://arxiv.org/abs/2610.24037}
    }
    ```
## :material-download: Model checkpoints

Download the pretrained artifact models from the [official Zenodo record](https://zenodo.org/records/14041538) (DOI: [10.5281/zenodo.14041538](https://doi.org/10.5281/zenodo.14041538)).

| Checkpoint | Resolution (µm/px) | Approximate magnification |
| :--- | ---: | ---: |
| `GrandQC_MPP2.pth` | 2.0 | 5× |
| `GrandQC_MPP15.pth` | 1.5 | ~7× |
| `GrandQC_MPP1.pth` | 1.0 | 10× |

Higher-resolution inference generally requires more computation. 

```text
models/
└── GrandQC_MPP1.pth
```

Set `model_path` to the downloaded file. 

## :material-cog-outline: Configuration

```yaml title="config/grandqc.yaml" linenums="1"
# Output
saver: hdf5
out_dir: ./outputs/
save_mag: 10.0

# Model
model_path: ./models/GrandQC_MPP1.pth
grandqc_mpp: 1.0

# Inference
device: cuda:0
batch_size: 8
num_workers: 2

# Magnification
segmentation_mag: 10.0
vis_mag: 2.5

# Patches
patch_size_model: 512
patch_size: 512
overlap: 0.75
grid_offset: 0.5
pad_value: 255

# Blending
blending_mode: constant
blending_sigma: 0

# Network preprocessing
encoder: timm-efficientnet-b0
encoder_weights: imagenet
classes: 8

# Outputs
save_confidence_maps: true
save_raw_mask: true

# Visualizations
collectors:
  - name: ArtifactOverlayCollector
```

### Model and inference parameters

<div class="parameter-table" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model_path` | `str / Path / None` | `None` | Path to the pretrained model. |
| `device` | `str` | `cuda:0` | PyTorch inference device. |
| `batch_size` | `int` | `16` | Number of patches in batch. |
| `num_workers` | `int` | `4` | DataLoader worker count. |
| `encoder` | `str` | `timm-efficientnet-b0` | Encoder identifier (constant) |
| `encoder_weights` | `str` | `imagenet` | Encoder weights (constant) |
| `classes` | `int` | `8` | Number of model output channels (constant). |

</div>

### Magnification and patch parameters

<div class="parameter-table" markdown>

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `grandqc_mpp` | `float` | `1.0` | Model resolution metadata (µm/px). |
| `segmentation_mag` | `float` | `10.0` | Magnification at which regions are read and segmented. |
| `vis_mag` | `float` | `1.0` | Magnification of whole-slide visualizations. |
| `patch_size_model` | `int` | `512` | Model patch size (constant) |
| `patch_size` | `int` | `512` | Patch size (constant). |
| `overlap` | `float` | `0.75` | Patch overlap. |
| `grid_offset` | `float` | `0.5` | Offset parameter forwarded to the grid extractor. |
| `pad_value` | `int` | `255` | Padding intensity (constant). |
| `blending_mode` | `str` | `gaussian` | Patch aggregation mode: `constant` or `gaussian`. |
| `blending_sigma` | `float / None` | `None` | Gaussian parameter passed as `sigma_factor` to calculate blending weights. |

</div>

### Output parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `saver` | `str` | Inherited | Output saving backend. |
| `out_dir` | `str / Path` | Inherited | Output directory. |
| `save_mag` | `float` | Inherited | Magnification of stored masks. |
| `save_raw_mask` | `bool` | `True` | Retain per-class aggregated score maps. |
| `save_confidence_maps` | `bool` | `True` | Save confidence maps or not. |
| `collectors` | `list` | `ArtifactOverlayCollector` | Visualization collectors. |
| `colors` | `dict` | See class table | Mapping of class names to IDs and RGB colors. |

## :material-grid: Inference in HistoKit

1. Read each tissue region at the segmentation magnification, or process the whole slide if no tissue mask is provided.
2. Extract overlapping patches, pad where necessary, and apply encoder-specific preprocessing.
3. Run the pretrained model in batches.
4. Crop predictions and blending weights to valid image coordinates, including the bottom and right boundaries.
5. Aggregate overlapping predictions and normalize by accumulated weights.
6. Update channel zero using the background indicator and select the class with the highest aggregated score.
7. Scale masks to the output magnification, save results, and optionally generate visualizations.

### Patch overlap and blending

With a patch size of 512 pixels and overlap of 0.75, the nominal stride is 128 pixels. Overlapping inference reduces reliance on predictions at individual patch boundaries, at the cost of increased computation.

For pixel $x$ and class $c$, the aggregated score is:

$$
S_c(x)=\frac{\sum_{i\in I(x)}w_i(x)s_{i,c}(x)}{\sum_{i\in I(x)}w_i(x)}
$$

where $I(x)$ denotes patches covering the pixel, $s_{i,c}(x)$ is the model score, and $w_i(x)$ is the blending weight. Uncovered pixels receive zero aggregated scores before background-channel processing.

- **Constant:** uniform weights, giving an arithmetic mean of overlapping predictions.
- **Gaussian:** spatially varying weights that favor predictions near patch centers.

```yaml title="Constant blending"
overlap: 0.75
blending_mode: constant
blending_sigma: 0
```

```yaml title="Gaussian blending"
overlap: 0.75
blending_mode: gaussian
blending_sigma: null
```

The recommended mode is `overlap: 0.75` and `blending_mode: constant`.

## :material-palette-outline: Artifact classes

GrandQC performs pixel-wise classification of tissue and artifacts. 


<div class="grid cards artifact-grid" markdown>

-   ![Artifact-free tissue](../../assets/images/norm.png)

    <span class="artifact-swatch" style="--artifact-color: #808080"></span>
    **Artifact-free tissue**

    ---

    **Class ID:** `1`

    **RGB:** `(128, 128, 128)`

-   ![Tissue folds](../../assets/images/fold.png)

    <span class="artifact-swatch" style="--artifact-color: #FF6347"></span>
    **Tissue folds**

    ---

    **Class ID:** `2`

    **RGB:** `(255, 99, 71)`

-   ![Dark spots](../../assets/images/darkspot.png)

    <span class="artifact-swatch" style="--artifact-color: #00FF00"></span>
    **Dark spots and foreign objects**

    ---

    **Class ID:** `3`

    **RGB:** `(0, 255, 0)`

-   ![Pen marks](../../assets/images/pen.png)

    <span class="artifact-swatch" style="--artifact-color: #FF0000"></span>
    **Pen marks**

    ---

    **Class ID:** `4`

    **RGB:** `(255, 0, 0)`

-   ![Air bubbles and edges](../../assets/images/bubble.png)

    <span class="artifact-swatch" style="--artifact-color: #FF00FF"></span>
    **Air bubbles and edges**

    ---

    **Class ID:** `5`

    **RGB:** `(255, 0, 255)`

-   ![Out-of-focus](../../assets/images/oof.png)

    <span class="artifact-swatch" style="--artifact-color: #4B0082"></span>
    **Out-of-focus**

    ---

    **Class ID:** `6`

    **RGB:** `(75, 0, 130)`

</div>

!!! note "Background class"

    Background regions are visualized in black
    (`RGB: 0, 0, 0`).

## Outputs and visualizations

Results include label masks (`mask`), bounding boxes (`bbox`), optional per-class score maps (`raw_mask`), magnification metadata, configuration and processing time.

`ArtifactOverlayCollector` generates a whole-slide overlay by merging masks at `vis_mag`.

## References and acknowledgements

!!! danger "Citation required"
    If you use GrandQC through HistoKit in your research, please cite
    both the original GrandQC publication and the pretrained model
    checkpoints listed below.

We gratefully acknowledge Zhilong Weng, Yuri Tolkach, and all GrandQC
contributors for developing the original framework and making the
pretrained models available for academic and non-commercial use.
HistoKit uses their artifact segmentation model with a modified
patch-based inference and aggregation pipeline.

### Original GrandQC publication

> Weng, Z. et al. (2024).
> **GrandQC: A comprehensive solution to quality control problem
> in digital pathology.**
> *Nature Communications*, 15, 10685.

[:material-file-document-outline: Read the publication](https://doi.org/10.1038/s41467-024-54769-y) |
[:fontawesome-brands-github: Original repository](https://github.com/cpath-ukk/grandqc)

??? quote "BibTeX citation"

    ```bibtex
    @article{Weng2024GrandQC,
      author  = {Weng, Zhilong and others},
      title   = {GrandQC: A comprehensive solution to quality control problem in digital pathology},
      journal = {Nature Communications},
      volume  = {15},
      pages   = {10685},
      year    = {2024},
      doi     = {10.1038/s41467-024-54769-y},
      url     = {https://doi.org/10.1038/s41467-024-54769-y}
    }
    ```

### Pretrained model checkpoints

> Tolkach, Y., & Weng, Z. (2024).
> **Model checkpoints for GrandQC tool.**
> *Zenodo*.

[:material-database-outline: Zenodo record](https://doi.org/10.5281/zenodo.14041538) |
[:material-download: Model checkpoints](https://zenodo.org/records/14041538)

??? quote "BibTeX citation"

    ```bibtex
    @misc{Tolkach2024GrandQCCheckpoints,
      author    = {Tolkach, Yuri and Weng, Zhilong},
      title     = {Model checkpoints for GrandQC tool},
      year      = {2024},
      publisher = {Zenodo},
      doi       = {10.5281/zenodo.14041538},
      url       = {https://doi.org/10.5281/zenodo.14041538}
    }
    ```

### Source code and licensing

[:fontawesome-brands-github: Official GrandQC repository](https://github.com/cpath-ukk/grandqc) |
[:material-license: Original license](https://github.com/cpath-ukk/grandqc/blob/main/LICENSE)

!!! warning "Non-commercial use only"
    The integration of GrandQC into HistoKit does not modify or
    supersede the original GrandQC licensing terms. Users are
    responsible for complying with the original license and the
    applicable restrictions on pretrained model weights.
