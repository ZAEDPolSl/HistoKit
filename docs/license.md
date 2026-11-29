# License

HistoKit is distributed under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** license.

HistoKit is intended for **non-commercial research and academic use only**. By using, copying, or redistributing HistoKit, users agree to comply with the applicable license terms.

Full license: [License](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## Permitted Uses

Under the CC BY-NC-ND 4.0 license, you may:

- **Use HistoKit for non-commercial research**, including academic studies, digital pathology research, and educational purposes.
- **Use the original, unmodified HistoKit** as a standalone application or as a dependency within a non-commercial research workflow.
- **Integrate HistoKit into research pipelines**, including Python-based analysis pipelines, provided that the original HistoKit software remains unmodified and is clearly identified as a third-party component.
- **Modify HistoKit for private or internal use**, provided that the modified version is not shared or distributed.
- **Share and redistribute the original, unmodified HistoKit**, provided that appropriate attribution, copyright notices, and license information are retained.
- **Publish research results obtained using HistoKit**, including scientific articles, conference papers, theses, and research reports, with appropriate citations to HistoKit and any relevant third-party methods.
- **Use HistoKit in non-commercial educational activities**, including teaching, training, and academic demonstrations.

!!! warning "Disclaimer"

    HistoKit is provided **"AS IS"**, without warranties of any
    kind, express or implied.

    The authors assume no responsibility for errors, software
    failures, implementation issues, data loss, inaccurate results,
    or other problems arising from the use of HistoKit.

    HistoKit is intended for **research purposes only** and is not
    validated or approved for clinical diagnosis or medical
    decision-making.

### Attribution and Citation

When using HistoKit in academic research, please acknowledge the software and cite the publication:

**Merta, J., & Marczyk, M. (2026).** HistoKit: Fast and Accurate Tissue and Artifact Detection and Data Processing for Whole Slide Histopathological Imaging. *Proceedings of BIOSTEC 2026.*

DOI: https://doi.org/10.5220/0000222000004070

Additional citations may be required depending on the HistoKit components used, including tissue segmentation post-processing, GrandQC-based artifact detection, and stain normalization methods.

For complete citation instructions, see the **Citations** section of the documentation.

## Third-Party Software and Models

HistoKit incorporates or interfaces with third-party libraries, algorithms, and pretrained models that may be distributed under licenses different from the HistoKit license.

!!! warning "Third-Party Licenses"

    **The HistoKit license does not replace or override the
    licenses of third-party components.**

    All third-party components remain subject to their
    respective licenses and terms of use.

### GrandQC

HistoKit provides artifact segmentation module based on the GrandQC.

GrandQC and its pretrained model weights are subject to their own licensing terms and are intended for non-commercial academic use.

Users must comply with the applicable GrandQC license when downloading, using, modifying, or redistributing GrandQC components.

- GrandQC repository: [Repository](https://github.com/cpath-ukk/grandqc) 
- GrandQC license: [License]( https://github.com/cpath-ukk/grandqc?tab=License-1-ov-file) 

The original GrandQC publication must be cited when its model or associated methods are used.

