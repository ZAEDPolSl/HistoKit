
from pathlib import Path
from .base import BaseCohortPipeline
from ..builder import build_segmenter
from ...slide.slide import Slide



class ArtifactSegmentationPipeline(BaseCohortPipeline):
    stage_name = "artifact_segmentation"
    result_subdir = "artifact_segmentation"
    result_dir_name = "masks"

    def set_tissue_src_from_pipeline(self, tissue_src):
        self.tissue_src = tissue_src

    def output_exists(self, slide_path: Path) -> bool:
        return self.output_path(slide_path).exists()

    def get_tissue_source_algorithm(self) -> str | None:
        tissue_source = getattr(self.config, "tissue_source", None)

        if tissue_source is None:
            return self.tissue_src

        if isinstance(tissue_source, dict):
            return tissue_source.get("dir")

        return getattr(tissue_source, "dir", None)

    def tissue_mask_path(self, slide_path: Path) -> Path | None:
        mask_dir = self.get_tissue_source_algorithm()

        if mask_dir is None:
            return None

        return self.result_path(
            mask_dir=mask_dir,
            slide_path=slide_path
        )

    def load_tissue_mask(self, slide_path: Path) -> dict | None:
        path = self.tissue_mask_path(slide_path)

        if path is None or not path.exists():
            return None

        return self.result_saver().load(path)

    def run_one(self, slide_path: Path) -> dict:
        slide = Slide(slide_path, mag=self.config.mag_l0)
        basename = slide_path.stem

        tissue_mask = self.load_tissue_mask(slide_path)

        segmenter = build_segmenter(
            algorithm=self.config.algorithm,
            config_path=self.config.config_path,
        )

        segmenter = self.attach_output_collector(segmenter)

        result = segmenter.segment(
            slide,
            basename=basename,
            tissue_mask=tissue_mask,
            verbose=False,
            save=False,
        )

        out_path = self.output_path(slide_path)

        self.result_saver().save(
            out_dir=out_path.parent,
            basename=out_path.stem,
            result=result,
        )

        return result