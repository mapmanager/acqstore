"""Run event batch analysis through the public AcqStore API and print dirty flags.

This script does not use CloudScope-App and does not save files. It loads one
hard-coded folder the same way CloudScope-App folder load does
(``load_images=False``, ``load_analysis_csv=False``), runs event batch analysis
on every file for channel 0 / ROI 1, then reports ``AcqImage.is_dirty``.

A second pass reloads the first file and runs the single-file event path
(``get``/``create`` + ``set_detection_params`` + ``run_analysis``) so the dirty
result can be compared with the batch path.
"""

from __future__ import annotations

import threading
from collections import Counter

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.acq_image_list import AcqImageList, PathKind
from acqstore.acq_image.analysis.batch.acq_analysis_batch import AcqAnalysisBatch
from acqstore.acq_image.analysis.batch.event_batch_strategy import EventBatchStrategy
from acqstore.acq_image.analysis.batch.roi_mode import RoiBatchMode
from acqstore.acq_image.analysis.batch.types import BatchFileOutcome
from acqstore.acq_image.analysis.event_analysis.event_analysis import EventAnalysis
from acqstore.acq_image.analysis.model import AnalysisKey, AnalysisRunContext

FOLDER = (
    "/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/"
    "declan-stall-v1-acqstore-20261216-153516"
)
CHANNEL = 0
ROI_ID = 1
FOLDER_DEPTH = 4


def _dirty_summary(acq_images: list[AcqImage]) -> tuple[int, int]:
    dirty = sum(1 for acq in acq_images if acq.is_dirty)
    return dirty, len(acq_images) - dirty


def _print_dirty_details(label: str, acq_images: list[AcqImage]) -> None:
    dirty, clean = _dirty_summary(acq_images)
    print(f"{label}: dirty={dirty} clean={clean} total={len(acq_images)}")
    saved_false = sum(1 for acq in acq_images if acq.get_schema_row()["saved"] is False)
    print(f"{label}: schema saved=False count={saved_false}")


def _run_single_file_event(acq_image: AcqImage, detection_params: dict[str, object]) -> None:
    """Run event analysis with the same create/run calls as a one-file GUI run."""
    key = AnalysisKey(EventAnalysis.analysis_name, CHANNEL, ROI_ID)
    analysis = acq_image.analysis_set.get(key)
    if analysis is None:
        analysis = acq_image.analysis_set.create(
            EventAnalysis.analysis_name,
            channel=CHANNEL,
            roi_id=ROI_ID,
            detection_params=dict(detection_params),
        )
    else:
        analysis.set_detection_params(dict(detection_params))
    acq_image.analysis_set.run_analysis(
        analysis.key,
        context=AnalysisRunContext(),
    )


def main() -> None:
    detection_params = EventAnalysis.get_default_detection_params()
    print(f"folder={FOLDER}")
    print(f"channel={CHANNEL} roi_id={ROI_ID}")
    print(f"detection_params={detection_params}")

    load_result = AcqImageList.load_safe(
        FOLDER,
        kind=PathKind.FOLDER,
        folder_depth=FOLDER_DEPTH,
        load_images=False,
        load_analysis_csv=False,
    )
    acq_list = load_result.acq_image_list
    files = list(acq_list.get_files())
    print(f"loaded={len(files)} warnings={len(load_result.warnings)}")
    _print_dirty_details("after folder load", files)

    strategy = EventBatchStrategy(
        channel=CHANNEL,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=ROI_ID,
        detection_params=detection_params,
    )
    completed = 0

    def _on_file_result(result) -> None:
        nonlocal completed
        completed += 1
        if completed == 1 or completed % 50 == 0 or completed == len(files):
            print(f"batch progress {completed}/{len(files)} last={result.outcome} {result.file_path}")

    results = AcqAnalysisBatch(files, strategy, max_parallel_files=1).run(
        cancel_event=threading.Event(),
        on_file_result=_on_file_result,
    )
    outcomes = Counter(result.outcome for result in results)
    print(f"batch outcomes={dict(outcomes)}")

    ok_files = [
        acq
        for acq, result in zip(files, results, strict=True)
        if result.outcome is BatchFileOutcome.OK
    ]
    not_ok = [
        (acq.file_id, result.outcome, result.message)
        for acq, result in zip(files, results, strict=True)
        if result.outcome is not BatchFileOutcome.OK
    ]
    for file_id, outcome, message in not_ok[:10]:
        print(f"  non-ok: {file_id} {outcome} {message}")

    _print_dirty_details("after event batch", files)
    dirty_ok = sum(1 for acq in ok_files if acq.is_dirty)
    print(f"ok files dirty={dirty_ok}/{len(ok_files)}")
    if ok_files:
        sample = ok_files[0]
        event = sample.analysis_set.get_required(AnalysisKey(EventAnalysis.analysis_name, CHANNEL, ROI_ID))
        print(
            "sample after batch: "
            f"file={sample.file_id} dirty={sample.is_dirty} "
            f"event_dirty={event.is_dirty()} saved={sample.get_schema_row()['saved']}"
        )

    if not files:
        return

    sample_path = files[0].path
    single = AcqImage(sample_path, load_images=False, load_analysis_csv=False)
    print(f"single-file reload dirty={single.is_dirty} path={sample_path}")
    _run_single_file_event(single, detection_params)
    event = single.analysis_set.get_required(AnalysisKey(EventAnalysis.analysis_name, CHANNEL, ROI_ID))
    print(
        "sample after single-file run: "
        f"dirty={single.is_dirty} event_dirty={event.is_dirty()} "
        f"saved={single.get_schema_row()['saved']}"
    )


if __name__ == "__main__":
    main()
