"""
Insurance report generation utilities.

Functions
---------
generate_report(pipeline_result)         → dict
save_report(pipeline_result, path, fmt)  → Path

Supported formats:  'txt', 'json', 'markdown'
"""

from __future__ import annotations

import json
import datetime
from pathlib import Path
from typing import Literal, Union


def generate_report(pipeline_result) -> dict:
    """
    Convert a PipelineResult into a structured dictionary suitable for
    serialisation (JSON, database, API response).

    Parameters
    ----------
    pipeline_result : PipelineResult from DamagePipeline.run()

    Returns
    -------
    dict with keys:
        metadata, overall_assessment, damage_regions, processing_times
    """
    report = {
        "metadata": {
            "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
            "image_path": pipeline_result.image_path,
            "image_width": pipeline_result.image_width,
            "image_height": pipeline_result.image_height,
        },
        "overall_assessment": {
            "is_damaged": pipeline_result.is_damaged,
            "overall_severity": pipeline_result.overall_severity,
            "repair_urgency": pipeline_result.repair_urgency,
            "num_damage_regions": pipeline_result.num_damage_regions,
            "summary": pipeline_result.full_image_summary,
        },
        "damage_regions": [],
        "processing_times": {
            "detection_s": round(pipeline_result.detection_time_s, 3),
            "segmentation_s": round(pipeline_result.segmentation_time_s, 3),
            "vlm_analysis_s": round(pipeline_result.vlm_time_s, 3),
            "total_s": round(
                pipeline_result.detection_time_s
                + pipeline_result.segmentation_time_s
                + pipeline_result.vlm_time_s,
                3,
            ),
        },
    }

    for i, dmg in enumerate(pipeline_result.damage_instances, 1):
        region_entry = {
            "id": i,
            "damage_type": dmg.damage_type,
            "location": dmg.location,
            "severity": dmg.severity,
            "description": dmg.description,
            "detection": {
                "phrase": dmg.detection_phrase,
                "score": round(dmg.detection_score, 4),
                "bbox_xyxy": [round(v, 1) for v in dmg.box],
            },
            "segmentation": {
                "mask_score": round(dmg.mask_score, 4),
                "mask_area_px": dmg.mask_area,
                "mask_area_pct": round(dmg.mask_fraction * 100, 3),
            },
            "vlm_confidence": round(dmg.vlm_confidence, 3),
        }
        report["damage_regions"].append(region_entry)

    return report


def _report_to_markdown(report: dict) -> str:
    """Render the structured report dict as a Markdown document."""
    meta = report["metadata"]
    overall = report["overall_assessment"]
    times = report["processing_times"]

    lines = [
        "# Vehicle Damage Assessment Report",
        "",
        f"**Generated:** {meta['generated_at']}  ",
        f"**Image:** `{meta['image_path']}`  ",
        f"**Dimensions:** {meta['image_width']} × {meta['image_height']} px",
        "",
        "---",
        "",
        "## Overall Assessment",
        "",
        f"| Field | Value |",
        f"|---|---|",
        f"| Is Damaged | {' Yes' if overall['is_damaged'] else ' No'} |",
        f"| Overall Severity | **{overall['overall_severity'].upper()}** |",
        f"| Repair Urgency | {overall['repair_urgency']} |",
        f"| Damage Regions | {overall['num_damage_regions']} |",
        "",
        f"> {overall['summary']}",
        "",
        "---",
        "",
        "## Damage Regions",
        "",
    ]

    for region in report["damage_regions"]:
        lines += [
            f"### Region {region['id']}: {region['damage_type'].title()}",
            "",
            f"| Field | Value |",
            f"|---|---|",
            f"| Location | {region['location']} |",
            f"| Severity | {region['severity']} |",
            f"| VLM Confidence | {region['vlm_confidence']} |",
            f"| Detection Phrase | `{region['detection']['phrase']}` |",
            f"| Detection Score | {region['detection']['score']} |",
            f"| Bounding Box | {region['detection']['bbox_xyxy']} |",
            f"| Mask Area | {region['segmentation']['mask_area_px']} px "
            f"({region['segmentation']['mask_area_pct']}%) |",
            "",
            f"**Description:** {region['description']}",
            "",
        ]

    lines += [
        "---",
        "",
        "## Processing Times",
        "",
        f"| Stage | Time |",
        f"|---|---|",
        f"| Detection | {times['detection_s']} s |",
        f"| Segmentation | {times['segmentation_s']} s |",
        f"| VLM Analysis | {times['vlm_analysis_s']} s |",
        f"| **Total** | **{times['total_s']} s** |",
    ]

    return "\n".join(lines)


def save_report(
    pipeline_result,
    output_path: Union[str, Path],
    fmt: Literal["txt", "json", "markdown"] = "markdown",
) -> Path:
    """
    Save the damage report to a file.

    Parameters
    ----------
    pipeline_result : PipelineResult
    output_path     : destination file path
    fmt             : 'txt' | 'json' | 'markdown'

    Returns
    -------
    Path to the saved file
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    report_dict = generate_report(pipeline_result)

    if fmt == "json":
        text = json.dumps(report_dict, indent=2, ensure_ascii=False)
    elif fmt == "markdown":
        text = _report_to_markdown(report_dict)
    else:  # txt
        text = pipeline_result.to_report()

    out.write_text(text, encoding="utf-8")
    return out
