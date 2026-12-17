import json
from datetime import datetime, timezone
from pathlib import Path


def generate_report(result):
    """Turn a PipelineResult into a plain dict that can be saved as JSON."""
    regions = []
    for i, d in enumerate(result.damages, start=1):
        regions.append({
            "id": i,
            "damage_type": d.damage_type,
            "location": d.location,
            "severity": d.severity,
            "description": d.description,
            "detection": {
                "phrase": d.damage_type,
                "score": round(d.score, 4),
                "bbox_xyxy": [round(v, 1) for v in d.box],
            },
            "segmentation": {
                "mask_score": round(d.score, 4),
                "mask_area_px": d.mask_area,
                "mask_area_pct": round(d.mask_fraction * 100, 3),
            },
            "vlm_confidence": round(d.vlm_confidence, 3),
        })

    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "image_path": result.image_path,
            "image_width": result.image_width,
            "image_height": result.image_height,
        },
        "overall_assessment": {
            "is_damaged": result.is_damaged,
            "overall_severity": result.overall_severity,
            "repair_urgency": result.repair_urgency,
            "num_damage_regions": len(result.damages),
            "summary": result.summary,
        },
        "damage_regions": regions,
        "processing_times": {
            "detection_s": round(result.detection_time, 3),
            "vlm_analysis_s": round(result.vlm_time, 3),
            "total_s": round(result.detection_time + result.vlm_time, 3),
        },
    }


def text_report(result):
    line = "=" * 60
    thin_line = "-" * 60
    lines = [
        line,
        "  VEHICLE DAMAGE ASSESSMENT REPORT",
        line,
        f"  Image         : {result.image_path}",
        f"  Dimensions    : {result.image_width} x {result.image_height}",
        f"  Damage Regions: {len(result.damages)}",
        f"  Overall Sev.  : {result.overall_severity.upper()}",
        f"  Repair Urgency: {result.repair_urgency}",
        "",
        "  DETECTED DAMAGE REGIONS",
        thin_line,
    ]
    for i, d in enumerate(result.damages, start=1):
        x1, y1, x2, y2 = d.box
        lines += [
            f"  [{i}] Damage Type : {d.damage_type}",
            f"      Location   : {d.location}",
            f"      Severity   : {d.severity}",
            f"      Score      : {d.score:.2f}",
            f"      Mask Area  : {d.mask_area} px ({d.mask_fraction * 100:.2f}% of image)",
            f"      BBox       : ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})",
            f"      Description: {d.description}",
            "",
        ]
    lines += [
        "  OVERALL ASSESSMENT",
        thin_line,
        f"  {result.summary}",
        "",
        "  PROCESSING TIMES",
        thin_line,
        f"  Detection    : {result.detection_time:.2f}s",
        f"  VLM Analysis : {result.vlm_time:.2f}s",
        line,
    ]
    return "\n".join(lines)


def markdown_report(result):
    report = generate_report(result)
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
        "## Overall Assessment",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Is Damaged | {'Yes' if overall['is_damaged'] else 'No'} |",
        f"| Overall Severity | **{overall['overall_severity'].upper()}** |",
        f"| Repair Urgency | {overall['repair_urgency']} |",
        f"| Damage Regions | {overall['num_damage_regions']} |",
        "",
        "## Damage Regions",
        "",
    ]
    for r in report["damage_regions"]:
        lines += [
            f"### Region {r['id']}: {r['damage_type'].title()}",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Location | {r['location']} |",
            f"| Severity | {r['severity']} |",
            f"| VLM Confidence | {r['vlm_confidence']} |",
            f"| Detection Score | {r['detection']['score']} |",
            f"| Bounding Box | {r['detection']['bbox_xyxy']} |",
            f"| Mask Area | {r['segmentation']['mask_area_px']} px ({r['segmentation']['mask_area_pct']}%) |",
            "",
            f"**Description:** {r['description']}",
            "",
        ]
    lines += [
        "## Processing Times",
        "",
        "| Stage | Time |",
        "|---|---|",
        f"| Detection | {times['detection_s']} s |",
        f"| VLM Analysis | {times['vlm_analysis_s']} s |",
        f"| **Total** | **{times['total_s']} s** |",
    ]
    return "\n".join(lines)


def save_report(result, path, fmt="markdown"):
    """Save the report as 'txt', 'json' or 'markdown'."""
    if fmt == "json":
        text = json.dumps(generate_report(result), indent=2)
    elif fmt == "markdown":
        text = markdown_report(result)
    else:
        text = text_report(result)
    Path(path).write_text(text, encoding="utf-8")
