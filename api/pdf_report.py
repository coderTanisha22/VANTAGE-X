

"""
PDF report generation for VANTAGE-X using ReportLab.

Produces a professional vehicle damage assessment PDF with:
  - Title and metadata
  - Overall assessment table
  - Per-region damage details
  - Annotated image
  - Processing times
  - Footer with timestamp
"""

from __future__ import annotations

import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def generate_pdf(
    report_dict: dict,
    annotated_image_path: str,
    output_path: str,
) -> str:
    """
    Generate a professional PDF damage assessment report.

    Parameters
    ----------
    report_dict : dict
        Structured report from ``utils.report.generate_report``.
    annotated_image_path : str
        Path to the annotated image file.
    output_path : str
        Destination path for the generated PDF.

    Returns
    -------
    str  Path to the generated PDF file.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        spaceAfter=12,
        textColor=colors.HexColor("#1a1a2e"),
    )
    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        fontSize=14,
        spaceBefore=16,
        spaceAfter=8,
        textColor=colors.HexColor("#16213e"),
    )
    body_style = styles["BodyText"]

    elements: list = []

    # --- Title ---
    elements.append(Paragraph("VANTAGE-X Vehicle Damage Assessment Report", title_style))
    elements.append(Spacer(1, 6))

    # --- Metadata ---
    meta = report_dict.get("metadata", {})
    elements.append(Paragraph("Report Metadata", heading_style))

    meta_data = [
        ["Field", "Value"],
        ["Generated At", meta.get("generated_at", "N/A")],
        ["Image Path", meta.get("image_path", "N/A")],
        [
            "Image Dimensions",
            f"{meta.get('image_width', 'N/A')} x {meta.get('image_height', 'N/A')} px",
        ],
    ]
    elements.append(_build_table(meta_data))
    elements.append(Spacer(1, 10))

    # --- Overall Assessment ---
    overall = report_dict.get("overall_assessment", {})
    elements.append(Paragraph("Overall Assessment", heading_style))

    assessment_data = [
        ["Field", "Value"],
        ["Is Damaged", "Yes" if overall.get("is_damaged") else "No"],
        ["Overall Severity", str(overall.get("overall_severity", "N/A")).upper()],
        ["Repair Urgency", str(overall.get("repair_urgency", "N/A"))],
        ["Number of Damage Regions", str(overall.get("num_damage_regions", 0))],
        ["Summary", str(overall.get("summary", ""))],
    ]
    elements.append(_build_table(assessment_data))
    elements.append(Spacer(1, 10))

    # --- Damage Regions ---
    regions = report_dict.get("damage_regions", [])
    if regions:
        elements.append(Paragraph("Detected Damage Regions", heading_style))

        for region in regions:
            region_id = region.get("id", "?")
            dtype = region.get("damage_type", "unknown").title()
            elements.append(
                Paragraph(f"Region {region_id}: {dtype}", heading_style)
            )

            det = region.get("detection", {})
            seg = region.get("segmentation", {})

            region_data = [
                ["Field", "Value"],
                ["Damage Type", region.get("damage_type", "N/A")],
                ["Location", region.get("location", "N/A")],
                ["Severity", region.get("severity", "N/A")],
                ["Description", region.get("description", "N/A")],
                ["Detection Score", str(det.get("score", "N/A"))],
                ["Detection Phrase", det.get("phrase", "N/A")],
                ["Bounding Box", str(det.get("bbox_xyxy", "N/A"))],
                ["Mask Area", f"{seg.get('mask_area_px', 'N/A')} px ({seg.get('mask_area_pct', 'N/A')}%)"],
                ["VLM Confidence", str(region.get("vlm_confidence", "N/A"))],
            ]
            elements.append(_build_table(region_data))
            elements.append(Spacer(1, 8))

    # --- Annotated Image ---
    if Path(annotated_image_path).exists():
        elements.append(Paragraph("Annotated Image", heading_style))
        # Scale image to fit page width (A4 usable width ~ 170mm)
        max_width = 160 * mm
        max_height = 120 * mm
        img = Image(annotated_image_path)
        img_w, img_h = img.imageWidth, img.imageHeight
        scale = min(max_width / img_w, max_height / img_h, 1.0)
        img.drawWidth = img_w * scale
        img.drawHeight = img_h * scale
        elements.append(img)
        elements.append(Spacer(1, 10))

    # --- Processing Times ---
    times = report_dict.get("processing_times", {})
    elements.append(Paragraph("Processing Times", heading_style))

    times_data = [
        ["Stage", "Time (s)"],
        ["Detection", str(times.get("detection_s", "N/A"))],
        ["Segmentation", str(times.get("segmentation_s", "N/A"))],
        ["VLM Analysis", str(times.get("vlm_analysis_s", "N/A"))],
        ["Total", str(times.get("total_s", "N/A"))],
    ]
    elements.append(_build_table(times_data))
    elements.append(Spacer(1, 16))

    # --- Footer ---
    timestamp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    footer_style = ParagraphStyle(
        "Footer",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.grey,
        alignment=1,  # center
    )
    elements.append(
        Paragraph(
            f"Generated by VANTAGE-X on {timestamp}",
            footer_style,
        )
    )

    doc.build(elements)
    return output_path


def _build_table(data: list) -> Table:
    """Build a consistently styled two-column table."""
    col_width = 80 * mm
    table = Table(data, colWidths=[col_width, col_width])
    table.setStyle(
        TableStyle(
            [
                # Header row
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                # Body rows
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f5f5f5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f0f0")]),
                # Grid
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table