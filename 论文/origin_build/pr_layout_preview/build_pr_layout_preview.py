"""Build an editable Origin preview for the paper's 3x6 PR-curve layout.

This file intentionally uses repeated panel data and a synthetic CMRCP curve.
The generated figure is a layout preview only and must not be submitted until
all 18 worksheets have been replaced with real evaluation results.
"""

from __future__ import annotations

from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import originpro as op


HERE = Path(__file__).resolve().parent
OPJU_PATH = HERE / "PR_Curves_3x6_LAYOUT_PREVIEW.opju"
PDF_PATH = HERE / "PR_Curves_3x6_LAYOUT_PREVIEW.pdf"
PNG_PATH = HERE / "PR_Curves_3x6_LAYOUT_PREVIEW.png"
REPORT_PATH = HERE / "build_report.json"


RECALL = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
BASELINES = {
    "DCHMT": [0.9216, 0.8899, 0.8695, 0.8626, 0.8478, 0.8234, 0.7913, 0.7510, 0.6884, 0.4933],
    "DSPH": [0.9298, 0.9090, 0.8865, 0.8616, 0.8349, 0.8047, 0.7678, 0.7239, 0.6717, 0.4928],
    "DNPH": [0.9045, 0.8661, 0.8353, 0.8075, 0.7783, 0.7449, 0.7085, 0.6668, 0.6241, 0.4929],
    "DScPH": [0.9363, 0.9157, 0.8993, 0.8826, 0.8691, 0.8507, 0.8228, 0.7796, 0.7292, 0.4929],
    "DUaPH": [0.9243, 0.9050, 0.8903, 0.8778, 0.8633, 0.8437, 0.8123, 0.7643, 0.7101, 0.4929],
}

# Only for judging the visual effect. This is not an experimental result.
CMRCP_PLACEHOLDER = np.minimum(np.asarray(BASELINES["DScPH"]) + 0.006, 1.0)

METHODS = ["DCHMT", "DSPH", "DNPH", "DScPH", "DUaPH", "CMRCP"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
SYMBOLS = [1, 2, 3, 4, 5, 8]
LINE_STYLES = [0, 1, 2, 3, 4, 0]

DATASETS = [
    ("MIR", "MIRFlickr-25K"),
    ("NUS", "NUS-WIDE"),
    ("COCO", "MS COCO"),
]
DIRECTIONS = [("I2T", "I-to-T"), ("T2I", "T-to-I")]
BITS = [16, 32, 64]


def make_frame() -> pd.DataFrame:
    """Return the repeated placeholder table used by every preview panel."""
    frame = pd.DataFrame({"Recall": RECALL})
    for method, values in BASELINES.items():
        frame[method] = values
    frame["CMRCP"] = CMRCP_PLACEHOLDER
    return frame


def add_page_label(layer, name: str, text: str, x: float, y: float, size: int = 10,
                   bold: bool = False, color: str = "#111111", angle: int = 0) -> None:
    """Add a label to the full-page overlay layer using page percentages."""
    safe_text = text.replace(";", ",")
    layer.lt_exec(
        f'label -p {x:g} {y:g} -j 1 -n {name} {safe_text}; '
        f'{name}.font=font(Arial); {name}.fsize={size}; '
        f'{name}.bold={1 if bold else 0}; {name}.color=color("{color}"); '
        f'{name}.background=0; {name}.border=0;'
    )
    if angle:
        layer.lt_exec(f"{name}.rotate={angle};")


def export_embedded_pdf(graph, path: Path) -> bool:
    """Export a vector PDF with embedded TrueType fonts through expGraph."""
    op.set_lt_var("@EMRD", 0)
    graph.lt_exec(
        'expgraph -sw type:=pdf '
        f'filename:="{path.name}" path:="{path.parent}" overwrite:=replace '
        'tr2.PDF.Fonts.Embed:=1 tr2.PDF.Fonts.TrueType:=1 '
        'tr2.PDF.Fonts.FontSubstitution:=0;'
    )
    return path.is_file() and path.stat().st_size > 0


def style_layer(layer, row: int, col: int, left: float, top: float,
                width: float, height: float) -> None:
    """Apply AAAI-oriented geometry, fonts, axes, and light grids."""
    # All panels share scales. Showing every tick label would make compliant
    # 9--10 pt text collide at AAAI's two-column width.
    show_x_labels = 1 if row == 2 and col in (0, 3) else 0
    show_y_labels = 1 if col == 0 else 0
    layer.lt_exec(
        "layer.unit=1; "
        f"layer.left={left:g}; layer.top={top:g}; "
        f"layer.width={width:g}; layer.height={height:g}; "
        "layer.fixed=1; layer.border=0; layer.color=color(white); "
        "layer.tickstyle=1; layer.tickW=0.8; "
        "layer.x.from=0; layer.x.to=1; layer.x.inc=0.2; "
        "layer.y.from=0.45; layer.y.to=0.96; layer.y.inc=0.1; "
        f"layer.x.showlabel={show_x_labels}; layer.y.showlabel={show_y_labels}; "
        "layer.x.label.font=font(Arial); layer.y.label.font=font(Arial); "
        "layer.x.label.pt=10; layer.y.label.pt=10; "
        "layer.x.label.decPlaces=1; layer.y.label.decPlaces=1; "
        "layer.x.thickness=0.8; layer.y.thickness=0.8; "
        "layer.x.grid.show=1; layer.y.grid.show=1; "
        'layer.x.grid.majorColor=color("#E3E3E3"); '
        'layer.y.grid.majorColor=color("#E3E3E3"); '
        "layer.x.grid.majorWidth=0.5; layer.y.grid.majorWidth=0.5; "
        "layer.x.grid.majorType=1; layer.y.grid.majorType=1; "
        "layer.x2.show=0; layer.y2.show=0; "
        'label -xb ""; label -yl "";'
    )


def build() -> dict:
    HERE.mkdir(parents=True, exist_ok=True)
    frame = make_frame()

    # External originpro uses Origin's COM automation. Keep the completed project
    # open for visual inspection and editing, then detach Python from it.
    op.set_show(False)
    op.new(asksave=False)

    first_sheet = op.new_sheet("w", lname="PR Placeholder Data - DO NOT SUBMIT")
    first_sheet.name = "MIR_I2T_16"
    workbook = first_sheet.get_book()
    workbook.name = "PRData"
    workbook.lname = "PR Placeholder Data - DO NOT SUBMIT"

    sheet_map = {}
    panel_specs = []
    for dataset_code, dataset_name in DATASETS:
        for direction_code, direction_name in DIRECTIONS:
            for bit in BITS:
                panel_specs.append(
                    (dataset_code, dataset_name, direction_code, direction_name, bit)
                )

    for index, spec in enumerate(panel_specs):
        dataset_code, dataset_name, direction_code, direction_name, bit = spec
        sheet_name = f"{dataset_code}_{direction_code}_{bit}"
        sheet = first_sheet if index == 0 else workbook.add_sheet(sheet_name, active=False)
        sheet.name = sheet_name
        sheet.lname = f"{dataset_name}, {bit} bits, {direction_name}"
        sheet.from_df(frame, addindex=False)
        sheet.cols_axis("XYYYYYY", c1=0, c2=6, repeat=False)
        sheet.set_labels(list(frame.columns), "L")
        sheet.comments = (
            "LAYOUT PREVIEW ONLY. Panel data are repeated. "
            "CMRCP is synthetic DScPH+0.006 and must be replaced before submission."
        )
        sheet_map[(dataset_code, direction_code, bit)] = sheet

    graph = op.new_graph(lname="PR Curves 3x6 - LAYOUT PREVIEW", template="Origin")
    graph.name = "PR_3x6_Preview"
    graph.activate()
    graph.lt_exec(
        "page.updatetoprinter=0; page.kar=0; page.resx=600; page.resy=600; "
        "page.width=4140; page.height=3300; page.nodark=1; page.revcolor=0; "
        "page.aa=1; page.speedmode=0;"
    )

    layers = [graph[0]]
    for _ in range(17):
        layers.append(graph.add_layer(0))

    # Geometry in percent of the page. A larger gap separates I-to-T and T-to-I.
    page_left = 6.8
    page_right = 1.5
    regular_gap = 1.2
    direction_gap = 3.0
    total_width = 100 - page_left - page_right
    panel_width = (total_width - 4 * regular_gap - direction_gap) / 6
    lefts = []
    cursor = page_left
    for col in range(6):
        lefts.append(cursor)
        cursor += panel_width
        if col < 5:
            cursor += direction_gap if col == 2 else regular_gap

    row_tops = [14.5, 38.5, 62.5]
    panel_height = 18.5

    # panel_specs is dataset-major, but within each dataset it already follows
    # I2T-16/32/64 then T2I-16/32/64, matching the requested sketch.
    for panel_index, layer in enumerate(layers):
        row = panel_index // 6
        col = panel_index % 6
        dataset_code, _, direction_code, _, bit = panel_specs[panel_index]
        sheet = sheet_map[(dataset_code, direction_code, bit)]

        style_layer(
            layer,
            row=row,
            col=col,
            left=lefts[col],
            top=row_tops[row],
            width=panel_width,
            height=panel_height,
        )

        for method_index, method in enumerate(METHODS):
            plot = layer.add_plot(sheet, coly=method_index + 1, colx=0, type="y")
            if plot is None:
                raise RuntimeError(f"Could not add {method} to panel {panel_index + 1}")
            plot.color = COLORS[method_index]
            plot.symbol_kind = SYMBOLS[method_index]
            plot.symbol_interior = 1 if method_index in (0, 2, 5) else 2
            plot.symbol_size = 3.5
            width = 1.5 if method == "CMRCP" else 1.15
            plot.set_cmd(f"-w {width}", f"-d {LINE_STYLES[method_index]}")

        # Remove automatically created per-panel legends; one shared legend is added later.
        legend = layer.label("Legend")
        if legend is not None:
            legend.remove()

    # A transparent full-page overlay carries headings and global axis titles.
    overlay = graph.add_layer(0)
    overlay.lt_exec(
        "layer.unit=1; layer.left=0; layer.top=0; layer.width=100; layer.height=100; "
        "layer.fixed=1; layer.border=0; layer.color=0; layer.showData=0; "
        "layer.x.show=0; layer.y.show=0; layer.x2.show=0; layer.y2.show=0;"
    )

    add_page_label(
        overlay,
        "PreviewWarning",
        "LAYOUT PREVIEW - repeated panel data; CMRCP is synthetic",
        50,
        1.2,
        size=9,
        bold=True,
        color="#B2182B",
    )
    add_page_label(overlay, "GroupI2T", "I-to-T", 29.0, 5.0, size=10, bold=True)
    add_page_label(overlay, "GroupT2I", "T-to-I", 77.0, 5.0, size=10, bold=True)

    for col, bit in enumerate([16, 32, 64, 16, 32, 64]):
        center = lefts[col] + panel_width / 2
        add_page_label(overlay, f"Bit{col + 1}", f"{bit} bits", center, 8.2, size=10)

    for row, (_, dataset_name) in enumerate(DATASETS):
        add_page_label(
            overlay,
            f"Dataset{row + 1}",
            dataset_name,
            50,
            row_tops[row] - 2.7,
            size=10,
            bold=True,
        )

    # Keep the vertical title in the slim outer margin so it does not collide
    # with the first column's 10 pt y-axis tick labels.
    add_page_label(overlay, "GlobalY", "Precision", 0.0, 49.0, size=9, bold=False, angle=90)
    add_page_label(overlay, "GlobalX", "Recall", 50, 84.5, size=10, bold=False)
    add_page_label(
        overlay,
        "BottomWarning",
        "Placeholder only - replace all panel data with real evaluations before submission",
        50,
        97.0,
        size=9,
        color="#B2182B",
    )

    # Build one shared legend from the first panel's six plots.
    first_layer = layers[0]
    first_layer.activate()
    legend_text = (
        r"\l(1) DCHMT   \l(2) DSPH   \l(3) DNPH   "
        r"\l(4) DScPH   \l(5) DUaPH   \l(6) CMRCP*"
    )
    first_layer.lt_exec(
        f"label -j 0 -n Legend {legend_text}; "
        "Legend.attach=1; Legend.left=500; Legend.top=2920; "
        "Legend.font=font(Arial); Legend.fsize=10; Legend.bold=0; "
        "Legend.background=0; Legend.border=0;"
    )

    graph.activate()
    graph.lt_exec("doc -uw;")
    exported_pdf = export_embedded_pdf(graph, PDF_PATH)
    exported_png = graph.save_fig(str(PNG_PATH), type="png", replace=True, width=2600)
    # Save after export as well, because some Origin export settings are stored
    # in the project and should remain reproducible when the OPJU is reopened.
    saved = bool(op.save(str(OPJU_PATH)))

    report = {
        "status": "ok" if saved and exported_pdf and exported_png else "partial",
        "project": str(OPJU_PATH),
        "pdf": str(PDF_PATH),
        "png": str(PNG_PATH),
        "panels": 18,
        "sheets": [sheet.name for sheet in sheet_map.values()],
        "warning": (
            "All panels repeat one supplied baseline table. CMRCP is synthetic "
            "DScPH+0.006 and must not be submitted."
        ),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    op.set_show(True)
    op.detach()
    return report


if __name__ == "__main__":
    try:
        result = build()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception:
        traceback.print_exc()
        try:
            op.set_show(True)
            op.detach()
        except Exception:
            pass
        raise
