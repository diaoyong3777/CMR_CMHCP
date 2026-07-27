"""Apply the final label placement to the currently open Origin project.

This attaches to the one visible Origin instance through OriginExt/COM, avoids
rebuilding the 18 panels, re-exports the preview, and saves the editable OPJU.
"""

from pathlib import Path

import originpro as op


HERE = Path(__file__).resolve().parent
PROJECT = HERE / "PR_Curves_3x6_LAYOUT_PREVIEW.opju"
PDF = HERE / "PR_Curves_3x6_LAYOUT_PREVIEW.pdf"
PNG = HERE / "PR_Curves_3x6_LAYOUT_PREVIEW.png"


def main() -> None:
    op.attach()
    try:
        graph = op.find_graph("PR_3x6_Preview")
        if graph is None:
            raise RuntimeError("Open Origin project does not contain PR_3x6_Preview")

        overlay = None
        global_y = None
        for layer in graph:
            candidate = layer.label("GlobalY")
            if candidate is not None:
                overlay = layer
                global_y = candidate
                break
        if overlay is None or global_y is None:
            raise RuntimeError("Overlay layer does not contain GlobalY")
        overlay.label("GroupI2T").text = "I-to-T"
        overlay.label("GroupT2I").text = "T-to-I"
        before = {
            prop: global_y.get_float(prop)
            for prop in ("x", "y", "left", "top", "width", "height", "rotate", "attach")
        }
        global_y.remove()
        overlay.lt_exec(
            'label -p 0 49 -j 1 -n GlobalY Precision; '
            "GlobalY.attach=1; GlobalY.font=font(Arial); GlobalY.fsize=9; "
            "GlobalY.bold=0; GlobalY.background=0; GlobalY.border=0; "
            "doc -uw;"
        )
        # Origin applies rotation reliably only after the newly created label
        # has completed its first object update.
        overlay.lt_exec("GlobalY.rotate=90; doc -uw;")
        global_y = overlay.label("GlobalY")
        if global_y is None:
            raise RuntimeError("Could not recreate GlobalY")
        after = {
            prop: global_y.get_float(prop)
            for prop in ("x", "y", "left", "top", "width", "height", "rotate", "attach")
        }

        graph.activate()
        op.set_lt_var("@EMRD", 0)
        graph.lt_exec(
            'expgraph -sw type:=pdf '
            f'filename:="{PDF.name}" path:="{PDF.parent}" overwrite:=replace '
            'tr2.PDF.Fonts.Embed:=1 tr2.PDF.Fonts.TrueType:=1 '
            'tr2.PDF.Fonts.FontSubstitution:=0;'
        )
        pdf_ok = PDF.is_file() and PDF.stat().st_size > 0
        png_ok = bool(graph.save_fig(str(PNG), type="png", replace=True, width=2600))
        save_ok = bool(op.save(str(PROJECT)))
        print({"before": before, "after": after})
        print({"pdf": pdf_ok, "png": png_ok, "project": save_ok})
    finally:
        op.set_show(True)
        op.detach()


if __name__ == "__main__":
    main()
