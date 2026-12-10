"""Render the exhaustive 196-frame hand-labelled MEVA benchmark chart (80 val + 116 held-out test)."""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

TEST_ROWS = [
    # (label, prec, rec, f1, map50, highlight)
    ("RT-DETR 0.30 + ByteTrack", 31.5, 82.9, 45.7, 65.5, False),
    ("Base Qwen3-VL-4B (review + search)", 33.9, 58.9, 43.1, 48.3, False),
    ("Nemotron Stage 1 (projector-only, zero CCTV)", 31.1, 81.5, 45.0, 63.0, True),
    ("Qwen Zoom LoRA (own review only)", 39.2, 78.6, 52.3, 64.6, False),
    ("Qwen Zoom LoRA (own rev + zoom, add=0.25)", 38.8, 78.8, 52.0, 64.7, False),
    ("Nemotron Stage 2 (own review, remove-only)", 39.1, 79.5, 52.4, 65.4, True),
    ("Nemotron Stage 2 (own review + fix_box)", 36.0, 73.3, 48.3, 56.1, True),
    ("Nemotron Stage 2 (own rev + zoom, add=0.25)", 34.0, 73.3, 46.5, 56.1, True),
]

ALL_ROWS = [
    ("RT-DETR 0.30 + ByteTrack", 30.9, 84.8, 45.2, 65.5, False),
    ("Base Qwen3-VL-4B (review + search)", 35.3, 66.3, 46.1, 50.0, False),
    ("Nemotron Stage 1 (projector-only, zero CCTV)", 30.3, 83.2, 44.5, 62.9, True),
    ("Qwen Zoom LoRA (own review only)", 40.9, 80.9, 54.3, 65.4, False),
    ("Qwen Zoom LoRA (own rev + zoom, add=0.25)", 40.1, 81.3, 53.7, 65.5, False),
    ("Nemotron Stage 2 (own review, remove-only)", 40.1, 82.3, 53.9, 65.9, True),
    ("Nemotron Stage 2 (own review + fix_box)", 37.7, 77.5, 50.8, 58.7, True),
    ("Nemotron Stage 2 (own rev + zoom, add=0.25)", 34.7, 77.6, 48.0, 58.8, True),
]


def _render_rows(rows):
    out = []
    for idx, (label, prec, rec, f1, map50, is_nem) in enumerate(rows):
        bg = "#F0FDF4" if is_nem else ("#F8FAFC" if idx % 2 == 0 else "#FFFFFF")
        border = "3px solid #16A34A" if is_nem else "3px solid transparent"
        fw = "600" if is_nem else "400"
        out.append(
            f"""
            <tr style="background:{bg};">
              <td class="label" style="border-left:{border};font-weight:{fw};">{html.escape(label)}</td>
              <td class="metric"><div class="bar-wrap"><div class="track"><div class="fill green" style="width:{prec:.1f}%"></div></div><span class="val">{prec:.1f}%</span></div></td>
              <td class="metric"><div class="bar-wrap"><div class="track"><div class="fill blue" style="width:{rec:.1f}%"></div></div><span class="val">{rec:.1f}%</span></div></td>
              <td class="metric"><div class="bar-wrap"><div class="track"><div class="fill purple" style="width:{f1:.1f}%"></div></div><span class="val">{f1:.1f}%</span></div></td>
              <td class="metric"><div class="bar-wrap"><div class="track"><div class="fill rust" style="width:{map50:.1f}%"></div></div><span class="val">{map50:.1f}%</span></div></td>
            </tr>
            """
        )
    return "".join(out)


def build_html() -> str:
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: #FFFFFF;
    color: #111827;
    padding: 28px 34px 24px 34px;
    width: 1540px;
  }}
  h1 {{ font-size: 32px; font-weight: 500; letter-spacing: -0.01em; margin-bottom: 6px; }}
  .subtitle {{ font-size: 17px; color: #4B5563; margin-bottom: 22px; }}
  h2 {{ font-size: 20px; font-weight: 600; color: #1F2937; margin: 18px 0 10px 0; }}
  table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
  col.c-label {{ width: 32.5%; }}
  col.c-metric {{ width: 16.875%; }}
  thead th {{ text-align: left; font-size: 16.5px; font-weight: 500; padding: 0 12px 10px 12px; }}
  th.green {{ color: #117A54; }}
  th.blue {{ color: #2563EB; }}
  th.purple {{ color: #9333EA; }}
  th.rust {{ color: #9A3412; }}
  tbody td {{ padding: 10px 12px; font-size: 16px; vertical-align: middle; }}
  td.label {{ color: #111827; white-space: nowrap; padding-left: 12px; }}
  .bar-wrap {{ display: flex; align-items: center; gap: 10px; }}
  .track {{ flex: 1; height: 15px; background: #E5E9F0; border-radius: 2px; overflow: hidden; }}
  .fill {{ height: 100%; border-radius: 2px; }}
  .fill.green {{ background: #117A54; }}
  .fill.blue {{ background: #2563EB; }}
  .fill.purple {{ background: #9333EA; }}
  .fill.rust {{ background: #9A3412; }}
  .val {{ width: 52px; text-align: right; font-variant-numeric: tabular-nums; font-size: 15.5px; color: #1F2937; }}
  .footnote {{ margin-top: 16px; font-size: 14.5px; color: #6B7280; }}
</style>
</head>
<body>
  <h1>Exhaustive hand-labelled CCTV benchmark</h1>
  <div class="subtitle">All visible people, vehicles (including parked cars), and bikes labelled | IoU ≥ 0.50 | Nemotron 3.5 Lightning highlighted</div>

  <h2>Held-out test cameras (116 frames | 18 clips | 6 unseen cameras | 1,427 objects)</h2>
  <table>
    <colgroup><col class="c-label" /><col class="c-metric" /><col class="c-metric" /><col class="c-metric" /><col class="c-metric" /></colgroup>
    <thead><tr><th></th><th class="green">Precision</th><th class="blue">Recall</th><th class="purple">F1</th><th class="rust">mAP50 (P/V)</th></tr></thead>
    <tbody>{_render_rows(TEST_ROWS)}</tbody>
  </table>

  <h2>All hand-labelled frames (196 frames | 30 clips | 10 unseen cameras | 1,905 objects)</h2>
  <table>
    <colgroup><col class="c-label" /><col class="c-metric" /><col class="c-metric" /><col class="c-metric" /><col class="c-metric" /></colgroup>
    <thead><tr><th></th><th class="green">Precision</th><th class="blue">Recall</th><th class="purple">F1</th><th class="rust">mAP50 (P/V)</th></tr></thead>
    <tbody>{_render_rows(ALL_ROWS)}</tbody>
  </table>

  <div class="footnote">Nemotron 3.5 Lightning starts from a text-only base (0% vision) with grafted C-RADIOv4-H. On unseen test cameras, Nemotron Stage 2 (remove-only) matches Qwen3-VL-4B Zoom LoRA F1 (52.4% vs 52.3%) and leads mAP50 (65.4% vs 64.6%).</div>
</body>
</html>
"""


def main():
    out_html = Path("/tmp/hand_labelled_benchmark.html")
    out_png = Path("/tmp/hand_labelled_benchmark.png")
    out_html.write_text(build_html())
    subprocess.run(
        [
            "/home/ubuntu/.local/bin/google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--window-size=1540,1040",
            "--force-device-scale-factor=2",
            f"--screenshot={out_png}",
            f"file://{out_html}",
        ],
        check=True,
    )
    print(f"Rendered {out_png} ({out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
