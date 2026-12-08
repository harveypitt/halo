"""Render the updated MEVA search ablation chart including Nemotron 3.5 Lightning Stage 2."""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

ROWS = [
    # (label, recall, strict_map50, stat_map50, idf1, highlight)
    ("RT-DETR 0.30 + ByteTrack", 48.5, 8.4, 42.8, 7.8, False),
    ("Oracle + fix", 73.0, 14.1, 49.8, 11.2, False),
    ("Oracle + fix + add", 92.0, 32.6, 68.0, 11.4, False),
    ("Base Qwen3-VL-4B", 48.5, 6.9, 18.8, 10.0, False),
    ("Nemotron Stage 1 (projector-only, own review)", 46.4, 6.9, 30.7, 7.5, True),
    ("Nemotron Stage 1 (projector-only, review + zoom)", 46.4, 6.5, 29.0, 7.5, True),
    ("Zoom LoRA (Qwen3-VL-4B)", 58.9, 9.0, 26.7, 13.4, False),
    ("Nemotron Stage 2 (own review only)", 54.2, 9.2, 22.8, 12.0, True),
    ("Nemotron Stage 2 (own review + zoom)", 55.9, 5.6, 15.4, 10.7, True),
    ("LoRA v1 + fixed tiles (shared review)", 59.3, 9.8, 37.4, 13.7, False),
    ("Nemotron Stage 1 + selected crop (shared review)", 57.8, 9.9, 41.2, 13.9, True),
    ("Zoom LoRA + selected crop (shared review)", 59.8, 9.1, 40.3, 13.4, False),
    ("Nemotron Stage 2 + selected crop (shared review)", 59.0, 6.9, 35.2, 12.2, True),
    ("Zoom LoRA + forced tile (shared review)", 61.9, 8.3, 38.7, 12.8, False),
    ("Nemotron Stage 2 + forced tile (shared review)", 58.9, 6.8, 37.3, 11.8, True),
]


def build_html() -> str:
    row_html = []
    for idx, (label, recall, strict_m, stat_m, idf1, is_nemotron) in enumerate(ROWS):
        bg = "#F0FDF4" if is_nemotron else ("#F8FAFC" if idx % 2 == 0 else "#FFFFFF")
        border_left = "3px solid #16A34A" if is_nemotron else "3px solid transparent"
        font_weight = "600" if is_nemotron else "400"
        row_html.append(
            f"""
            <tr style="background:{bg};">
              <td class="label" style="border-left:{border_left};font-weight:{font_weight};">{html.escape(label)}</td>
              <td class="metric">
                <div class="bar-wrap">
                  <div class="track"><div class="fill blue" style="width:{recall:.1f}%"></div></div>
                  <span class="val">{recall:.1f}%</span>
                </div>
              </td>
              <td class="metric">
                <div class="bar-wrap">
                  <div class="track"><div class="fill green" style="width:{strict_m:.1f}%"></div></div>
                  <span class="val">{strict_m:.1f}%</span>
                </div>
              </td>
              <td class="metric">
                <div class="bar-wrap">
                  <div class="track"><div class="fill rust" style="width:{stat_m:.1f}%"></div></div>
                  <span class="val">{stat_m:.1f}%</span>
                </div>
              </td>
              <td class="metric">
                <div class="bar-wrap">
                  <div class="track"><div class="fill purple" style="width:{idf1:.1f}%"></div></div>
                  <span class="val">{idf1:.1f}%</span>
                </div>
              </td>
            </tr>
            """
        )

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
  h1 {{
    font-size: 32px;
    font-weight: 500;
    letter-spacing: -0.01em;
    color: #111827;
    margin-bottom: 6px;
  }}
  .subtitle {{
    font-size: 17px;
    color: #4B5563;
    margin-bottom: 22px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
  }}
  col.c-label {{ width: 32.5%; }}
  col.c-metric {{ width: 16.875%; }}
  thead th {{
    text-align: left;
    font-size: 17px;
    font-weight: 500;
    padding: 0 12px 12px 12px;
  }}
  th.blue {{ color: #2563EB; }}
  th.green {{ color: #117A54; }}
  th.rust {{ color: #9A3412; }}
  th.purple {{ color: #9333EA; }}
  tbody td {{
    padding: 11px 12px;
    font-size: 16.5px;
    vertical-align: middle;
  }}
  td.label {{
    color: #111827;
    white-space: nowrap;
    padding-left: 12px;
  }}
  .bar-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .track {{
    flex: 1;
    height: 15px;
    background: #E5E9F0;
    border-radius: 2px;
    overflow: hidden;
  }}
  .fill {{
    height: 100%;
    border-radius: 2px;
  }}
  .fill.blue {{ background: #2563EB; }}
  .fill.green {{ background: #117A54; }}
  .fill.rust {{ background: #9A3412; }}
  .fill.purple {{ background: #9333EA; }}
  .val {{
    width: 52px;
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-size: 16px;
    color: #1F2937;
  }}
  .footnote {{
    margin-top: 16px;
    font-size: 15px;
    color: #6B7280;
  }}
</style>
</head>
<body>
  <h1>MEVA search ablation</h1>
  <div class="subtitle">118 validation clips | 944 keyframes | shared-review arms use identical v1 post-review tracks | Nemotron 3.5 Lightning highlighted</div>
  <table>
    <colgroup>
      <col class="c-label" />
      <col class="c-metric" />
      <col class="c-metric" />
      <col class="c-metric" />
      <col class="c-metric" />
    </colgroup>
    <thead>
      <tr>
        <th></th>
        <th class="blue">MEVA recall</th>
        <th class="green">Strict mAP50</th>
        <th class="rust">Stationary-ignore mAP50</th>
        <th class="purple">IDF1</th>
      </tr>
    </thead>
    <tbody>
      {"".join(row_html)}
    </tbody>
  </table>
  <div class="footnote">MEVA misses real objects, including parked cars. These are not exhaustive precision scores. Nemotron 3.5 Lightning starts from a text-only base (0% vision) with grafted C-RADIOv4-H.</div>
</body>
</html>
"""


def main():
    out_html = Path("/tmp/meva_search_ablation_nemotron.html")
    out_png = Path("/tmp/meva_search_ablation_nemotron.png")
    out_html.write_text(build_html())
    subprocess.run(
        [
            "/home/ubuntu/.local/bin/google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--window-size=1540,840",
            "--force-device-scale-factor=2",
            f"--screenshot={out_png}",
            f"file://{out_html}",
        ],
        check=True,
    )
    print(f"Rendered {out_png} ({out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
