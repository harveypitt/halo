"""Render the 7-row TEST_116 Relabel comparison chart as a dependency-free SVG."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 7-row Relabel TEST_116 SVG chart.")
    parser.add_argument("--input", type=Path, default=Path("/tmp/seven_rows_report.json"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/relabel_7rows_test116.svg"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    labels = list(data.keys())
    f1_vals = [float(data[k]["nms070_0.45"]["f1"]) for k in labels]
    fp_vals = [float(data[k]["nms070_0.45"]["fp_per_frame"]) for k in labels]

    colors = [
        "#64748b",  # 1. Raw RT-DETR
        "#94a3b8",  # 2. Base Qwen3-VL-4B
        "#3b82f6",  # 3. Best Qwen3-VL-4B
        "#94a3b8",  # 4. Base Qwen3.6-35B-A3B
        "#2563eb",  # 5. Best Qwen3.6-35B-A3B
        "#94a3b8",  # 6. Base Nemotron 3.5
        "#16a34a",  # 7. Best Nemotron 3.5 GRPO
    ]

    w, h = 1120, 440
    left_label_x = 275
    f1_x0, f1_w = 290, 360
    fp_x0, fp_w = 735, 320
    row_y0, row_step, bar_h = 92, 44, 26

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #0f172a; }'
        '.title { font-size: 18px; font-weight: 700; }'
        '.sub { font-size: 13px; fill: #475569; }'
        '.hdr { font-size: 13px; font-weight: 700; fill: #1e293b; }'
        '.lbl { font-size: 12.5px; text-anchor: end; }'
        '.val { font-size: 12px; font-weight: 700; }'
        '.tick { font-size: 11px; fill: #64748b; text-anchor: middle; }'
        '</style>',
        '<text x="32" y="34" class="title">Relabel by Alive Intelligence (relabel.dev) — Held-out TEST_116</text>',
        '<text x="32" y="54" class="sub">116 frames | 6 unseen cameras | 1,427 objects | Identical harness: RT-DETR conf &gt;= 0.45 + VLM review + class-wise NMS@0.70</text>',
        f'<text x="{f1_x0}" y="80" class="hdr">F1 Score (%) — Higher is better</text>',
        f'<text x="{fp_x0}" y="80" class="hdr">False Positives / Frame — Lower is better</text>',
    ]

    # Gridlines for F1 (45% to 75%)
    for tick in (50, 55, 60, 65, 70, 75):
        x = f1_x0 + ((tick - 45.0) / 33.0) * f1_w
        lines.append(f'<line x1="{x:.1f}" y1="{row_y0 - 6}" x2="{x:.1f}" y2="{row_y0 + len(labels)*row_step - 8}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x:.1f}" y="{row_y0 + len(labels)*row_step + 12}" class="tick">{tick}%</text>')

    # Gridlines for FP/fr (0 to 10)
    for tick in (0, 2, 4, 6, 8, 10):
        x = fp_x0 + (tick / 10.0) * fp_w
        lines.append(f'<line x1="{x:.1f}" y1="{row_y0 - 6}" x2="{x:.1f}" y2="{row_y0 + len(labels)*row_step - 8}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x:.1f}" y="{row_y0 + len(labels)*row_step + 12}" class="tick">{tick}</text>')

    for idx, (label, f1, fp) in enumerate(zip(labels, f1_vals, fp_vals)):
        y = row_y0 + idx * row_step
        color = colors[idx % len(colors)]
        bw1 = max(4.0, ((f1 - 45.0) / 33.0) * f1_w)
        bw2 = max(4.0, (fp / 10.0) * fp_w)
        lines.append(f'<text x="{left_label_x}" y="{y + 17}" class="lbl">{html.escape(label)}</text>')
        lines.append(f'<rect x="{f1_x0}" y="{y}" width="{bw1:.1f}" height="{bar_h}" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{f1_x0 + bw1 + 7:.1f}" y="{y + 17}" class="val">{f1:.1f}%</text>')
        lines.append(f'<rect x="{fp_x0}" y="{y}" width="{bw2:.1f}" height="{bar_h}" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{fp_x0 + bw2 + 7:.1f}" y="{y + 17}" class="val">{fp:.2f}/fr</text>')

    lines.append("</svg>")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"Saved SVG chart to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
