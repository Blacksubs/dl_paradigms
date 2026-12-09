from __future__ import annotations

import html
import math
from collections.abc import Sequence
from pathlib import Path


COLORS = ("#4263eb", "#0c9b8e", "#e58b24", "#8557d3")


def save_line_chart(
    filename: str,
    title: str,
    x_label: str,
    y_label: str,
    x_values: Sequence[float],
    series: dict[str, Sequence[float]],
    output_dir: Path,
) -> Path:
    if not x_values:
        raise ValueError("A chart requires at least one x value.")
    if not series:
        raise ValueError("A chart requires at least one data series.")
    if any(len(values) != len(x_values) for values in series.values()):
        raise ValueError("Each data series must match the number of x values.")

    all_values = [value for values in series.values() for value in values]
    if not all(math.isfinite(value) for value in all_values):
        raise ValueError("Chart data must contain only finite numbers.")

    width, height = 900, 520
    left, right, top, bottom = 82, 32, 68, 112
    plot_width = width - left - right
    plot_height = height - top - bottom
    y_min = min(0.0, min(all_values))
    y_max = max(all_values)
    if y_max <= y_min:
        y_max = y_min + 1.0
    y_max += (y_max - y_min) * 0.06

    def x_position(index: int) -> float:
        if len(x_values) == 1:
            return left + plot_width / 2
        return left + index * plot_width / (len(x_values) - 1)

    def y_position(value: float) -> float:
        return top + (y_max - value) * plot_height / (y_max - y_min)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'role="img">',
        f'<title>{html.escape(title)}</title>',
        f'<rect width="{width}" height="{height}" rx="16" fill="#ffffff"/>',
        f'<text x="{left}" y="36" fill="#17233b" font-size="21" '
        f'font-family="Segoe UI,Arial,sans-serif" font-weight="700">'
        f'{html.escape(title)}</text>',
    ]

    for tick in range(5):
        fraction = tick / 4
        y = top + fraction * plot_height
        value = y_max - fraction * (y_max - y_min)
        parts.extend(
            [
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" '
                f'y2="{y:.1f}" stroke="#e5eaf2" stroke-width="1"/>',
                f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" '
                'fill="#62708a" font-size="12" '
                f'font-family="Segoe UI,Arial,sans-serif">{value:.3g}</text>',
            ]
        )

    parts.extend(
        [
            f'<line x1="{left}" y1="{top + plot_height}" '
            f'x2="{left + plot_width}" y2="{top + plot_height}" '
            'stroke="#8290a8" stroke-width="1.5"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" '
            f'y2="{top + plot_height}" stroke="#8290a8" stroke-width="1.5"/>',
        ]
    )

    tick_count = min(6, len(x_values))
    tick_indices = sorted(
        {round(index * (len(x_values) - 1) / max(1, tick_count - 1))
         for index in range(tick_count)}
    )
    for index in tick_indices:
        x = x_position(index)
        label = f"{x_values[index]:g}"
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_height + 22}" '
            'text-anchor="middle" fill="#62708a" font-size="12" '
            f'font-family="Segoe UI,Arial,sans-serif">{html.escape(label)}</text>'
        )

    parts.extend(
        [
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 50}" '
            'text-anchor="middle" fill="#34425e" font-size="13" '
            f'font-family="Segoe UI,Arial,sans-serif">{html.escape(x_label)}</text>',
            f'<text x="22" y="{top + plot_height / 2:.1f}" '
            'text-anchor="middle" fill="#34425e" font-size="13" '
            'font-family="Segoe UI,Arial,sans-serif" '
            f'transform="rotate(-90 22 {top + plot_height / 2:.1f})">'
            f'{html.escape(y_label)}</text>',
        ]
    )

    for series_index, (name, values) in enumerate(series.items()):
        color = COLORS[series_index % len(COLORS)]
        points = " ".join(
            f"{x_position(index):.1f},{y_position(value):.1f}"
            for index, value in enumerate(values)
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        if len(values) <= 24:
            for index, value in enumerate(values):
                parts.append(
                    f'<circle cx="{x_position(index):.1f}" '
                    f'cy="{y_position(value):.1f}" r="4" fill="{color}"/>'
                )

        legend_x = left + series_index * 190
        parts.extend(
            [
                f'<line x1="{legend_x}" y1="{height - 20}" '
                f'x2="{legend_x + 24}" y2="{height - 20}" '
                f'stroke="{color}" stroke-width="3"/>',
                f'<text x="{legend_x + 31}" y="{height - 16}" '
                'fill="#34425e" font-size="12" '
                f'font-family="Segoe UI,Arial,sans-serif">'
                f'{html.escape(name)}</text>',
            ]
        )

    parts.append("</svg>")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path
