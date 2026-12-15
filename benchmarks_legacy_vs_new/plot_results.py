"""Plot legacy-vs-current NumPy benchmark results."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator


_ROOT = Path(__file__).resolve().parent
_MODELS = ("quasistatic", "full_retarded")
_METHODS = ("fast", "straight")
_IMPLEMENTATIONS = {
    "legacy_Code": {
        "label": "Legacy Code",
        "color": "#E76F51",
        "marker": "o",
    },
    "new_numpy": {
        "label": "Current NumPy",
        "color": "#2A9D8F",
        "marker": "s",
    },
}
_METRICS = {
    "seconds": {
        "column": "seconds",
        "ylabel": "Solve time, s",
        "title": "Solve time",
        "filename": "time",
        "formatter": lambda value: f"{value:g}",
    },
    "peak_working_set_delta_bytes": {
        "column": "peak_working_set_delta_bytes",
        "ylabel": "Peak working set increase, MiB",
        "title": "Peak memory increase",
        "filename": "memory",
        "formatter": lambda value: f"{value:g}",
    },
}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    required = {
        "model",
        "method",
        "rings",
        "implementation",
        "status",
        "seconds",
        "peak_working_set_delta_bytes",
    }
    if not rows:
        raise ValueError(f"{path} is empty")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    parsed = []
    for row in rows:
        if row["status"] != "ok":
            continue
        parsed.append(
            {
                **row,
                "rings": int(row["rings"]),
                "seconds": float(row["seconds"]),
                "peak_working_set_delta_bytes": int(
                    row["peak_working_set_delta_bytes"]
                ),
            }
        )
    if not parsed:
        raise ValueError(f"{path} contains no successful benchmark rows")
    return parsed


def _group_rows(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            row["model"],
            row["method"],
            row["implementation"],
        ].append(row)
    return groups


def _plot_metric(
    *,
    metric_name: str,
    model: str,
    method: str,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    output_directory: Path,
    formats: tuple[str, ...],
) -> None:
    metric = _METRICS[metric_name]
    figure, axis = plt.subplots(figsize=(8.2, 5.6), dpi=140)
    figure.patch.set_facecolor("#F7F8FA")
    axis.set_facecolor("#FFFFFF")

    for implementation, style in _IMPLEMENTATIONS.items():
        points = sorted(
            groups.get((model, method, implementation), []),
            key=lambda row: row["rings"],
        )
        if not points:
            continue
        x = [point["rings"] for point in points]
        y = [point[metric["column"]] for point in points]
        if metric_name == "peak_working_set_delta_bytes":
            y = [value / 1024**2 for value in y]

        axis.plot(
            x,
            y,
            color=style["color"],
            marker=style["marker"],
            markersize=8,
            linewidth=2.3,
            markeredgecolor="white",
            markeredgewidth=1.1,
            label=style["label"],
            zorder=3,
        )
        for x_value, y_value in zip(x, y):
            axis.annotate(
                metric["formatter"](y_value),
                (x_value, y_value),
                xytext=(
                    10 if implementation == "new_numpy" else -10,
                    12 if implementation == "new_numpy" else -14,
                ),
                textcoords="offset points",
                ha="left" if implementation == "new_numpy" else "right",
                va="bottom" if implementation == "new_numpy" else "top",
                fontsize=8,
                color="#39404A",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                },
            )

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Number of rings", fontsize=11, fontweight="semibold")
    axis.set_ylabel(metric["ylabel"], fontsize=11, fontweight="semibold")
    axis.set_title(
        f"{metric['title']}: {model.replace('_', ' ').title()} / "
        f"{method.title()}",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    axis.grid(
        which="major",
        color="#D9DEE7",
        linewidth=0.9,
        alpha=0.9,
    )
    axis.grid(
        which="minor",
        color="#EDF0F4",
        linewidth=0.6,
        alpha=0.8,
    )
    axis.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
    axis.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ring_counts = sorted(
        {
            point["rings"]
            for group in groups.values()
            for point in group
            if point["model"] == model and point["method"] == method
        }
    )
    axis.set_xticks(ring_counts)
    axis.get_xaxis().set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.tick_params(colors="#4F5764")
    for spine in axis.spines.values():
        spine.set_color("#CCD2DC")
    axis.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#D9DEE7",
        fontsize=10,
        loc="best",
    )

    figure.tight_layout()
    filename = (
        f"{metric['filename']}_{model}_{method}"
    )
    for extension in formats:
        figure.savefig(
            output_directory / f"{filename}.{extension}",
            bbox_inches="tight",
            facecolor=figure.get_facecolor(),
        )
    plt.close(figure)


def plot_results(
    csv_path: Path,
    output_directory: Path,
    formats: tuple[str, ...],
) -> None:
    rows = _load_rows(csv_path)
    groups = _group_rows(rows)
    output_directory.mkdir(parents=True, exist_ok=True)

    for metric_name in _METRICS:
        for model in _MODELS:
            for method in _METHODS:
                key = (model, method)
                available = any(
                    (model, method, implementation) in groups
                    for implementation in _IMPLEMENTATIONS
                )
                if not available:
                    continue
                _plot_metric(
                    metric_name=metric_name,
                    model=key[0],
                    method=key[1],
                    groups=groups,
                    output_directory=output_directory,
                    formats=formats,
                )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot legacy-vs-current NumPy benchmark results."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=_ROOT / "legacy_vs_new_results.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "plots",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("png",),
        default=["png"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    plot_results(
        arguments.csv,
        arguments.output,
        tuple(arguments.formats),
    )
