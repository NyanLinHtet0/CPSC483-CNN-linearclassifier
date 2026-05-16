from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import build_epoch_rows, build_report_markdown, summarize_runs, write_csv
from .metrics_io import find_metrics_jsons, load_metric_runs
from .plots import generate_all_charts


def _discover_default_metrics() -> list[Path]:
    # Prefer training_runs if it exists, otherwise fall back to local metrics.json files.
    training_runs = Path("training_runs")
    paths = find_metrics_jsons(training_runs)
    if paths:
        return paths

    local_paths = sorted(Path(".").glob("**/metrics.json"))
    local_paths = [path for path in local_paths if "model_eval_outputs" not in path.parts]
    return local_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate comparison charts/tables from CNN metrics.json files."
    )
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=None,
        help="Explicit metrics.json files to compare.",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Folder to recursively scan for metrics.json files. Example: training_runs",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Optional labels matching the --metrics order.",
    )
    parser.add_argument(
        "--out",
        default="model_eval_outputs",
        help="Output folder for charts, CSV tables, and markdown summary.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=25,
        help="Rolling average window for the batch-loss chart.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.metrics:
        metric_paths = [Path(path) for path in args.metrics]
    elif args.runs_dir:
        metric_paths = find_metrics_jsons(args.runs_dir)
    else:
        metric_paths = _discover_default_metrics()

    if not metric_paths:
        raise SystemExit(
            "No metrics.json files found. Pass --metrics file1.json file2.json or --runs-dir training_runs."
        )

    labels = args.labels if args.labels else None
    runs = load_metric_runs(metric_paths, labels=labels)

    output_dir = Path(args.out)
    tables_dir = output_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    chart_manifest = generate_all_charts(runs, output_dir, smooth_window=args.smooth_window)

    summary_rows = summarize_runs(runs)
    epoch_rows = build_epoch_rows(runs)
    write_csv(tables_dir / "summary.csv", summary_rows)
    write_csv(tables_dir / "epoch_metrics_long.csv", epoch_rows)

    report_md = build_report_markdown(runs, chart_manifest)
    (output_dir / "comparison_summary.md").write_text(report_md, encoding="utf-8")

    print(f"Loaded {len(runs)} run(s).")
    print(f"Wrote charts/tables to: {output_dir}")
    print("Charts:")
    for key, path in chart_manifest.items():
        print(f"  {key}: {output_dir / path}")
