# CNN Model Evaluation Tools

This folder gives you a modular evaluator for your CNN runs.

It reads saved `metrics.json` files from both your NumPy multicore training code and your PyTorch training code, then generates charts, CSV tables, and a short markdown summary you can adapt for your report.

## Quick Start

Compare two explicit metric files:

```bash
python evaluate_models.py --metrics sgdmom_metrics.json adam_metrics.json --labels "BatchSGD with Momentum" "Adam Optimizer"
```

Scan a training folder:

```bash
python evaluate_models.py --runs-dir training_runs
```

Default output:

```text
model_eval_outputs/
  charts/
  tables/
    summary.csv
    epoch_metrics_long.csv
  chart_manifest.json
  comparison_summary.md
```

## Suggested Charts for the Report

The best charts to include in your CPSC 490 report are probably:

1. `01_epoch_train_loss_comparison.png` - shows whether the implementations learn at the same rate.
2. `02_epoch_test_loss_comparison.png` - shows whether the loss also drops on unseen data.
3. `03_test_accuracy_comparison.png` - easiest performance chart for readers to understand.
4. `04_generalization_gap.png` - useful if you want to discuss overfitting or generalization.
5. `05_batch_loss_smoothed.png` - useful if you want to show noisy SGD/batch behavior.
6. `06_final_accuracy_bar.png` - simple final result chart.

## Library Design

```text
evalcnn/
  models.py       # ModelRun dataclass
  metrics_io.py   # loading/discovery of metrics.json files
  analysis.py     # summary rows, parameter estimate, report markdown
  plots.py        # all chart functions
  cli.py          # command-line interface
```

You can import the library directly:

```python
from evalcnn import load_metric_runs, summarize_runs, generate_all_charts

runs = load_metric_runs(["metrics.json", "metrics_numpy.json"], labels=["PyTorch", "NumPy"])
summary = summarize_runs(runs)
generate_all_charts(runs, "model_eval_outputs")
```

## Notes

- This does **not** retrain the model. It only evaluates saved metrics.
- It works even if some metrics are missing; missing charts are skipped.
- Parameter count is estimated from config fields when enough architecture information exists.
- The chart files are ready to insert into your report as figures.
