"""
evaluate_models.py

Compare CNN training runs saved as metrics.json files.

Typical usage:
    python evaluate_models.py --metrics metrics.json metrics_numpy.json --labels "PyTorch GPU" "NumPy Multicore"

Or scan a training_runs folder:
    python evaluate_models.py --runs-dir training_runs

Outputs:
    model_eval_outputs/
        charts/*.png
        tables/summary.csv
        tables/epoch_metrics_long.csv
        comparison_summary.md
        chart_manifest.json
"""

from evalcnn.cli import main


if __name__ == "__main__":
    main()
