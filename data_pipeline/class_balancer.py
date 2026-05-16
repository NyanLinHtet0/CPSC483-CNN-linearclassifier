from pathlib import Path
import json
import numpy as np


class ClassBalancer:
    """
    Balances an existing .npz dataset by undersampling each class.

    Expected .npz format:
        images: X array, shape (N, H, W) or similar
        labels: y array, shape (N,)

    This matches the output format from DataPipeline.load_and_npz_save().
    """

    def __init__(self, seed=42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def balance_npz(
        self,
        npz_path,
        output_root="balanced_datasets",
        samples_per_class=None,
        shuffle=True,
    ):
        npz_path = Path(npz_path)
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        data = np.load(npz_path)
        X = data["images"]
        y = data["labels"]

        classes, counts = np.unique(y, return_counts=True)

        # If samples_per_class is not given, use the smallest class count.
        # This guarantees every class becomes equal without duplicating data.
        if samples_per_class is None:
            target_count = int(counts.min())
        else:
            target_count = int(samples_per_class)
            if target_count > counts.min():
                raise ValueError(
                    f"samples_per_class={target_count} is larger than the smallest "
                    f"class count={counts.min()}. This balancer undersamples only."
                )

        selected_indices = []

        for class_id in classes:
            class_indices = np.where(y == class_id)[0]
            chosen = self.rng.choice(
                class_indices,
                size=target_count,
                replace=False,
            )
            selected_indices.append(chosen)

        selected_indices = np.concatenate(selected_indices)

        # Shuffle so the balanced dataset is not grouped by class.
        if shuffle:
            self.rng.shuffle(selected_indices)

        X_balanced = X[selected_indices].astype(X.dtype, copy=False)
        y_balanced = y[selected_indices].astype(y.dtype, copy=False)

        output_name = "balanced_" + npz_path.name
        output_path = output_root / output_name

        # Keep the same keys/format as your DataPipeline output.
        np.savez(output_path, images=X_balanced, labels=y_balanced)

        balanced_classes, balanced_counts = np.unique(y_balanced, return_counts=True)
        stats = {
            "source_file": str(npz_path),
            "output_file": str(output_path),
            "seed": self.seed,
            "target_count_per_class": target_count,
            "original_total": int(len(y)),
            "balanced_total": int(len(y_balanced)),
            "original_counts": {
                str(int(c)): int(n) for c, n in zip(classes, counts)
            },
            "balanced_counts": {
                str(int(c)): int(n) for c, n in zip(balanced_classes, balanced_counts)
            },
        }

        stats_path = output_root / (output_path.stem + "_stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=4)

        print(f"Saved balanced dataset: {output_path}")
        print(f"Saved stats: {stats_path}")
        print(f"Each class count: {target_count}")

        return X_balanced, y_balanced, stats


if __name__ == "__main__":
    balancer = ClassBalancer(seed=42)

    # Change these file names if your local files have different names.
    balancer.balance_npz("train_20x20_dataset_ysize=10.npz")
    balancer.balance_npz("test_20x20_dataset_ysize=10.npz")
