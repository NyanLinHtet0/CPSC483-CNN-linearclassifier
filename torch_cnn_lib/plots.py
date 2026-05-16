import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def plot_loss_curves(epoch_loss_history, batch_loss_history=None) -> None:
    if plt is None:
        print("matplotlib is not installed, skipping loss plot.")
        return

    plt.figure(figsize=(8, 4))
    plt.plot(epoch_loss_history, label="Epoch Loss")

    if batch_loss_history is not None and len(batch_loss_history) > 0:
        plt.plot(batch_loss_history, label="Batch Loss", alpha=0.7)

    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("PyTorch Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(conf_matrix) -> None:
    if plt is None:
        print("matplotlib is not installed, skipping confusion matrix plot.")
        return

    plt.figure(figsize=(6, 5))
    plt.imshow(conf_matrix, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.colorbar()

    num_classes = conf_matrix.shape[0]
    plt.xticks(np.arange(num_classes))
    plt.yticks(np.arange(num_classes))

    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(
                j,
                i,
                str(conf_matrix[i, j]),
                ha="center",
                va="center",
                color="black",
            )

    plt.tight_layout()
    plt.show()
