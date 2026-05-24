"""
utils.py
--------
Helper functions for data loading, visualization, and evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def load_data(path="data/handwritten_digits_0_1.csv"):
    """
    Loads the handwritten digit dataset from a CSV file.

    Each row is one training example:
      - 'label' column : 0 or 1
      - 'pixel_0' to 'pixel_399' : grayscale intensities of a 20x20 image

    Args:
        path (str): Path to the CSV file.

    Returns:
        X (ndarray): Shape (m, 400) — pixel values for m examples.
        y (ndarray): Shape (m, 1)  — labels (0 or 1).
    """
    df = pd.read_csv(path)
    y = df["label"].values.reshape(-1, 1)
    X = df.drop(columns=["label"]).values
    return X, y


def plot_sample_digits(X, y, n=64, title="Sample Digits from Dataset"):
    """
    Displays a random grid of digit images with their labels.

    Args:
        X (ndarray): Shape (m, 400).
        y (ndarray): Shape (m, 1).
        n (int)    : Number of images to display (must be a perfect square, e.g. 64).
        title (str): Figure title.
    """
    m = X.shape[0]
    grid = int(np.sqrt(n))

    fig, axes = plt.subplots(grid, grid, figsize=(8, 8))
    fig.tight_layout(pad=0.1)
    fig.suptitle(title, fontsize=14, y=1.01)

    for i, ax in enumerate(axes.flat):
        random_index = np.random.randint(m)
        img = X[random_index].reshape(20, 20).T
        ax.imshow(img, cmap="gray")
        ax.set_title(int(y[random_index, 0]), fontsize=8)
        ax.set_axis_off()

    plt.savefig("outputs/sample_digits.png", bbox_inches="tight", dpi=100)
    plt.show()
    print("Saved → outputs/sample_digits.png")


def plot_predictions(X, y, model, n=64):
    """
    Displays a random grid of digit images with true label and model prediction.

    Title format per image: "true, predicted"

    Args:
        X     (ndarray)         : Shape (m, 400).
        y     (ndarray)         : Shape (m, 1).
        model (tf.keras.Model)  : Trained Keras model.
        n     (int)             : Number of images to display.
    """
    m = X.shape[0]
    grid = int(np.sqrt(n))

    # Get all predictions at once (faster than one-by-one)
    probs = model.predict(X, verbose=0)
    yhats = (probs >= 0.5).astype(int)

    fig, axes = plt.subplots(grid, grid, figsize=(8, 8))
    fig.tight_layout(pad=0.1, rect=[0, 0.03, 1, 0.92])
    fig.suptitle("Label, Predicted", fontsize=14)

    for i, ax in enumerate(axes.flat):
        random_index = np.random.randint(m)
        img = X[random_index].reshape(20, 20).T
        ax.imshow(img, cmap="gray")
        true_label = int(y[random_index, 0])
        pred_label = int(yhats[random_index, 0])
        ax.set_title(f"{true_label}, {pred_label}", fontsize=8)
        ax.set_axis_off()

    plt.savefig("outputs/predictions_grid.png", bbox_inches="tight", dpi=100)
    plt.show()
    print("Saved → outputs/predictions_grid.png")


def plot_loss_curve(history):
    """
    Plots the training loss curve from model.fit() history.

    Args:
        history: Keras History object returned by model.fit().
    """
    plt.figure(figsize=(7, 4))
    plt.plot(history.history["loss"], color="steelblue", linewidth=2, label="Training Loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], color="tomato", linewidth=2, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/loss_curve.png", dpi=100)
    plt.show()
    print("Saved → outputs/loss_curve.png")


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix (Test Set)"):
    """
    Plots and saves a confusion matrix.

    Args:
        y_true (ndarray): True labels, shape (m,) or (m, 1).
        y_pred (ndarray): Predicted labels, shape (m,) or (m, 1).
        title  (str)    : Plot title.
    """
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Digit 0", "Digit 1"])

    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=100)
    plt.show()
    print("Saved → outputs/confusion_matrix.png")


def show_misclassified(X, y_true, y_pred, max_show=16):
    """
    Displays misclassified examples from the test set.

    Args:
        X        (ndarray): Shape (m, 400).
        y_true   (ndarray): True labels, shape (m, 1).
        y_pred   (ndarray): Predicted labels, shape (m, 1).
        max_show (int)    : Maximum number of misclassified examples to show.
    """
    errors = np.where(y_true.flatten() != y_pred.flatten())[0]

    if len(errors) == 0:
        print("No misclassifications found!")
        return

    n = min(len(errors), max_show)
    grid = int(np.ceil(np.sqrt(n)))

    fig, axes = plt.subplots(grid, grid, figsize=(6, 6))
    fig.tight_layout(pad=0.3, rect=[0, 0.03, 1, 0.92])
    fig.suptitle(f"Misclassified Examples ({len(errors)} total)", fontsize=12)

    for i, ax in enumerate(axes.flat):
        if i < n:
            idx = errors[i]
            img = X[idx].reshape(20, 20).T
            ax.imshow(img, cmap="gray")
            ax.set_title(f"T:{int(y_true[idx,0])} P:{int(y_pred[idx,0])}", fontsize=8)
        ax.set_axis_off()

    plt.savefig("outputs/misclassified.png", bbox_inches="tight", dpi=100)
    plt.show()
    print(f"Saved → outputs/misclassified.png  ({len(errors)} misclassified out of {len(y_true)})")
