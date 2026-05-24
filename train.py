"""
train.py
--------
Main script for training the digit recognition neural network.

Steps:
  1. Load dataset
  2. Split into train / test sets (80 / 20)
  3. Build the TensorFlow model
  4. Train the model
  5. Evaluate on test set
  6. Save plots (loss curve, predictions grid, confusion matrix, misclassified)

Usage:
    python train.py
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split

from utils import (
    load_data,
    plot_sample_digits,
    plot_predictions,
    plot_loss_curve,
    plot_confusion_matrix,
    show_misclassified,
)
from model import build_model, print_weight_shapes

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Output directory ─────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)


def main():
    # ── 1. Load Data ─────────────────────────────────────────────────────────
    print("=" * 55)
    print("  Neural Networks for Handwritten Digit Recognition")
    print("  Binary Classification  (0 vs 1)")
    print("=" * 55)

    X, y = load_data("data/handwritten_digits_0_1.csv")

    print(f"\n[Data] Loaded dataset")
    print(f"  X shape : {X.shape}  (examples, pixels)")
    print(f"  y shape : {y.shape}  (examples, label)")
    print(f"  Labels  : {np.unique(y)}  — 0 = zero, 1 = one")
    print(f"  Class counts: 0 → {(y == 0).sum()}, 1 → {(y == 1).sum()}")

    # ── 2. Visualize a sample ─────────────────────────────────────────────────
    print("\n[Visualize] Plotting 64 random sample digits …")
    plot_sample_digits(X, y, n=64)

    # ── 3. Train / Test Split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"\n[Split] Train: {X_train.shape[0]} examples | Test: {X_test.shape[0]} examples")

    # ── 4. Build Model ────────────────────────────────────────────────────────
    print("\n[Model] Building 3-layer neural network …")
    model = build_model()
    model.summary()
    print_weight_shapes(model)

    # ── 5. Train ──────────────────────────────────────────────────────────────
    EPOCHS = 20
    print(f"\n[Train] Training for {EPOCHS} epochs …\n")

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        validation_split=0.1,   # 10% of train set used as validation
        verbose=1,
    )

    # ── 6. Evaluate on Test Set ───────────────────────────────────────────────
    print("\n[Evaluate] Running on held-out test set …")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Loss     : {test_loss:.4f}")
    print(f"  Test Accuracy : {test_accuracy * 100:.2f}%")

    # ── 7. Predictions ────────────────────────────────────────────────────────
    test_probs = model.predict(X_test, verbose=0)
    y_pred     = (test_probs >= 0.5).astype(int)

    # Quick single-example check (mirrors the assignment)
    print(f"\n[Predict] Example predictions:")
    idx_zero = np.where(y_test == 0)[0][0]
    idx_one  = np.where(y_test == 1)[0][0]
    print(f"  Predicting a zero (index {idx_zero}): prob = {test_probs[idx_zero, 0]:.5f} → yhat = {y_pred[idx_zero, 0]}")
    print(f"  Predicting a one  (index {idx_one}):  prob = {test_probs[idx_one,  0]:.5f} → yhat = {y_pred[idx_one,  0]}")

    # ── 8. Save Plots ─────────────────────────────────────────────────────────
    print("\n[Plots] Saving visualizations …")
    plot_loss_curve(history)
    plot_predictions(X_test, y_test, model, n=64)
    plot_confusion_matrix(y_test, y_pred)
    show_misclassified(X_test, y_test, y_pred)

    # ── 9. Save Model ─────────────────────────────────────────────────────────
    model.save("outputs/digit_classifier.keras")
    print("\n[Save] Model saved → outputs/digit_classifier.keras")

    print("\n" + "=" * 55)
    print("  Done! All outputs saved to the /outputs folder.")
    print("=" * 55)


if __name__ == "__main__":
    main()
