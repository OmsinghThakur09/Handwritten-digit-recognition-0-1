"""
model.py
--------
Defines the 3-layer Neural Network using TensorFlow / Keras.

Architecture  (from Course 2, Week 1 assignment):
  Input  : 400 features  (20x20 pixel image unrolled)
  Layer 1: 25 units, sigmoid activation
  Layer 2: 15 units, sigmoid activation
  Layer 3:  1 unit,  sigmoid activation  (binary output)

Loss      : Binary Cross-Entropy
Optimizer : Adam (lr = 0.001)
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


def build_model():
    """
    Builds and returns the Keras Sequential model.

    Layer dimensions follow the assignment specification:
      W1: (400, 25),  b1: (25,)
      W2: (25,  15),  b2: (15,)
      W3: (15,   1),  b3: (1,)

    Returns:
        model (tf.keras.Sequential): Compiled model ready for training.
    """
    model = Sequential(
        [
            tf.keras.Input(shape=(400,)),               # 400 pixel inputs
            Dense(25, activation="sigmoid", name="layer1"),
            Dense(15, activation="sigmoid", name="layer2"),
            Dense(1,  activation="sigmoid", name="layer3"),
        ],
        name="digit_classifier",
    )

    model.compile(
        loss=tf.keras.losses.BinaryCrossentropy(),
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )

    return model


def print_weight_shapes(model):
    """
    Prints weight and bias shapes for each layer in the model.

    Args:
        model (tf.keras.Sequential): A built (compiled) Keras model.
    """
    print("\n--- Weight Shapes ---")
    for layer in model.layers:
        weights = layer.get_weights()
        if weights:
            W, b = weights
            print(f"  {layer.name}: W shape = {W.shape}, b shape = {b.shape}")
    print()
