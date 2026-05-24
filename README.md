# Neural Networks for Handwritten Digit Recognition (Binary)

A Python project built as part of the **Machine Learning Specialization** (Course 2, Week 1) by Andrew Ng on Coursera.

In this project, a neural network is trained to recognize handwritten digits — specifically **0 and 1** — using TensorFlow and Keras.

---

## Problem Statement

Given a 20×20 grayscale image of a handwritten digit (either 0 or 1), predict which digit it is. Each image is "unrolled" into a 400-dimensional vector, making this a **binary classification** problem with 400 input features.

---

## Dataset

- **Source:** Subset of the [MNIST handwritten digit dataset](http://yann.lecun.com/exdb/mnist/)
- **File:** `data/handwritten_digits_0_1.csv`
- **Size:** 1,000 examples × 401 columns (1 label + 400 pixels)
- **Labels:** `0` = digit zero, `1` = digit one
- **Split:** 80% train / 20% test (stratified)

---

## Model Architecture

A 3-layer fully connected neural network with sigmoid activations, as specified in the assignment:

```
Input         →  400 features (20×20 pixel image)
Layer 1 (Dense)  →  25 units, sigmoid
Layer 2 (Dense)  →  15 units, sigmoid
Layer 3 (Dense)  →   1 unit,  sigmoid  ← binary output
```

| Layer  | Weight Shape | Bias Shape | Parameters |
|--------|-------------|------------|------------|
| Layer 1 | (400, 25)  | (25,)      | 10,025     |
| Layer 2 | (25, 15)   | (15,)      | 390        |
| Layer 3 | (15, 1)    | (1,)       | 16         |
| **Total** |           |            | **10,431** |

**Loss:** Binary Cross-Entropy  
**Optimizer:** Adam (lr = 0.001)  
**Epochs:** 20

---

## Project Structure

```
digit_recognition/
│
├── data/
│   └── handwritten_digits_0_1.csv   # Dataset
│
├── outputs/                         # Auto-created on run
│   ├── sample_digits.png            # Random grid of 64 digits
│   ├── loss_curve.png               # Training & validation loss
│   ├── predictions_grid.png         # Grid of predictions vs true labels
│   ├── confusion_matrix.png         # Confusion matrix on test set
│   ├── misclassified.png            # Misclassified examples
│   └── digit_classifier.keras       # Saved trained model
│
├── model.py          # Model architecture (build_model)
├── utils.py          # Data loading + all plotting helpers
├── train.py          # Main script — run this to train and evaluate
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Clone / download the project

```bash
git clone https://github.com/your-username/digit-recognition-nn.git
cd digit-recognition-nn
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate       # macOS / Linux
venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the training script

```bash
python train.py
```

All plots and the saved model will appear in the `outputs/` folder.

---

## Results

After 20 epochs of training the model achieves high accuracy on the test set. Sample outputs:

| Output | Description |
|--------|-------------|
| `sample_digits.png` | 64 randomly selected digits with true labels |
| `loss_curve.png` | Binary cross-entropy drops smoothly over 20 epochs |
| `predictions_grid.png` | Model predictions vs true labels on test images |
| `confusion_matrix.png` | Very few misclassifications on the held-out test set |
| `misclassified.png` | Examples where the model was wrong |

---

## Key Concepts Covered

- **Neural network forward propagation**
- **Dense layers and sigmoid activation**
- **Binary cross-entropy loss**
- **Adam optimizer**
- **Train / test split and evaluation**
- **TensorFlow / Keras Sequential API**

---

## Acknowledgements

This project is based on the programming assignment from:

> **Machine Learning Specialization** — Course 2: Advanced Learning Algorithms  
> Instructors: Andrew Ng, Geoff Ladwig, Aarti Bagul, Eddy Shyu  
> Platform: [Coursera](https://www.coursera.org/specializations/machine-learning-introduction)
