# Handwritten Digit Recognizer (Python + TensorFlow/Keras)

A GUI-based handwritten digit recognition project. It trains a Convolutional Neural Network (CNN) on the MNIST dataset, evaluates it using accuracy, precision and a confusion matrix, and provides a Tkinter drawing interface for user testing.

## Features
- MNIST dataset loaded through `tf.keras.datasets.mnist`
- CNN model built and trained with TensorFlow/Keras
- Evaluation on the separate MNIST test set:
  - Accuracy
  - Macro and weighted precision
  - Per-class precision/recall/F1 classification report
  - 10 × 10 confusion matrix printed in the terminal and saved as an image
- Tkinter GUI: draw a digit, predict it, see confidence, and clear the canvas
- Model saved in the native `.keras` format

## Requirements
- Python 3.10 or newer (a TensorFlow-supported Python version)
- Internet connection for the first MNIST download
- `pip`

## Setup (Windows)
Open Command Prompt in this project folder:

```bash
python -m venv venv
venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate
```bash
python train.py
```
The first run downloads MNIST. Training may take a few minutes depending on your computer. When complete, the project creates:

- `artifacts/mnist_digit_model.keras`
- `artifacts/confusion_matrix.png`

The terminal displays the evaluation metrics and confusion matrix.

## Launch the GUI
After training finishes:

```bash
python app.py
```

Draw one digit in the black canvas and click **Predict**. Click **Clear** to try another digit.

## Project structure
```text
handwritten_digit_recognizer/
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── artifacts/
    └── (created after training)
```

## How it works
1. MNIST provides 60,000 training images and 10,000 test images, each a 28×28 grayscale image.
2. Pixel values are normalized from 0–255 to 0–1.
3. A CNN learns visual patterns such as edges, curves and strokes.
4. The final softmax layer returns probabilities for digits 0 through 9.
5. The model is evaluated on the held-out test set.
6. The GUI converts the user's drawing to a 28×28 grayscale input and displays the most likely digit.

## Important notes
- The GUI requires a successfully trained model. Run `train.py` before `app.py`.
- The displayed confidence is the model's softmax score, not a guarantee that the prediction is correct.
- MNIST contains centered, white handwritten digits on a dark background. Unusual handwriting, very small strokes, or off-center drawings may reduce accuracy.
- This project reports macro and weighted precision because precision can be averaged across the ten digit classes in different ways.
