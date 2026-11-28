"""
Train a CNN handwritten digit recognizer on the MNIST dataset.
Run: python train.py
"""
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

os.makedirs("artifacts", exist_ok=True)
MODEL_PATH = os.path.join("artifacts", "mnist_digit_model.keras")

def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalize pixel values to [0, 1] and add the channel dimension.
    x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]
    x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]

    model = build_model()
    model.summary()

    print("\nTraining model...")
    model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )

    print("\nEvaluating on the untouched MNIST test set...")
    probabilities = model.predict(x_test, batch_size=256, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_test, predictions)
    precision_macro = precision_score(y_test, predictions, average="macro", zero_division=0)
    precision_weighted = precision_score(y_test, predictions, average="weighted", zero_division=0)

    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy:          {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro precision:   {precision_macro:.4f}")
    print(f"Weighted precision:{precision_weighted:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, digits=4, zero_division=0))

    cm = confusion_matrix(y_test, predictions)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("MNIST Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join("artifacts", "confusion_matrix.png"), dpi=160)
    plt.close()

    model.save(MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")
    print("Saved confusion matrix to: artifacts/confusion_matrix.png")
    print("Training complete. Start the GUI with: python app.py")

if __name__ == "__main__":
    main()
