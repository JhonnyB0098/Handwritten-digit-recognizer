"""
Tkinter GUI for testing the trained MNIST digit recognizer.
Run train.py once before starting this application.
"""
import os
import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

MODEL_PATH = os.path.join("artifacts", "mnist_digit_model.keras")
CANVAS_SIZE = 280
BRUSH_WIDTH = 18

class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognizer")
        self.root.resizable(False, False)
        self.root.configure(bg="#edf2f7")

        if not os.path.exists(MODEL_PATH):
            messagebox.showerror(
                "Model not found",
                "The trained model was not found.\nPlease run 'python train.py' first."
            )
            root.destroy()
            return

        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
        except Exception as exc:
            messagebox.showerror("Model loading error", str(exc))
            root.destroy()
            return

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None

        tk.Label(
            root, text="HANDWRITTEN DIGIT RECOGNIZER",
            font=("Arial", 17, "bold"), bg="#edf2f7", fg="#1a365d"
        ).pack(pady=(15, 4))
        tk.Label(
            root, text="Draw a single digit (0–9) in the box",
            font=("Arial", 10), bg="#edf2f7", fg="#4a5568"
        ).pack(pady=(0, 10))

        self.canvas = tk.Canvas(
            root, width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg="black", cursor="cross", highlightthickness=2,
            highlightbackground="#718096"
        )
        self.canvas.pack(padx=20)
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)

        controls = tk.Frame(root, bg="#edf2f7")
        controls.pack(pady=12)
        tk.Button(
            controls, text="Predict", command=self.predict,
            font=("Arial", 11, "bold"), bg="#2563eb", fg="white",
            activebackground="#1d4ed8", width=12, relief="flat", padx=8, pady=7
        ).grid(row=0, column=0, padx=6)
        tk.Button(
            controls, text="Clear", command=self.clear,
            font=("Arial", 11, "bold"), bg="#e2e8f0", fg="#1a202c",
            width=12, relief="flat", padx=8, pady=7
        ).grid(row=0, column=1, padx=6)

        self.result_label = tk.Label(
            root, text="Prediction: —", font=("Arial", 18, "bold"),
            bg="#edf2f7", fg="#166534"
        )
        self.result_label.pack(pady=(4, 2))
        self.confidence_label = tk.Label(
            root, text="Confidence: —", font=("Arial", 11),
            bg="#edf2f7", fg="#4a5568"
        )
        self.confidence_label.pack(pady=(0, 15))

    def start_draw(self, event):
        self.last_x, self.last_y = event.x, event.y
        self.paint(event)

    def paint(self, event):
        x, y = event.x, event.y
        r = BRUSH_WIDTH // 2
        self.canvas.create_line(
            self.last_x if self.last_x is not None else x,
            self.last_y if self.last_y is not None else y,
            x, y, fill="white", width=BRUSH_WIDTH,
            capstyle=tk.ROUND, smooth=True
        )
        self.draw.line(
            (self.last_x if self.last_x is not None else x,
             self.last_y if self.last_y is not None else y, x, y),
            fill=255, width=BRUSH_WIDTH
        )
        self.draw.ellipse((x-r, y-r, x+r, y+r), fill=255)
        self.last_x, self.last_y = x, y

    def stop_draw(self, _event):
        self.last_x, self.last_y = None, None

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="Prediction: —")
        self.confidence_label.config(text="Confidence: —")

    def preprocess(self):
        # Crop to the drawn content, center it on a square, then resize to MNIST's 28x28.
        bbox = self.image.getbbox()
        if bbox is None:
            return None
        digit = self.image.crop(bbox)
        digit.thumbnail((190, 190))
        centered = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        centered.paste(digit, ((CANVAS_SIZE-digit.width)//2, (CANVAS_SIZE-digit.height)//2))
        small = centered.resize((28, 28), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        return arr.reshape(1, 28, 28, 1)

    def predict(self):
        processed = self.preprocess()
        if processed is None:
            messagebox.showinfo("Empty canvas", "Please draw a digit first.")
            return
        probabilities = self.model.predict(processed, verbose=0)[0]
        digit = int(np.argmax(probabilities))
        confidence = float(probabilities[digit]) * 100
        self.result_label.config(text=f"Prediction: {digit}")
        self.confidence_label.config(text=f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()
