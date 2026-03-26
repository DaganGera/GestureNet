# GestureCanvas — Claude Code Project Instructions

## Project Overview

GestureCanvas is a real-time air drawing application where users draw on a virtual canvas using finger gestures detected via webcam. A **custom CNN** (trained from scratch, no pretrained weights, no transfer learning) classifies hand gestures every frame, and an OpenCV pipeline tracks fingertip position to draw trails on a canvas.

**Dataset:** LeapGestRecog from Kaggle (`gti-upm/leapgestrecog`)
**OS:** Windows
**Framework:** PyTorch (no pretrained models, no torchvision model zoo)

---

## Critical Constraints

- **NO pretrained weights.** Every parameter is learned from scratch.
- **NO transfer learning.** Do not import any model from torchvision.models or similar.
- **NO torchvision model zoo.** Only use torchvision.transforms and torchvision.datasets utilities if needed — never pretrained architectures.
- **PyTorch only** for the neural network. Do not use TensorFlow/Keras.
- All training artifacts save to the `results/` directory.
- The user is on **Windows** — use `os.path.join()` or `pathlib.Path` for all file paths. Avoid hardcoded `/` separators.

---

## Project Structure

```
gesturenet/
├── model/
│   ├── __init__.py
│   └── cnn.py              # Custom CNN architecture (GestureNet)
├── data/
│   ├── __init__.py
│   └── loader.py           # Dataset loader and transforms
├── train.py                # Training loop with validation
├── canvas_demo.py          # Live webcam air drawing demo
├── results/                # Saved model, plots, drawings
│   ├── best_model.pth
│   ├── classes.json
│   ├── training_curve.png
│   └── my_drawing.png
├── requirements.txt
└── README.md
```

---

## Build Order (STRICT — one file at a time)

Build each file in this exact order. **Stop after each file and wait for the user to confirm before proceeding.** The user wants to test each step individually.

### Step 1: Scaffold
Create the folder structure, empty `__init__.py` files, and `requirements.txt`.

### Step 2: `data/loader.py`
- Load LeapGestRecog dataset from a local path (user will download from Kaggle)
- Expect folder structure: `leapGestRecog/{subject}/{gesture_class}/frame_*.png`
- Grayscale images resized to 64×64
- Normalize to [0, 1]
- 80/20 train/val split using `torch.utils.data.random_split`
- Batch size 32, shuffle train, no shuffle val
- Return: train_loader, val_loader, class_names (list of 10 gesture labels)

### Step 3: `model/cnn.py`
- Class name: `GestureNet`
- Input: `(batch, 1, 64, 64)`
- Conv Block 1: `Conv2d(1, 32, 3, padding=1)` → `BatchNorm2d(32)` → `ReLU` → `MaxPool2d(2)`
- Conv Block 2: `Conv2d(32, 64, 3, padding=1)` → `BatchNorm2d(64)` → `ReLU` → `MaxPool2d(2)`
- Conv Block 3: `Conv2d(64, 128, 3, padding=1)` → `BatchNorm2d(128)` → `ReLU` → `MaxPool2d(2)`
- Flatten → `Linear(128*8*8, 256)` → `ReLU` → `Dropout(0.5)`
- `Linear(256, 10)` → raw logits (no softmax — CrossEntropyLoss handles it)

### Step 4: `train.py`
- 20 epochs, Adam optimizer, lr=0.001, CrossEntropyLoss
- Track train loss, train accuracy, val loss, val accuracy per epoch
- Save best model (by val accuracy) to `results/best_model.pth`
- Save class names to `results/classes.json`
- Generate and save loss/accuracy curves to `results/training_curve.png`
- Print epoch-by-epoch progress with metrics

### Step 5: `canvas_demo.py`
- Load saved model from `results/best_model.pth` and classes from `results/classes.json`
- Open webcam feed via OpenCV
- Each frame: preprocess ROI → run through model → get predicted gesture + confidence
- Gesture-to-action mapping:
  - `01_palm` → DRAW mode (tracks fingertip, draws colored trail)
  - `06_index` → ERASE mode (black brush, radius 20px)
  - `05_ok` → CLEAR entire canvas
  - `07_space` → CYCLE COLOR (red → green → blue → yellow → purple)
- Side-by-side display: webcam feed (left) | drawing canvas (right)
- Overlay: gesture label + confidence %, active mode, current color
- Press `Q` → save canvas to `results/my_drawing.png` and exit

### Step 6: `README.md`
Write comprehensive documentation covering setup, dataset download, training, and demo usage.

---

## Code Style

- Use type hints for all function signatures.
- Add docstrings to every class and public function.
- Use `logging` module instead of bare `print()` for train.py (print is OK in demo).
- Keep imports organized: stdlib → third-party → local.
- Every file should be runnable standalone for testing where appropriate.

---

## Testing Guidance

- `data/loader.py`: User will verify by printing `len(train_loader)`, `len(val_loader)`, and `class_names`.
- `model/cnn.py`: User will verify with a dummy forward pass: `model(torch.randn(1, 1, 64, 64))`.
- `train.py`: User will run a full training and check `results/` for outputs.
- `canvas_demo.py`: User will test with webcam after training completes.

---

## Common Pitfalls to Avoid

1. **Don't flatten to the wrong size.** After three MaxPool2d(2) layers on 64×64 input: 64→32→16→8. So flatten size = 128 × 8 × 8 = 8192.
2. **Don't apply softmax before CrossEntropyLoss.** CrossEntropyLoss expects raw logits.
3. **Don't forget `model.eval()` and `torch.no_grad()` during inference** in canvas_demo.py.
4. **Don't assume webcam index.** Default to `cv2.VideoCapture(0)` but mention how to change it.
5. **Windows path separators.** Use `pathlib.Path` or `os.path.join`.
6. **Dataset path flexibility.** Let the user specify the dataset root path via a variable or argument, don't hardcode it.
