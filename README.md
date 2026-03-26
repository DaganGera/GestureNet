# GestureCanvas

Real-time air drawing on a virtual canvas using hand gestures detected through a webcam. A **custom CNN trained from scratch** (no pretrained weights, no transfer learning) classifies hand gestures every frame, and an OpenCV pipeline tracks hand position to draw trails on a canvas.

---

## Features

- Custom 3-block CNN (`GestureNet`) trained from scratch in PyTorch
- 10-class gesture recognition using the LeapGestRecog dataset
- Live webcam inference with side-by-side canvas display
- Gesture-controlled drawing: draw, erase, clear, and cycle colors
- Saves the best model checkpoint and training curves automatically

---

## Requirements

- Python 3.9+
- Webcam
- NVIDIA GPU (optional, but recommended for faster training)

---

## Installation

```bash
# 1. Clone / download this project
cd gesturenet

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

### GPU (CUDA) install — optional but faster

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python numpy matplotlib Pillow
```

---

## Dataset Setup

1. Download the **LeapGestRecog** dataset from Kaggle:
   - Dataset: [gti-upm/leapgestrecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog)
   - Place the extracted folder inside the project root.

2. After extraction the path should look like this:

```
gesturenet/
└── leapGestRecog/
    └── leapgestrecog/
        └── leapGestRecog/
            ├── 00/
            │   ├── 01_palm/
            │   │   ├── frame_00_01_0001.png
            │   │   └── ...
            │   ├── 02_l/
            │   └── ... (10 gesture folders)
            ├── 01/
            ├── ...
            └── 09/
```

> **Note:** There is an extra nested `leapGestRecog` folder inside the dataset root — the data loader automatically filters it out and only reads the subject folders (`00`–`09`).

The dataset contains **~20,000 grayscale images** across 10 subjects and 10 gesture classes.

---

## Training

```bash
python train.py
```

To specify a custom dataset path:

```bash
python train.py --data_root "path/to/leapGestRecog/leapgestrecog/leapGestRecog"
```

Training runs for **20 epochs** and saves the following to `results/`:

| File | Description |
|---|---|
| `best_model.pth` | Model weights with the best validation accuracy |
| `classes.json` | Ordered list of gesture class names |
| `training_curve.png` | Loss and accuracy plots |

**Expected accuracy:** 95%+ validation accuracy within 20 epochs.

Sample training output:
```
10:23:01 | INFO | Using device: cuda
10:23:02 | INFO | Loading dataset...
10:23:05 | INFO | Loaded 19981 samples across 10 classes
10:23:05 | INFO | Classes: ['01_palm', '02_l', ..., '10_down']
10:23:06 | INFO | Epoch  1/20 | train_loss=1.2341 train_acc=56.20% | val_loss=0.8123 val_acc=73.45%
...
10:31:22 | INFO | Training complete. Best val accuracy: 97.32%
```

---

## Running the Demo

After training, launch the live webcam demo:

```bash
python canvas_demo.py
```

### Gesture Controls

| Gesture | Action | Dataset class |
|---|---|---|
| Open palm | **DRAW** — draw a colored trail | `01_palm` |
| Index finger | **ERASE** — erase with a black circle (r=20px) | `06_index` |
| Thumbs up | **CLEAR** — wipe the entire canvas | `05_thumb` |
| OK sign | **CYCLE COLOR** — red → green → blue → yellow → purple | `07_ok` |
| Any other | **IDLE** — no action | — |

### Display Layout

```
+--------------------+--------------------+
|                    |                    |
|   Webcam feed      |   Drawing canvas   |
|   (with overlay)   |                    |
|                    |                    |
+--------------------+--------------------+
```

**Overlay info (top-left of webcam view):**
- Predicted gesture name
- Confidence %
- Active mode
- Current drawing color

**Press `Q`** to save the canvas to `results/my_drawing.png` and exit.

> **Tip:** The model was trained on images with hands against a plain dark background. For best demo results, use a dark background and ensure your hand is well-lit.

---

## Project Structure

```
gesturenet/
├── model/
│   ├── __init__.py
│   └── cnn.py              # GestureNet CNN architecture
├── data/
│   ├── __init__.py
│   └── loader.py           # Dataset loader and transforms
├── train.py                # Training loop with validation
├── canvas_demo.py          # Live webcam air drawing demo
├── requirements.txt
├── README.md
└── results/                # Created automatically during training
    ├── best_model.pth
    ├── classes.json
    ├── training_curve.png
    └── my_drawing.png
```

---

## CNN Architecture

`GestureNet` is a custom 3-block convolutional neural network:

```
Input: (B, 1, 64, 64)  — grayscale, normalized to [0, 1]
│
├── Conv Block 1: Conv2d(1→32, k=3, pad=1) → BN → ReLU → MaxPool(2)
│   Output: (B, 32, 32, 32)
│
├── Conv Block 2: Conv2d(32→64, k=3, pad=1) → BN → ReLU → MaxPool(2)
│   Output: (B, 64, 16, 16)
│
├── Conv Block 3: Conv2d(64→128, k=3, pad=1) → BN → ReLU → MaxPool(2)
│   Output: (B, 128, 8, 8)
│
├── Flatten → 8192
│
├── Linear(8192, 256) → ReLU → Dropout(0.5)
│
└── Linear(256, 10) → raw logits
```

**Total parameters:** ~2.19 million — all trained from scratch.

**Training config:**
- Optimizer: Adam (lr = 0.001)
- Loss: CrossEntropyLoss
- Epochs: 20
- Batch size: 32
- Train/Val split: 80% / 20%

---

## Testing Individual Modules

```bash
# Verify data loader
python data/loader.py
# Expected: ~19,981 samples, 10 classes, batch shape (32, 1, 64, 64)

# Verify model architecture
python model/cnn.py
# Expected: output shape (1, 10), ~2.19M parameters
```

---

## Troubleshooting

**Webcam not opening:**
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` or `2` in `canvas_demo.py`.

**Poor gesture recognition:**
- Use a plain dark background.
- Keep your hand inside the frame, centred, and well-lit.
- Make gestures clearly and hold them steady for 1–2 seconds.

**`FileNotFoundError` on best_model.pth:**
- You need to run `python train.py` before the demo.

**CUDA out of memory:**
- Reduce batch size in `data/loader.py` (change `batch_size=32` to `16`).

**Dataset path not found:**
- Pass the correct path explicitly: `python train.py --data_root "path/to/.../leapGestRecog"`.

---

## Constraints

- **No pretrained weights** — all parameters are learned from scratch.
- **No transfer learning** — torchvision model zoo is not used.
- **PyTorch only** — no TensorFlow or Keras.
