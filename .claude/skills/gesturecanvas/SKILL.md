---
name: gesturecanvas
description: "Skill for building GestureCanvas — a real-time air drawing app using a custom CNN trained from scratch in PyTorch. Use this skill whenever working on any file in the gesturenet/ project: the CNN architecture, dataset loading, training loop, or the OpenCV canvas demo. Also trigger when the user asks about gesture classification, LeapGestRecog dataset handling, webcam-based drawing, or debugging training/inference issues in this project. This skill contains architecture specs, dataset format details, gesture-to-action mappings, and step-by-step build instructions."
---

# GestureCanvas Build Skill

This skill guides the incremental construction of GestureCanvas — a real-time air drawing app powered by a custom CNN.

---

## Architecture Reference

### CNN: GestureNet

```
Input: (B, 1, 64, 64) — grayscale hand gesture image

Conv Block 1:
  Conv2d(in=1, out=32, kernel=3, padding=1)
  BatchNorm2d(32)
  ReLU()
  MaxPool2d(kernel=2, stride=2)          → (B, 32, 32, 32)

Conv Block 2:
  Conv2d(in=32, out=64, kernel=3, padding=1)
  BatchNorm2d(64)
  ReLU()
  MaxPool2d(kernel=2, stride=2)          → (B, 64, 16, 16)

Conv Block 3:
  Conv2d(in=64, out=128, kernel=3, padding=1)
  BatchNorm2d(128)
  ReLU()
  MaxPool2d(kernel=2, stride=2)          → (B, 128, 8, 8)

Flatten                                   → (B, 8192)
Linear(8192, 256)
ReLU()
Dropout(0.5)
Linear(256, 10)                           → (B, 10) raw logits
```

Spatial dimension math: `64 → 32 → 16 → 8` after three `MaxPool2d(2)` layers. The flatten size is `128 × 8 × 8 = 8192`. Getting this wrong is a common source of runtime crashes.

---

## Dataset: LeapGestRecog

**Source:** Kaggle — `gti-upm/leapgestrecog`

### Folder Structure
```
leapGestRecog/
├── 00/                      # Subject 00
│   ├── 01_palm/
│   │   ├── frame_00_01_0001.png
│   │   ├── frame_00_01_0002.png
│   │   └── ...
│   ├── 02_l/
│   ├── 03_fist/
│   ├── 04_fist_moved/
│   ├── 05_thumb/
│   ├── 06_index/
│   ├── 07_ok/
│   ├── 08_palm_moved/
│   ├── 09_c/
│   └── 10_down/
├── 01/
├── ...
└── 09/
```

### 10 Gesture Classes
| Index | Folder Name      | Gesture         |
|-------|------------------|-----------------|
| 0     | 01_palm          | Open palm       |
| 1     | 02_l             | L shape         |
| 2     | 03_fist          | Closed fist     |
| 3     | 04_fist_moved    | Moved fist      |
| 4     | 05_thumb         | Thumbs up       |
| 5     | 06_index         | Index finger    |
| 6     | 07_ok            | OK sign         |
| 7     | 08_palm_moved    | Moved palm      |
| 8     | 09_c             | C shape         |
| 9     | 10_down          | Pointing down   |

### Loading Strategy
- Walk all subject folders → collect all image paths with their gesture class label
- Use a custom `torch.utils.data.Dataset` class
- Transform: Resize(64,64) → Grayscale (if needed) → ToTensor → Normalize
- Images are already grayscale; load with `PIL` or `cv2` in grayscale mode
- Split: 80% train, 20% val via `random_split`
- DataLoader: batch_size=32, shuffle=True for train, shuffle=False for val

---

## Gesture-to-Action Mapping (canvas_demo.py)

| Predicted Class | Action         | Visual Behavior                          |
|-----------------|----------------|------------------------------------------|
| `01_palm`       | DRAW           | Track fingertip, draw colored trail      |
| `06_index`      | ERASE          | Black circle brush, radius 20px          |
| `05_ok`         | CLEAR          | Reset canvas to black                    |
| `07_space`      | CHANGE COLOR   | Cycle: red → green → blue → yellow → purple |
| All others      | NO ACTION      | Display label but don't affect canvas    |

Note: The class names come from folder names. Map using the string, not the index, because index order depends on sorting.

---

## Training Configuration

| Parameter        | Value              |
|------------------|--------------------|
| Epochs           | 20                 |
| Optimizer        | Adam               |
| Learning Rate    | 0.001              |
| Loss Function    | CrossEntropyLoss   |
| Best Model Save  | `results/best_model.pth` (by val accuracy) |
| Class Names Save | `results/classes.json`    |
| Curves Save      | `results/training_curve.png` |

The training curve plot should show 4 subplots or 2 dual-axis plots: train loss, val loss, train accuracy, val accuracy — all vs. epoch number.

---

## Canvas Demo Pipeline (canvas_demo.py)

```
1. Load model + class names
2. Open webcam (cv2.VideoCapture)
3. Per frame:
   a. Capture frame
   b. Extract ROI or use full frame
   c. Preprocess: resize to 64×64, grayscale, normalize, unsqueeze to (1,1,64,64)
   d. model.eval() + torch.no_grad() → forward pass
   e. softmax → top prediction + confidence
   f. Map prediction to action (draw/erase/clear/color change)
   g. If DRAW: track fingertip position (contour detection or skin detection),
      draw circle at tracked point on canvas
   h. If ERASE: draw black circle at tracked point
   i. If CLEAR: reset canvas
   j. If CHANGE COLOR: cycle to next color
   k. Compose display: side-by-side webcam | canvas
   l. Overlay text: gesture name, confidence, mode, color
   m. Show with cv2.imshow
4. On 'Q' press: save canvas to results/my_drawing.png, cleanup, exit
```

### Fingertip Tracking Approach
Use the **largest contour** method with skin-color detection in HSV space, or use a simulated approach where the center of the gesture ROI acts as the draw point. The simulated approach is simpler and works well for demos — note this in comments and README.

### Display Layout
```
+---------------------------+---------------------------+
|       WEBCAM FEED         |      DRAWING CANVAS       |
|                           |                           |
|  [Gesture: 01_palm]      |                           |
|  [Confidence: 97.3%]     |                           |
|  [Mode: DRAW]            |                           |
|  [Color: Blue]           |                           |
+---------------------------+---------------------------+
```

---

## File-by-File Build Checklist

When building each file, verify these before presenting to the user:

### data/loader.py
- [ ] Custom Dataset class handles nested subject/gesture folder structure
- [ ] Images loaded as grayscale, resized to 64×64
- [ ] Returns (image_tensor, label_index)
- [ ] Class names extracted from sorted folder names
- [ ] 80/20 split with random_split
- [ ] DataLoaders created with correct batch size and shuffle settings
- [ ] Standalone test block (`if __name__ == "__main__"`) that prints loader stats

### model/cnn.py
- [ ] Three conv blocks with exact channel progression: 1→32→64→128
- [ ] BatchNorm after each Conv2d
- [ ] MaxPool2d(2) after each block
- [ ] Flatten size is exactly 128*8*8 = 8192
- [ ] Dropout(0.5) in classifier
- [ ] Output is raw logits (10 classes), NO softmax
- [ ] Standalone test block with dummy input `torch.randn(1, 1, 64, 64)`

### train.py
- [ ] Imports loader and model from local packages
- [ ] Creates results/ directory if it doesn't exist
- [ ] Tracks best val accuracy, saves best model
- [ ] Saves class_names to JSON
- [ ] Generates matplotlib training curve with loss and accuracy
- [ ] Uses device detection (CUDA if available)
- [ ] Prints per-epoch metrics

### canvas_demo.py
- [ ] Loads model in eval mode with torch.no_grad for inference
- [ ] Correct preprocessing matching training transforms
- [ ] All 4 gesture actions implemented
- [ ] Side-by-side display working
- [ ] Text overlay for all status info
- [ ] Q key saves and exits cleanly
- [ ] Webcam released and windows destroyed on exit

---

## Debugging Tips

**"RuntimeError: mat1 and mat2 shapes cannot be multiplied"**
→ The flatten dimension doesn't match the first Linear layer. Print the tensor shape after the conv blocks to verify it's `(B, 128, 8, 8)`.

**Low validation accuracy (<80%) after 20 epochs**
→ Check that images are being normalized consistently. Verify the dataset isn't accidentally including non-image files. Try printing a few labels to confirm they're correct.

**Webcam shows black/frozen frame**
→ Try `cv2.VideoCapture(1)` instead of `0`. On Windows, some laptops need `cv2.CAP_DSHOW` flag: `cv2.VideoCapture(0, cv2.CAP_DSHOW)`.

**Canvas demo is slow/laggy**
→ Reduce the input resolution from webcam. Process every 2nd or 3rd frame for classification but keep drawing smooth.
