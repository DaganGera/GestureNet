"""
GestureCanvas — live webcam air-drawing demo.

Loads the trained GestureNet model and uses hand gesture classification
to control a virtual canvas in real time.

HOW TO USE:
    Place your hand inside the GREEN BOX shown on the webcam feed.
    The model only looks at that region, so keep your hand there.

Gesture-to-action mapping (actual dataset class names):
    01_palm   -> DRAW   — hand centroid inside ROI draws a colored trail
    06_index  -> ERASE  — erases with a black circle (radius 20 px)
    05_thumb  -> CLEAR  — wipes the entire canvas
    07_ok     -> COLOR  — cycles through 5 colors (with cooldown)
    (any other gesture)  -> IDLE — no drawing action

Display:
    Side-by-side window: webcam feed (left) | canvas (right)
    Green box on webcam = hand ROI region
    Overlay: gesture label, confidence %, active mode, current color

Controls:
    Q — save canvas to results/my_drawing.png and exit
"""

import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model.cnn import GestureNet

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).resolve().parent / "results"
MODEL_PATH = RESULTS_DIR / "best_model.pth"
CLASSES_PATH = RESULTS_DIR / "classes.json"
SAVE_PATH = RESULTS_DIR / "my_drawing.png"

# ---------------------------------------------------------------------------
# Gesture → action mapping
# ---------------------------------------------------------------------------
GESTURE_ACTIONS = {
    "01_palm": "DRAW",
    "06_index": "ERASE",
    "05_thumb": "CLEAR",
    "07_ok": "COLOR",
}

# ---------------------------------------------------------------------------
# Color palette (BGR)
# ---------------------------------------------------------------------------
COLORS: List[Tuple[int, int, int]] = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (128, 0, 128),
]
COLOR_NAMES: List[str] = ["Red", "Green", "Blue", "Yellow", "Purple"]

# ---------------------------------------------------------------------------
# ROI config  — green box in top-right of webcam frame
# ---------------------------------------------------------------------------
ROI_SIZE = 280          # square side length in pixels
ROI_MARGIN = 20         # gap from frame edges


def get_roi(frame: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) for the hand ROI box (top-right corner)."""
    h, w = frame.shape[:2]
    x2 = w - ROI_MARGIN
    y2 = ROI_MARGIN + ROI_SIZE
    x1 = x2 - ROI_SIZE
    y1 = ROI_MARGIN
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def load_model(
    model_path: Path,
    classes_path: Path,
    device: torch.device,
) -> Tuple[GestureNet, List[str]]:
    """Load trained GestureNet and class names from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. Run train.py first."
        )
    if not classes_path.exists():
        raise FileNotFoundError(
            f"Class list not found at '{classes_path}'. Run train.py first."
        )
    with open(classes_path) as f:
        class_names: List[str] = json.load(f)

    model = GestureNet(num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"[INFO] Model loaded | classes: {class_names}")
    return model, class_names


def preprocess_roi(roi_crop: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert a cropped ROI (BGR) to a model-ready (1,1,64,64) tensor."""
    gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float() / 255.0
    return tensor.unsqueeze(0).unsqueeze(0).to(device)


def predict(
    model: GestureNet,
    tensor: torch.Tensor,
    class_names: List[str],
) -> Tuple[str, float]:
    """Return (class_name, confidence_percent) for one input tensor."""
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)
        conf, idx = probs.max(1)
    return class_names[idx.item()], conf.item() * 100.0


# ---------------------------------------------------------------------------
# Hand tracking — skin color in HSV (works on normal cameras)
# ---------------------------------------------------------------------------

def get_hand_centroid_in_roi(
    roi_crop: np.ndarray,
) -> Optional[Tuple[int, int]]:
    """Detect the hand centroid inside the ROI using skin-color segmentation.

    Args:
        roi_crop: BGR crop of the hand ROI region.

    Returns:
        (cx, cy) in ROI-local coordinates, or None if no hand found.
    """
    hsv = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2HSV)

    # Skin color range in HSV — covers most skin tones under normal lighting
    lower1 = np.array([0,  30,  60], dtype=np.uint8)
    upper1 = np.array([20, 150, 255], dtype=np.uint8)
    lower2 = np.array([160, 30,  60], dtype=np.uint8)
    upper2 = np.array([180, 150, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 1000:
        return None

    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return cx, cy


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------

def draw_overlay(
    frame: np.ndarray,
    gesture: str,
    confidence: float,
    mode: str,
    color_name: str,
    roi: Tuple[int, int, int, int],
    hand_pt: Optional[Tuple[int, int]],
) -> None:
    """Render ROI box, status text, and hand dot onto the webcam frame."""
    x1, y1, x2, y2 = roi

    # ROI box color: green normally, blue when DRAW, red when ERASE
    box_color = (0, 255, 0)
    if mode == "DRAW":
        box_color = (255, 200, 0)
    elif mode == "ERASE":
        box_color = (0, 0, 255)

    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
    cv2.putText(frame, "Hand here", (x1 + 5, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 1, cv2.LINE_AA)

    # Hand centroid dot inside ROI
    if hand_pt is not None:
        abs_pt = (x1 + hand_pt[0], y1 + hand_pt[1])
        cv2.circle(frame, abs_pt, 8, (0, 255, 255), -1)

    # Status overlay (top-left)
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        f"Gesture : {gesture}",
        f"Conf    : {confidence:.1f}%",
        f"Mode    : {mode}",
        f"Color   : {color_name}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 30 + i * 28), font, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.putText(frame, "Press Q to save & quit",
                (10, frame.shape[0] - 10), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the live GestureCanvas demo."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    model, class_names = load_model(MODEL_PATH, CLASSES_PATH, device)

    cap = cv2.VideoCapture("http://192.168.29.160:8080/video")
    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open stream at http://192.168.29.160:8080/video — "
            "ensure IP Webcam app is running and on the same Wi-Fi."
        )

    ret, sample_frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read a frame from the stream.")

    h, w = sample_frame.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # State
    color_idx = 0
    mode = "IDLE"
    prev_canvas_pt: Optional[Tuple[int, int]] = None
    color_cooldown = 0
    COLOR_COOLDOWN_FRAMES = 20

    print("[INFO] GestureCanvas running. Place your hand in the GREEN BOX.")
    print("[INFO] Press Q to save canvas and quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed — skipping.")
            continue

        frame = cv2.flip(frame, 1)
        roi = get_roi(frame)
        x1, y1, x2, y2 = roi

        # Crop ROI and run inference on it
        roi_crop = frame[y1:y2, x1:x2].copy()
        tensor = preprocess_roi(roi_crop, device)
        gesture, confidence = predict(model, tensor, class_names)
        action = GESTURE_ACTIONS.get(gesture, "IDLE")

        # Detect hand position inside ROI
        hand_local = get_hand_centroid_in_roi(roi_crop)

        # Convert ROI-local centroid → canvas coordinates
        canvas_pt: Optional[Tuple[int, int]] = None
        if hand_local is not None:
            # Map ROI local (0..ROI_SIZE) → canvas (0..w, 0..h)
            cx_canvas = int(hand_local[0] / ROI_SIZE * w)
            cy_canvas = int(hand_local[1] / ROI_SIZE * h)
            canvas_pt = (cx_canvas, cy_canvas)

        # Cooldown tick
        if color_cooldown > 0:
            color_cooldown -= 1

        # Actions
        if action == "DRAW":
            mode = "DRAW"
            if canvas_pt and prev_canvas_pt:
                cv2.line(canvas, prev_canvas_pt, canvas_pt, COLORS[color_idx], thickness=4)
            prev_canvas_pt = canvas_pt

        elif action == "ERASE":
            mode = "ERASE"
            if canvas_pt:
                cv2.circle(canvas, canvas_pt, radius=25, color=(0, 0, 0), thickness=-1)
            prev_canvas_pt = None

        elif action == "CLEAR":
            mode = "CLEAR"
            canvas[:] = 0
            prev_canvas_pt = None

        elif action == "COLOR":
            mode = "COLOR"
            if color_cooldown == 0:
                color_idx = (color_idx + 1) % len(COLORS)
                color_cooldown = COLOR_COOLDOWN_FRAMES
            prev_canvas_pt = None

        else:
            mode = "IDLE"
            prev_canvas_pt = None

        # Draw canvas draw-point indicator
        if canvas_pt and action in ("DRAW", "ERASE"):
            dot_color = COLORS[color_idx] if action == "DRAW" else (60, 60, 60)
            cv2.circle(canvas, canvas_pt, 6, dot_color, -1)

        # Overlay on webcam frame
        draw_overlay(frame, gesture, confidence, mode, COLOR_NAMES[color_idx],
                     roi, hand_local)

        # Color swatch on canvas
        cv2.rectangle(canvas, (w - 45, 10), (w - 10, 45), COLORS[color_idx], -1)

        # Side-by-side
        combined = np.hstack([frame, canvas])
        cv2.imshow("GestureCanvas  |  webcam (left)   canvas (right)", combined)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(SAVE_PATH), canvas)
            print(f"[INFO] Canvas saved to '{SAVE_PATH}'")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
