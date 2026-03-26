# GestureCanvas — Setup Guide

## Prerequisites

### 1. Install Claude Code

Claude Code is a command-line tool for agentic coding. Install it globally via npm:

```bash
npm install -g @anthropic-ai/claude-code
```

> Requires **Node.js v18+**. Download from https://nodejs.org if needed.
> For the latest install instructions, see: https://docs.anthropic.com/en/docs/claude-code/overview

### 2. Install Python Dependencies

Make sure you have **Python 3.9+** installed. Then:

```bash
pip install torch torchvision opencv-python matplotlib scikit-learn Pillow numpy
```

Or use the `requirements.txt` (created in Step 1 of the build):

```bash
pip install -r requirements.txt
```

> **GPU users (recommended):** Install PyTorch with CUDA support from https://pytorch.org/get-started/locally/
> Example for CUDA 12.1:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 3. Download the Dataset

1. Go to: https://www.kaggle.com/datasets/gti-upm/leapgestrecog
2. Download and extract the zip
3. Place the `leapGestRecog/` folder at the project root (or anywhere — you'll set the path in `data/loader.py`)

Expected structure after extraction:
```
leapGestRecog/
├── 00/
│   ├── 01_palm/
│   ├── 02_l/
│   ├── ...
│   └── 10_down/
├── 01/
├── ...
└── 09/
```

---

## Project Setup

### Create the project folder

```bash
mkdir gesturenet
cd gesturenet
```

### Place the Claude Code configuration files

Copy these files into your project:

```
gesturenet/
├── CLAUDE.md                                  # ← Project instructions for Claude Code
├── .claude/
│   └── skills/
│       └── gesturecanvas/
│           └── SKILL.md                       # ← Custom project skill
├── model/
├── data/
├── results/
├── train.py
├── canvas_demo.py
├── requirements.txt
└── README.md
```

### Launch Claude Code

From inside the `gesturenet/` directory:

```bash
claude
```

Claude Code will automatically read `CLAUDE.md` and have access to the custom skill.

---

## Build Workflow with Claude Code

Once Claude Code is running, follow this conversation flow. Each step builds one file, and you test it before moving to the next.

### Step 1 — Scaffold

**You say:**
> Create the project folder structure, __init__.py files, and requirements.txt as specified in CLAUDE.md.

**Test:** Verify the folder structure looks correct.

### Step 2 — data/loader.py

**You say:**
> Build data/loader.py. My dataset is at `C:\Users\<you>\path\to\leapGestRecog`. Stop after this file.

**Test:**
```bash
python -m data.loader
```
Should print train/val loader sizes and class names.

### Step 3 — model/cnn.py

**You say:**
> Build model/cnn.py — the GestureNet CNN. Stop after this file.

**Test:**
```bash
python -m model.cnn
```
Should print the model summary and a successful dummy forward pass.

### Step 4 — train.py

**You say:**
> Build train.py — the full training loop. Stop after this file.

**Test:**
```bash
python train.py
```
Should train for 20 epochs and generate files in `results/`.

### Step 5 — canvas_demo.py

**You say:**
> Build canvas_demo.py — the live webcam air drawing demo. Stop after this file.

**Test:**
```bash
python canvas_demo.py
```
Should open a side-by-side webcam + canvas window.

### Step 6 — README.md

**You say:**
> Write README.md with full project documentation.

---

## Tips for Working with Claude Code

1. **Be explicit about paths.** Always tell Claude Code your actual dataset path on Windows.

2. **Test incrementally.** The CLAUDE.md is configured to make Claude Code stop after each file. Don't skip testing.

3. **If something fails,** paste the full error traceback into Claude Code — it will fix it.

4. **To resume a session,** just run `claude` again in the project directory. It picks up CLAUDE.md automatically.

5. **Custom skill is auto-loaded.** The `.claude/skills/gesturecanvas/SKILL.md` file gives Claude Code deep knowledge of the architecture, dataset format, and gesture mappings so it doesn't hallucinate wrong values.

---

## Quick Reference: File Purpose

| File | Purpose |
|------|---------|
| `CLAUDE.md` | Project-level instructions that Claude Code reads automatically. Defines constraints (no pretrained weights), build order, code style, and testing steps. |
| `.claude/skills/gesturecanvas/SKILL.md` | Deep reference skill with CNN architecture dimensions, dataset folder structure, gesture-action mappings, demo pipeline, and debugging tips. |
| `requirements.txt` | Python dependencies |
| `data/loader.py` | Dataset loading and preprocessing |
| `model/cnn.py` | GestureNet CNN architecture |
| `train.py` | Training loop |
| `canvas_demo.py` | Live webcam demo |
| `README.md` | Project documentation |
