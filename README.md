# Safety Helmet Detection — Running `detect.py`

`detect.py` runs a 4-class **YOLO26n** safety helmet detector locally on your CPU using **OpenCV** and **OpenVINO** (with a PyTorch `.pt` fallback). It works on live webcams, single images, and video files, separating **safety helmets** from **regular hats/caps** and **bare heads**.

## Folder Structure

```text
helmet-detector/
├── detect.py
├── index.html
├── about.html
├── README.md
└── models/
    ├── best.pt
    ├── best.onnx
    └── best_openvino_model/
        ├── *.xml
        ├── *.bin
        └── metadata.yaml
```

On startup, `detect.py` checks `models/best_openvino_model/` first (if an `.xml` file is present) for faster Intel CPU inference. Otherwise, it falls back to `models/best.pt`.

## 1. First-Time Setup (Ubuntu / Linux)

Open a terminal inside the project folder, create a Python virtual environment, and install the required packages:

```bash
cd helmet-detector
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install ultralytics openvino opencv-python
```

If you cloned the repository from GitHub first:

```bash
git clone [https://github.com/nahi-t/helmet-detector.git](https://github.com/nahi-t/helmet-detector.git)
cd helmet-detector
```

## 2. How to Run `detect.py`

Always activate the virtual environment before running the script:

```bash
cd helmet-detector
source venv/bin/activate
```

Then choose a mode (passed as a positional argument—no flags needed):

### Live Webcam (Default)

Uses camera index `0` at `640×480`:

```bash
python3 detect.py
```

To use an external/secondary webcam, pass its index number:

```bash
python3 detect.py 2
```

### Single Image

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`. Large photos are scaled down automatically to fit within `1280×760` on screen.

```bash
# Image inside the helmet-detector folder
python3 detect.py images.jpeg

# Image in another folder
python3 detect.py ~/Downloads/images.jpeg

# File path containing spaces (wrap in quotes)
python3 detect.py "$HOME/Downloads/helmet test.jpg"
```

### Video File

```bash
python3 detect.py sample.mp4
```

## 3. Keyboard Controls

Click inside the **Safety Helmet Detector** window first so it receives key presses:

| Key | Action |
|---|---|
| `+` or `=` | Increase confidence threshold by `0.05` (max `0.95`) |
| `-` or `_` | Decrease confidence threshold by `0.05` (min `0.15`) |
| `s` or `S` | Save the annotated output (`result_<image>.jpg` or `snapshot_<timestamp>.jpg`) in the same folder as `detect.py` |
| `q`, `Q`, or `Esc` | Close the window and exit |
| Window `X` button | Close the window and exit |

If the terminal is focused or a window freezes, press `Ctrl + C` inside the terminal.

## 4. Detection Classes & Bounding Boxes

The model uses four classes, starting at a default confidence threshold of **`0.60`**:

| Class ID | Label | Box Color | Displayed Tag |
|---|---|---|---|
| `1` | `helmet` | Green | `Helmet XX%` |
| `3` | `hat` | Red | `Hat (No Helmet) XX%` |
| `0` | `head` | Red | `No Helmet XX%` |
| `2` | `person` | Red (fallback) | `No Helmet` (drawn only when no `helmet`, `head`, or `hat` box overlaps the person by at least 30%) |

The header bar above the frame displays the overall status (`Helmet Detected`, `No Helmet - Hat Detected`, `No Helmet Detected`, `Mixed`, or `No Detection`), the active confidence threshold, FPS (for webcam/video), and shortcut keys.

## 5. Adjusting the Confidence Threshold

* **`0.15 – 0.45` (Low):** Catches distant, angled, or dim helmets and hats, with more uncertain detections.
* **`0.50 – 0.75` (Balanced):** Good starting range (`0.60` default) for separating clear helmets, regular hats, and bare heads.
* **`0.80 – 0.95` (Strict):** Keeps only very high-scoring boxes and may hide real helmets in dim light or side views.

## 6. Troubleshooting

* **`FileNotFoundError: File not found: images.jpeg`**
  The file is not in your current working directory. Find its path with `find ~ -maxdepth 3 -iname "image*" 2>/dev/null`, then pass the full path (for example, `python3 detect.py ~/Downloads/images.jpeg`) or copy it into `helmet-detector/`.
* **`No Detection (above conf 0.60)`**
  No boxes reached the current confidence threshold. Press `-` inside the window to lower it and check the scores.
* **Pressing `q` does not close the window**
  Click directly on the **Safety Helmet Detector** image window so it has focus, then press `q` or `Esc`. Use `Ctrl + C` in the terminal if it stays unresponsive.
* **`No model found`**
  Confirm that `models/best_openvino_model/` (containing an `.xml` file) or `models/best.pt` exists inside `helmet-detector/`.
* **`Could not open source: 0`**
  Check that your webcam is connected and not used by another app, or try another index such as `python3 detect.py 1` or `python3 detect.py 2`.

## Team

Fourth-year Computer Science group 2 — Dire Dawa University:
* Nahom Ketema (`RMD 1872`)
* Beza Gezahegn (`RMD 2812`)
* Ephrem Dejene (`DDU 1600228`)
* Elroe Mekonnen (`RMD 827`)
* Elham Yimam    (`RMD817`)
*Eskedar nigussie(`RMD 827`)