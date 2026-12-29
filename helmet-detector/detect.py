import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
OV_MODEL = BASE_DIR / "models" / "best_openvino_model"
PT_MODEL = BASE_DIR / "models" / "best.pt"

# Prefer OpenVINO folder (if .xml is present) for faster Intel CPU inference
if OV_MODEL.exists() and any(OV_MODEL.glob("*.xml")):
    MODEL_PATH = OV_MODEL
else:
    MODEL_PATH = PT_MODEL

# 4-class mapping: 0: head, 1: helmet, 2: person, 3: hat
HEAD_CLASS_ID = 0
HELMET_CLASS_ID = 1
PERSON_CLASS_ID = 2
HAT_CLASS_ID = 3

DEFAULT_CONF = 0.60
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Colors in OpenCV BGR format (matching your web app)
GREEN_STROKE = (74, 163, 22)    # #16a34a
GREEN_PILL = (61, 128, 21)      # #15803d
RED_STROKE = (38, 38, 220)      # #dc2626
RED_PILL = (28, 28, 185)        # #b91c1c
AMBER_TEXT = (6, 119, 217)      # #d97706
WHITE = (255, 255, 255)


def overlaps_person(inner, person):
    """Return True if at least 30% of the inner box overlaps the padded person box."""
    ix1, iy1, ix2, iy2, _ = inner
    px1, py1, px2, py2, _ = person

    ph = py2 - py1
    p_top = max(0, py1 - ph * 0.15)

    ox1 = max(ix1, px1)
    oy1 = max(iy1, p_top)
    ox2 = min(ix2, px2)
    oy2 = min(iy2, py2)
    if ox2 <= ox1 or oy2 <= oy1:
        return False

    inter_area = (ox2 - ox1) * (oy2 - oy1)
    inner_area = (ix2 - ix1) * (iy2 - iy1)
    return inner_area > 0 and (inter_area / inner_area) >= 0.30


def draw_box(img, box, text, stroke_color, pill_color, thickness, font_scale):
    """Draw a labeled bounding box with its pill kept inside image edges."""
    h, w = img.shape[:2]
    x1, y1, x2, y2, _ = box
    cv2.rectangle(img, (x1, y1), (x2, y2), stroke_color, thickness)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_thick = max(1, round(font_scale * 2.5))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thick)

    pad_x = max(5, int(font_scale * 8))
    pad_y = max(4, int(font_scale * 6))
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    label_x = max(0, min(x1, w - box_w))
    label_y = y1 - box_h if y1 >= box_h else y1

    cv2.rectangle(img, (label_x, label_y), (label_x + box_w, label_y + box_h), pill_color, -1)
    cv2.putText(
        img,
        text,
        (label_x + pad_x, label_y + pad_y + th),
        font,
        font_scale,
        WHITE,
        text_thick,
        cv2.LINE_AA,
    )


def add_banner(img, verdict, verdict_color, conf, fps=None):
    """Place a dark header bar above the image so it never covers box labels."""
    h, w = img.shape[:2]
    banner_h = 64
    canvas_w = max(w, 560)

    canvas = np.full((h + banner_h, canvas_w, 3), (15, 23, 42), dtype=np.uint8)
    x_offset = (canvas_w - w) // 2
    canvas[banner_h : banner_h + h, x_offset : x_offset + w] = img

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        verdict,
        (12, 26),
        font,
        0.68,
        verdict_color,
        2,
        cv2.LINE_AA,
    )

    parts = [f"conf: {conf:.2f}"]
    if fps is not None:
        parts.insert(0, f"FPS: {fps:.1f}")
    parts.append("keys: +/- conf | s save | q quit")
    cv2.putText(
        canvas,
        " | ".join(parts),
        (12, 50),
        font,
        0.46,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def close_windows(window):
    """Close the OpenCV window and flush Qt GUI events on Ubuntu."""
    try:
        cv2.destroyWindow(window)
    except cv2.error:
        pass
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)


def is_window_open(window):
    """Return True if the OpenCV window is currently visible."""
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def detect_and_annotate(model, frame, conf):
    """Run inference: green boxes for helmet, red boxes for bare head, regular hat, or uncovered person."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    results = model.predict(frame, conf=conf, device="cpu", verbose=False)

    helmet_boxes = []
    head_boxes = []
    hat_boxes = []
    person_boxes = []

    for box in results[0].boxes:
        score = float(box.conf[0])
        cls_id = int(box.cls[0])
        fx1, fy1, fx2, fy2 = map(float, box.xyxy[0].tolist())
        x1 = max(0, min(w, int(fx1)))
        y1 = max(0, min(h, int(fy1)))
        x2 = max(0, min(w, int(fx2)))
        y2 = max(0, min(h, int(fy2)))
        if x2 <= x1 or y2 <= y1:
            continue

        entry = (x1, y1, x2, y2, score)
        if cls_id == HELMET_CLASS_ID:
            helmet_boxes.append(entry)
        elif cls_id == HEAD_CLASS_ID:
            head_boxes.append(entry)
        elif cls_id == HAT_CLASS_ID:
            hat_boxes.append(entry)
        elif cls_id == PERSON_CLASS_ID:
            person_boxes.append(entry)

    thickness = max(2, round(w / 240))
    font_scale = max(0.45, min(0.75, w / 900))

    heads = 0
    hats = 0
    uncovered = 0

    # 1. Red boxes for bare heads (no helmet)
    for box in head_boxes:
        heads += 1
        draw_box(
            annotated,
            box,
            f"No Helmet {int(box[4] * 100)}%",
            RED_STROKE,
            RED_PILL,
            thickness,
            font_scale,
        )

    # 2. Red boxes for regular hats/caps (class 3)
    for box in hat_boxes:
        hats += 1
        draw_box(
            annotated,
            box,
            f"Hat (No Helmet) {int(box[4] * 100)}%",
            RED_STROKE,
            RED_PILL,
            thickness,
            font_scale,
        )

    # 3. Red fallback boxes for persons with no matching helmet, head, or hat box
    covered_candidates = helmet_boxes + head_boxes + hat_boxes
    for person in person_boxes:
        if not any(overlaps_person(inner, person) for inner in covered_candidates):
            uncovered += 1
            draw_box(
                annotated,
                person,
                "No Helmet",
                RED_STROKE,
                RED_PILL,
                thickness,
                font_scale,
            )

    # 4. Green boxes for safety helmets (drawn last so they stay clearly visible)
    helmets = 0
    for box in helmet_boxes:
        helmets += 1
        draw_box(
            annotated,
            box,
            f"Helmet {int(box[4] * 100)}%",
            GREEN_STROKE,
            GREEN_PILL,
            thickness,
            font_scale,
        )

    no_helmets = heads + hats + uncovered

    if helmets > 0 and no_helmets == 0:
        verdict, color = f"Helmet Detected ({helmets})", (134, 239, 172)
    elif no_helmets > 0 and helmets == 0:
        if hats > 0 and heads == 0 and uncovered == 0:
            verdict, color = f"No Helmet - Hat Detected ({hats})", (130, 130, 255)
        else:
            verdict, color = f"No Helmet Detected ({no_helmets})", (130, 130, 255)
    elif helmets > 0 and no_helmets > 0:
        verdict, color = f"Mixed: {helmets} Helmet, {no_helmets} No Helmet", AMBER_TEXT
    else:
        verdict, color = f"No Detection (above conf {conf:.2f})", (203, 213, 225)

    return annotated, verdict, color, helmets, hats, heads, uncovered


def run_image(model, img_path, conf):
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    # Scale oversized phone photos down to fit comfortably on a laptop screen
    h, w = frame.shape[:2]
    scale = min(1.0, 1280 / w, 760 / h)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    window = "Safety Helmet Detector"
    window_visible = False

    try:
        while True:
            annotated, verdict, color, helmets, hats, heads, uncovered = detect_and_annotate(
                model, frame, conf
            )
            display = add_banner(annotated, verdict, color, conf)
            print(
                f"{img_path.name} | conf={conf:.2f} | "
                f"Helmet={helmets} | Hat={hats} | BareHead={heads} | Uncovered={uncovered}"
            )

            cv2.imshow(window, display)
            while True:
                key = cv2.waitKey(50) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    return
                if key in (ord("s"), ord("S")):
                    out_path = BASE_DIR / f"result_{img_path.stem}.jpg"
                    cv2.imwrite(str(out_path), display)
                    print(f"Saved result to: {out_path}")
                elif key in (ord("+"), ord("=")):
                    conf = min(0.95, round(conf + 0.05, 2))
                    break
                elif key in (ord("-"), ord("_")):
                    conf = max(0.15, round(conf - 0.05, 2))
                    break

                if is_window_open(window):
                    window_visible = True
                elif window_visible:
                    return
    finally:
        close_windows(window)


def run_stream(model, source, conf):
    cap = cv2.VideoCapture(source)
    if source == 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    window = "Safety Helmet Detector"
    window_visible = False
    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, verdict, color, _, _, _, _ = detect_and_annotate(model, frame, conf)
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-5)
            prev_time = now

            display = add_banner(annotated, verdict, color, conf, fps=fps)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                out_path = BASE_DIR / f"snapshot_{int(time.time())}.jpg"
                cv2.imwrite(str(out_path), display)
                print(f"Saved snapshot to: {out_path}")
            elif key in (ord("+"), ord("=")):
                conf = min(0.95, round(conf + 0.05, 2))
            elif key in (ord("-"), ord("_")):
                conf = max(0.15, round(conf - 0.05, 2))

            if is_window_open(window):
                window_visible = True
            elif window_visible:
                break
    finally:
        cap.release()
        close_windows(window)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model found. Expected {OV_MODEL} or {PT_MODEL}."
        )

    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH), task="detect")
    print("Model classes:", model.names)

    if len(sys.argv) == 1:
        run_stream(model, 0, DEFAULT_CONF)
        return

    arg = sys.argv[1]
    if arg.isdigit():
        run_stream(model, int(arg), DEFAULT_CONF)
        return

    path = Path(arg)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() in IMAGE_EXTS:
        run_image(model, path, DEFAULT_CONF)
    else:
        run_stream(model, str(path), DEFAULT_CONF)


if __name__ == "__main__":
    main()