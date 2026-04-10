import json
from pathlib import Path
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
import joblib

from db import init_db, insert_alert

MODEL_PATH = Path("data/model/gesture_model.joblib")
LABELS_PATH = Path("app/labels.json")

CONF_THRESH = 0.80
STABLE_FRAMES = 10
COOLDOWN_SECONDS = 4

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def normalize_landmarks(landmarks):
    pts = np.array(landmarks, dtype=np.float32)
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale < 1e-6:
        scale = 1.0
    pts /= scale
    return pts.flatten()

def main():
    if not MODEL_PATH.exists():
        raise RuntimeError("Gesture model not found. Train first.")

    with open(LABELS_PATH, "r") as f:
        label_map = json.load(f)

    init_db()
    model = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    stable_count = 0
    last_label = None
    last_trigger_time = None

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            pred_label = "no_hand"
            conf = 0.0

            if res.multi_hand_landmarks:
                hand_lms = res.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                lm_list = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                feats = normalize_landmarks(lm_list).reshape(1, -1)

                probs = model.predict_proba(feats)[0]
                idx = int(np.argmax(probs))
                pred_label = model.classes_[idx]
                conf = float(probs[idx])

            if pred_label == last_label and conf >= CONF_THRESH:
                stable_count += 1
            else:
                stable_count = 0
            last_label = pred_label

            now = datetime.now()
            cooldown_ok = True
            if last_trigger_time is not None:
                cooldown_ok = (now - last_trigger_time).total_seconds() >= COOLDOWN_SECONDS

            info = label_map.get(pred_label, {"text": pred_label, "priority": "UNKNOWN"})
            text_out = info["text"]
            priority = info["priority"]

            triggered = False
            if pred_label in label_map and cooldown_ok and stable_count >= STABLE_FRAMES:
                ts = now.isoformat(timespec="seconds")
                insert_alert(ts, pred_label, text_out, priority, conf)
                last_trigger_time = now
                stable_count = 0
                triggered = True

            cv2.putText(frame, f"Pred: {pred_label} Conf: {conf:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"Text: {text_out}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"Priority: {priority}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            if triggered:
                cv2.putText(frame, "ALERT SENT!", (10, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)

            cv2.imshow("Gesture Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()