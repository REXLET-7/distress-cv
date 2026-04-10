import csv
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

OUT_CSV = Path("data/gestures.csv")
LABELS = ["breathing", "pain", "bleeding", "help", "safe"]

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def normalize_landmarks(landmarks):
    pts = np.array(landmarks, dtype=np.float32)
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale < 1e-6:
        scale = 1.0
    pts /= scale
    return pts.flatten().tolist()

def ensure_header():
    if OUT_CSV.exists():
        return
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    header = ["label"] + [f"f{i}" for i in range(63)]
    with open(OUT_CSV, "w", newline="") as f:
        csv.writer(f).writerow(header)

def main():
    ensure_header()

    print("Available labels:", LABELS)
    label = input("Enter label: ").strip()

    if label not in LABELS:
        print("Invalid label")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Webcam not opening")
        return

    print("\nPress S to save sample")
    print("Press Q to quit\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        saved = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                lm_list = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                features = normalize_landmarks(lm_list)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    with open(OUT_CSV, "a", newline="") as f:
                        csv.writer(f).writerow([label] + features)
                    saved += 1
                    print("Saved:", saved)
                elif key == ord('q'):
                    break
            else:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

            cv2.putText(frame, f"Label: {label} | Saved: {saved}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.imshow("Gesture Capture", frame)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()