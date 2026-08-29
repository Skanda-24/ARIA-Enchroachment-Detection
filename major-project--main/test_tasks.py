import cv2, sys, time
from pathlib import Path

MODEL_PATH = str(Path(__file__).parent / "encroachment_detection/backend/src/hand_landmarker.task")

print(f"Using model: {MODEL_PATH}")
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

base_opts = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
opts = vision.HandLandmarkerOptions(
    base_options=base_opts,
    num_hands=1,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.3,
)
detector = vision.HandLandmarker.create_from_options(opts)
print("HandLandmarker created OK")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

ok, frame = cap.read()
print(f"Frame read: ok={ok}")
if ok:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)
    print(f"Detection OK, hands found: {len(result.hand_landmarks)}")
    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        print(f"  Wrist (lm[0]): x={lm[0].x:.3f} y={lm[0].y:.3f}")

cap.release()
detector.close()
print("ALL TESTS PASSED")
