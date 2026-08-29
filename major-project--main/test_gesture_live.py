"""Live test: opens a window showing camera feed with hand skeleton and gesture labels."""
import cv2, time, sys
from pathlib import Path
sys.path.insert(0, str(Path("c:/caira/encroachment_detection/backend/src")))
sys.path.insert(0, str(Path("c:/caira/encroachment_detection/backend")))

from gesture_detector import GestureDetector, MODEL_PATH
from queue import Queue

print(f"Model: {MODEL_PATH}")
print("Starting gesture test... (press Q or ESC to quit)")

det = GestureDetector()
q   = Queue()
det.add_listener(q)
det.start()

# Give camera 2 seconds to warm up
time.sleep(2.0)
if not det.is_running():
    print(f"FAILED: status={det.get_status()}")
    sys.exit(1)

print("Camera running — showing live window. Show your hand!")
last_gesture = ""
last_ts      = 0.0

while True:
    jpg = det.get_frame_jpg()
    if jpg:
        import numpy as np
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            # Show last gesture on screen
            while not q.empty():
                last_gesture = q.get_nowait()
                last_ts = time.time()

            if last_gesture and time.time() - last_ts < 1.5:
                cv2.putText(img, f"GESTURE: {last_gesture.upper()}", (6, img.shape[0]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)

            cv2.imshow("ARIA Gesture Test — press Q to quit", img)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q"), 27):  # Q or ESC
        break

det.stop()
cv2.destroyAllWindows()
print("Test complete.")
