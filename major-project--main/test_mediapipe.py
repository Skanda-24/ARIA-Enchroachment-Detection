import cv2, sys, time
print("Testing mediapipe...")
try:
    import mediapipe as mp
    print(f"  mediapipe version: {mp.__version__}")
    mp_hands = mp.solutions.hands
    print("  mp.solutions.hands OK")
    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5) as hands:
        print("  Hands context OK")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        ok, frame = cap.read()
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            print(f"  Frame processed OK, hands detected: {res.multi_hand_landmarks is not None}")
        cap.release()
    print("MEDIAPIPE TEST PASSED")
except Exception as e:
    print(f"MEDIAPIPE ERROR: {e}")
    import traceback; traceback.print_exc()
