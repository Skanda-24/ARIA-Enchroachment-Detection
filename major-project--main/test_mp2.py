import mediapipe as mp, cv2, sys

# Test new Tasks API
print("Testing new Tasks API...")
try:
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    print("  Tasks API imported OK")
    # Check available HandLandmarker
    print("  HandLandmarker:", hasattr(vision, "HandLandmarker"))
except Exception as e:
    print(f"  Tasks API error: {e}")

# Test legacy solutions path
print("Testing legacy solutions path...")
try:
    from mediapipe.python.solutions import hands as mp_hands_mod
    print(f"  Legacy path OK: {mp_hands_mod}")
    with mp_hands_mod.Hands(max_num_hands=1, min_detection_confidence=0.5) as h:
        print("  Hands context OK via legacy path")
except Exception as e:
    print(f"  Legacy path error: {e}")
    import traceback; traceback.print_exc()

# List all mediapipe attributes
print("mp dir:", [x for x in dir(mp) if not x.startswith("_")])
