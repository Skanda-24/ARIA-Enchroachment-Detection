import cv2, sys, time

print("Testing camera...")
# Try different indices
for idx in [0, 1, 2]:
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    opened = cap.isOpened()
    print(f"  Camera index {idx}: opened={opened}")
    if opened:
        ok, frame = cap.read()
        print(f"    Read frame: ok={ok}, shape={frame.shape if ok else 'N/A'}")
        cap.release()
        if ok:
            print(f"  SUCCESS: camera {idx} works")
            sys.exit(0)
    cap.release()

print("No working camera found")
sys.exit(1)
