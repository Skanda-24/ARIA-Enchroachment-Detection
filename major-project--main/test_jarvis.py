"""
ARIA Jarvis Gesture Verification — runs in main thread, no queues.
Shows BIG detected gesture name on screen instantly.
Goes through all 15 gestures one by one. Press SPACE to skip, Q to quit.
"""
import sys, cv2, time, math, numpy as np
from pathlib import Path
from collections import deque

# ── Landmarks ────────────────────────────────────────────────────────────────
WRIST      = 0
THUMB_TIP  = 4;  THUMB_MCP  = 2
INDEX_TIP  = 8;  INDEX_MCP  = 5
MIDDLE_TIP = 12; MIDDLE_MCP = 9
RING_TIP   = 16; RING_MCP   = 13
PINKY_TIP  = 20; PINKY_MCP  = 17

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]

# ── All 15 gestures ──────────────────────────────────────────────────────────
GESTURES = [
    # (gesture_id,          label,               hands, instruction)
    ("open_palm",   "Open Palm (HOLD)",    1, "ALL 5 fingers open — pauses gestures 2s"),
    ("fist",        "Fist (SELECT)",       1, "ALL fingers curled into a tight fist"),
    ("clap",        "Clap (HOME)",         2, "Bring BOTH hands quickly TOGETHER"),
    ("swipe_right", "Swipe Right",         1, "Move whole hand FAST to the RIGHT"),
    ("swipe_left",  "Swipe Left",          1, "Move whole hand FAST to the LEFT"),
    ("swipe_up",    "Swipe Up",            1, "Move whole hand FAST UPWARD"),
    ("swipe_down",  "Swipe Down",          1, "Move whole hand FAST DOWNWARD"),
    ("point",       "Point (Cursor)",      1, "Only INDEX finger up, others folded"),
    ("peace",       "Peace Sign",          1, "Index + Middle up (V shape), others down"),
    ("thumbs_up",   "Thumbs Up",           1, "THUMB up, all other fingers closed"),
    ("pinch_open",  "Pinch Open",          1, "Thumb+Index touching then SPREAD apart"),
    ("pinch_close", "Pinch Close",         1, "Thumb+Index apart then PINCH together"),
    ("expand",      "Both Hands Expand",   2, "Both hands in frame - PULL apart"),
    ("collapse",    "Both Hands Collapse", 2, "Both hands in frame - PUSH together"),
    ("rotate_cw",   "Rotate Clockwise",    2, "Both hands - rotate RIGHT hand over LEFT"),
    ("rotate_ccw",  "Rotate Counter-CW",   2, "Both hands - rotate LEFT hand over RIGHT"),
]

ACTIONS = {
    "open_palm":   "HOLD — pause gestures 2s",
    "fist":        "SELECT — click element",
    "clap":        "HOME — go to home page",
    "swipe_right": "Next page",
    "swipe_left":  "Previous page",
    "swipe_up":    "Scroll UP",
    "swipe_down":  "Scroll DOWN",
    "point":       "Cursor mode ON/OFF",
    "peace":       "Toggle legend overlay",
    "thumbs_up":   "Confirm action",
    "pinch_open":  "Map zoom IN (small)",
    "pinch_close": "Map zoom OUT (small)",
    "expand":      "Map zoom IN (large)",
    "collapse":    "Map zoom OUT (large)",
    "rotate_cw":   "Pan map right",
    "rotate_ccw":  "Pan map left",
}

# ── Gesture state tracking ───────────────────────────────────────────────────
hand_histories = {"L": deque(maxlen=60), "R": deque(maxlen=60)}
pinch_hists    = {"L": deque(maxlen=40), "R": deque(maxlen=40)}
prev_state     = ""
hold_start     = {}
two_dist_hist  = deque(maxlen=30)
two_angle_hist = deque(maxlen=30)
last_gesture_time = 0.0
COOLDOWN = 0.6


def dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_states(lm):
    tips = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    mcps = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    out = []
    for i in range(5):
        if i == 0:
            out.append(1 if lm[tips[i]].x < lm[mcps[i]].x else 0)
        else:
            out.append(1 if lm[tips[i]].y < lm[mcps[i]].y else 0)
    return out


def classify_single(lm, side: str, now: float) -> str | None:
    global prev_state, hold_start, last_gesture_time
    if now - last_gesture_time < COOLDOWN:
        return None

    fx  = finger_states(lm)
    n   = sum(fx)
    cx  = sum(p.x for p in lm) / 21
    cy  = sum(p.y for p in lm) / 21

    # Track palm centroid for swipe
    hist = hand_histories[side]
    hist.append((cx, cy, now))

    # ── Static shapes (hold 0.3 s) ────────────────────────────────────────
    shape = None
    if n >= 4:                                               shape = "open_palm"
    elif n == 0:                                             shape = "fist"
    elif fx[1] == 1 and n == 1:                             shape = "point"
    elif fx[1] == 1 and fx[2] == 1 and n == 2:             shape = "peace"
    elif fx[0] == 1 and n == 1:                             shape = "thumbs_up"

    if shape:
        if shape not in hold_start:
            hold_start = {shape: now}
        elif now - hold_start[shape] >= 0.30 and prev_state != shape:
            prev_state = shape
            last_gesture_time = now
            return shape
    else:
        hold_start = {}

    # ── Pinch (time-window based, no finger-count gate) ───────────────────
    pd = dist2d(lm[THUMB_TIP], lm[INDEX_TIP])
    ph = pinch_hists[side]
    ph.append((pd, now))
    cutoff_p = now - 0.5
    recent_p = [(v, t) for v, t in ph if t >= cutoff_p]
    if len(recent_p) >= 5:
        dp = recent_p[-1][0] - recent_p[0][0]
        if dp > 0.055:
            ph.clear(); last_gesture_time = now; return "pinch_open"
        if dp < -0.055:
            ph.clear(); last_gesture_time = now; return "pinch_close"

    # ── Swipe (0.65 s window, 9% threshold) ───────────────────────────────
    cutoff = now - 0.65
    recent = [(x, y, t) for x, y, t in hist if t >= cutoff]
    if len(recent) >= 5:
        dx = recent[-1][0] - recent[0][0]
        dy = recent[-1][1] - recent[0][1]
        if abs(dx) > abs(dy) and abs(dx) > 0.09:
            hist.clear(); last_gesture_time = now
            return "swipe_right" if dx > 0 else "swipe_left"
        if abs(dy) > abs(dx) and abs(dy) > 0.09:
            hist.clear(); last_gesture_time = now
            return "swipe_down" if dy > 0 else "swipe_up"

    return None


def classify_two(lm0, lm1, now: float) -> str | None:
    global last_gesture_time
    if now - last_gesture_time < COOLDOWN:
        return None

    cx0 = sum(p.x for p in lm0) / 21; cy0 = sum(p.y for p in lm0) / 21
    cx1 = sum(p.x for p in lm1) / 21; cy1 = sum(p.y for p in lm1) / 21
    d   = math.hypot(cx1-cx0, cy1-cy0)
    ang = math.degrees(math.atan2(cy1-cy0, cx1-cx0))

    two_dist_hist.append((d, now))
    two_angle_hist.append((ang, now))

    cutoff = now - 0.5
    dists  = [(v,t) for v,t in two_dist_hist  if t >= cutoff]
    angles = [(v,t) for v,t in two_angle_hist if t >= cutoff]

    # Clap: hands far apart → quickly brought together
    if len(dists) >= 4:
        if dists[0][0] > 0.30 and dists[-1][0] < 0.14:
            two_dist_hist.clear(); two_angle_hist.clear()
            last_gesture_time = now; return "clap"

    if len(dists) >= 4:
        dd = dists[-1][0] - dists[0][0]
        if dd >  0.05: two_dist_hist.clear(); last_gesture_time = now; return "expand"
        if dd < -0.05: two_dist_hist.clear(); last_gesture_time = now; return "collapse"

    if len(angles) >= 6:
        raw = [v for v,_ in angles]
        da  = sum(((b-a+180)%360-180) for a,b in zip(raw, raw[1:]))
        if da >  18: two_angle_hist.clear(); last_gesture_time = now; return "rotate_cw"
        if da < -18: two_angle_hist.clear(); last_gesture_time = now; return "rotate_ccw"

    return None


# ── Drawing ──────────────────────────────────────────────────────────────────
FONT = cv2.FONT_HERSHEY_SIMPLEX

def draw_skeleton(frame, lm, color=(0,255,180)):
    H, W = frame.shape[:2]
    for a,b in CONNECTIONS:
        cv2.line(frame,
            (int(lm[a].x*W), int(lm[a].y*H)),
            (int(lm[b].x*W), int(lm[b].y*H)), color, 2)
    for pt in lm:
        cv2.circle(frame, (int(pt.x*W), int(pt.y*H)), 4, (0,255,200), -1)


def draw_centered(frame, text, y, size, color, thickness=1):
    H, W = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, FONT, size, thickness)
    cv2.putText(frame, text, ((W-tw)//2, y), FONT, size, color, thickness, cv2.LINE_AA)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    # MediaPipe Tasks setup
    MODEL = str(Path("c:/caira/encroachment_detection/backend/src/hand_landmarker.task"))
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    opts = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODEL),
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.3,
    )
    detector = vision.HandLandmarker.create_from_options(opts)
    print("MediaPipe HandLandmarker ready")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("ERROR: cannot open camera"); sys.exit(1)
    print("Camera open. Window launching...")

    cv2.namedWindow("ARIA Jarvis Gesture Calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ARIA Jarvis Gesture Calibration", 960, 700)

    cur_idx      = 0
    results_map  = {}          # gid -> "ok"|"skip"
    flash_text   = ""
    flash_color  = (0,255,200)
    flash_until  = 0.0
    success_until = 0.0        # show green "RECOGNIZED!" screen
    VERIFY_TIME  = 4.0
    step_start   = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame  = cv2.flip(frame, 1)
        H, W   = frame.shape[:2]
        now    = time.time()

        # ── MediaPipe detection ───────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)
        hands  = result.hand_landmarks

        # Draw all skeletons
        colors = [(0,200,255),(200,100,255)]
        for i, lm in enumerate(hands):
            draw_skeleton(frame, lm, colors[i % 2])

        # Draw two-hand connecting line
        if len(hands) == 2:
            cx0 = int(sum(p.x for p in hands[0])/21 * W)
            cy0 = int(sum(p.y for p in hands[0])/21 * H)
            cx1 = int(sum(p.x for p in hands[1])/21 * W)
            cy1 = int(sum(p.y for p in hands[1])/21 * H)
            cv2.line(frame, (cx0,cy0), (cx1,cy1), (255,200,0), 3)

        # ── Classify gestures ─────────────────────────────────────────────
        detected = None
        if len(hands) == 2:
            detected = classify_two(hands[0], hands[1], now)
        if not detected:
            for i, lm in enumerate(hands):
                side = "L" if i == 1 else "R"
                g = classify_single(lm, side, now)
                if g:
                    detected = g
                    break

        # Flash detected gesture name (large, top of screen)
        if detected:
            flash_text  = detected.upper().replace("_", " ")
            flash_color = (0, 255, 200)
            flash_until = now + 1.2
            print(f"DETECTED: {detected}")

        if now < flash_until and flash_text:
            cv2.rectangle(frame, (0, 0), (W, 60), (0, 30, 0), -1)
            draw_centered(frame, f">> {flash_text} <<", 44, 1.2, flash_color, 2)
        else:
            # Show hand count
            n = len(hands)
            status = f"{n} HAND{'S' if n!=1 else ''} IN FRAME" if n > 0 else "NO HAND DETECTED"
            col    = (0,230,255) if n > 0 else (60,60,180)
            cv2.rectangle(frame, (0,0), (W,40), (10,10,30), -1)
            draw_centered(frame, status, 28, 0.7, col, 1)

        # ── Bottom panel: current gesture instructions ─────────────────────
        panel_h = 220
        panel_y = H - panel_h
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, panel_y), (W, H), (8, 8, 25), -1)
        frame = cv2.addWeighted(overlay, 0.88, frame, 0.12, 0)

        if cur_idx < len(GESTURES):
            gid, label, hands_req, instr = GESTURES[cur_idx]

            # Success screen
            if now < success_until:
                cv2.rectangle(frame, (0, panel_y), (W, H), (5, 40, 5), -1)
                draw_centered(frame, "GESTURE RECOGNIZED!", panel_y+48, 1.2, (0,255,80), 2)
                draw_centered(frame, f"ACTION: {ACTIONS[gid]}", panel_y+95, 0.6, (0,255,200), 1)
                draw_centered(frame, "Moving to next...", panel_y+135, 0.55, (100,200,100), 1)

                # Check if the current gesture matches expected
                if detected == gid and now > success_until - 0.5:
                    pass  # already counting down
            else:
                # Check if this gesture was just recognized
                if detected == gid and success_until == 0.0:
                    results_map[gid] = "ok"
                    success_until    = now + 1.8
                elif now > success_until > 0:
                    # Done showing success — advance
                    success_until = 0.0
                    cur_idx += 1
                    step_start = now
                    continue

                remaining = max(0.0, VERIFY_TIME - (now - step_start))

                # Instruction header
                cv2.line(frame, (0, panel_y), (W, panel_y), (40, 80, 120), 1)
                hands_tag = "2-HAND" if hands_req == 2 else "1-HAND"
                draw_centered(frame, f"GESTURE {cur_idx+1}/{len(GESTURES)}: {label.upper()}  [{hands_tag}]",
                              panel_y+32, 0.75, (0,200,255), 1)

                # Instruction text
                draw_centered(frame, instr, panel_y+72, 0.55, (200,220,240), 1)

                # Action
                draw_centered(frame, f"ACTION: {ACTIONS[gid]}", panel_y+105, 0.5, (0,255,200), 1)

                # Timer bar
                bar_x = 40; bar_y = panel_y + 135; bar_w = W - 80; bar_h = 12
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (30,30,60), -1)
                filled = int(bar_w * remaining / VERIFY_TIME)
                col_t  = (0,200,0) if remaining > 2 else (0,100,200) if remaining > 1 else (0,40,200)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x+filled, bar_y+bar_h), col_t, -1)
                draw_centered(frame, f"{remaining:.1f}s remaining", panel_y+168, 0.45, (100,120,140), 1)
                draw_centered(frame, "[SPACE] skip   [Q] quit", panel_y+195, 0.4, (60,80,100), 1)

                if remaining <= 0 and gid not in results_map:
                    # Timeout - auto-retry (reset timer)
                    step_start = now
        else:
            # All done
            n_ok   = sum(1 for v in results_map.values() if v == "ok")
            n_skip = sum(1 for v in results_map.values() if v == "skip")
            cv2.rectangle(frame, (0, panel_y), (W, H), (5, 35, 5), -1)
            draw_centered(frame, "CALIBRATION COMPLETE", panel_y+38, 1.0, (0,255,100), 2)
            draw_centered(frame, f"{n_ok}/{len(GESTURES)} gestures verified successfully",
                          panel_y+85, 0.65, (0,200,255), 1)
            draw_centered(frame, "[Q] close window", panel_y+140, 0.5, (80,100,120), 1)

        # ── Gesture list sidebar (right edge) ─────────────────────────────
        sb_x = W - 200
        cv2.rectangle(frame, (sb_x, 45), (W, panel_y-1), (12,12,30), -1)
        cv2.line(frame, (sb_x, 45), (sb_x, panel_y), (40,40,70), 1)
        sy = 60
        for i, (gid, label, *_) in enumerate(GESTURES):
            res = results_map.get(gid)
            if res == "ok":
                col = (0,200,80);   sym = "OK"
            elif res == "skip":
                col = (60,60,90);   sym = "--"
            elif i == cur_idx:
                col = (0,180,255);  sym = ">>"
            else:
                col = (50,60,80);   sym = "  "
            txt = f"{sym} {label[:16]}"
            cv2.putText(frame, txt, (sb_x+6, sy), FONT, 0.36, col, 1, cv2.LINE_AA)
            sy += 18
            if sy > panel_y - 10:
                break

        cv2.imshow("ARIA Jarvis Gesture Calibration", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == 32:   # SPACE — skip
            if cur_idx < len(GESTURES):
                gid = GESTURES[cur_idx][0]
                results_map[gid] = "skip"
                success_until = 0.0
                cur_idx += 1
                step_start = now
                print(f"Skipped: {gid}")

    # Final summary
    print("\n" + "="*50)
    print(f"CALIBRATION COMPLETE: {sum(1 for v in results_map.values() if v=='ok')}/{len(GESTURES)} verified")
    for gid, label, *_ in GESTURES:
        r = results_map.get(gid, "not_reached")
        print(f"  {'OK' if r=='ok' else '--' if r=='skip' else 'XX'} {label}")
    print("="*50)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()