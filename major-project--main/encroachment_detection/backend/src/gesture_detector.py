"""
ARIA — hand gesture control. Runs MediaPipe HandLandmarker on a webcam feed
in a background thread, classifies single- and two-hand gestures, and
streams events to the frontend over SSE (event_stream_async) plus an MJPEG
preview (mjpeg_stream_async) -- both ASYNC, see event_stream_async's docstring. See config.py for all timing constants.

Gesture set — SYMMETRIC HANDS, EXCLUSIVE OPERATIONS (2026-07-31).

EITHER hand can perform ANY single-hand operation; the hands have no fixed
roles. Both hands are tracked independently and evaluated in the SAME frame,
so two DIFFERENT operations genuinely happen at once — one hand holding the
cursor while the other scrolls, or one swiping while the other zooms.

What is exclusive is the OPERATION, not the hand: _OperationArbiter lets the
first hand to perform an operation own it, and refuses the other hand that
same operation until the claim lapses. So if the left hand is swiping, the
right hand cannot also swipe (one page change, not two) — but the right hand
is free to do anything else at the same instant.

  Any hand   point            -> cursor
             swipe left/right -> previous / next page
             move up/down     -> scroll
             open palm        -> UNLOCK (only when locked; a resting palm
                                 does nothing)
             fist             -> LOCK, unless a hand is pointing
             peace            -> legend, thumbs up -> confirm
  Combo      point + fist on the OTHER hand -> SELECT / click
  Both       hands together   -> Home

PINCH is the one deliberate asymmetry, because it needs a direction:
  LEFT pinch -> zoom IN     RIGHT pinch -> zoom OUT
Only the closing pinch fires; releasing is silent, so a zoom isn't undone
the moment the fingers relax.

A fist means CLICK while any hand points and LOCK otherwise, so clicking can
never lock the interface.

Tracks are keyed by the USER's hand (see user_hand) — not by MediaPipe's
detection order, which swaps between frames and used to wipe the motion
history that swipes and scrolls are measured from.

Anti-false-positive: hold timers for static shapes, settle-based re-arm so a
swipe's RETURN stroke isn't counted as a swipe back, entry grace on hand
appearance, track keepalive across dropped frames, dominant-axis resolution
between swipe and scroll, pinch hysteresis, per-gesture cooldowns — all per
config.GESTURE_*.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = config.MODELS_DIR / "hand_landmarker.task"

# Landmark indices (MediaPipe Hands topology)
WRIST = 0
THUMB_TIP, THUMB_MCP = 4, 2
INDEX_TIP, INDEX_PIP, INDEX_MCP = 8, 6, 5
MIDDLE_TIP, MIDDLE_PIP = 12, 10
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18


def _ensure_model():
    if MODEL_PATH.exists():
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[gesture] downloading hand landmark model to {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def _finger_extended(lm, tip, pip) -> bool:
    """A finger counts as extended if its tip is above (smaller y than) its
    PIP joint — works for an upright hand facing the camera, which is the
    expected gesture-control posture."""
    return lm[tip].y < lm[pip].y


def _thumb_extended(lm, handedness: str) -> bool:
    # Thumb extension is left/right, not up/down; sign depends on handedness.
    if handedness == "Right":
        return lm[THUMB_TIP].x < lm[THUMB_MCP].x
    return lm[THUMB_TIP].x > lm[THUMB_MCP].x


def finger_states(lm, handedness: str) -> dict:
    return {
        "thumb": _thumb_extended(lm, handedness),
        "index": _finger_extended(lm, INDEX_TIP, INDEX_PIP),
        "middle": _finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP),
        "ring": _finger_extended(lm, RING_TIP, RING_PIP),
        "pinky": _finger_extended(lm, PINKY_TIP, PINKY_PIP),
    }


def is_pointing(lm, handedness: str) -> bool:
    """
    Index extended, middle/ring/pinky curled. This is the ONLY condition under
    which the on-screen cursor exists (2026-07-31): previously the cursor
    appeared on any detected hand at all, so it was permanently on and there
    was no way to move a hand without dragging the pointer around.
    The thumb is deliberately ignored -- it drifts in and out of "extended"
    depending on wrist rotation, and requiring it tucked made pointing
    unreliable for no benefit.
    """
    f = finger_states(lm, handedness)
    return f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]


def user_hand(mediapipe_label: str) -> str:
    """
    The user's ACTUAL hand, as they'd name it.

    MediaPipe determines handedness assuming the input image is mirrored
    (selfie view). ARIA feeds the raw, unmirrored camera frame, so the label
    it reports is the opposite of the hand the user is really holding up.
    Getting this wrong would silently swap zoom-in and zoom-out, so it's a
    named, flippable step rather than an assumption buried in a comparison.
    """
    if not config.GESTURE_HANDEDNESS_NEEDS_FLIP:
        return mediapipe_label
    return "Left" if mediapipe_label == "Right" else "Right"


def _palm_length(lm) -> float:
    px, py = lm[INDEX_MCP].x - lm[WRIST].x, lm[INDEX_MCP].y - lm[WRIST].y
    return max(float(np.hypot(px, py)), 1e-6)


def classify_static_shape(lm, handedness: str) -> str:
    fingers = finger_states(lm, handedness)
    n_extended = sum(fingers.values())

    if n_extended == 0:
        return "fist"
    if n_extended >= 4:
        return "open_palm"
    if fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        return "point"
    if fingers["index"] and fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        return "peace"
    if fingers["thumb"] and not fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
        return "thumbs_up"
    return "unknown"


def _pinch_distance(lm) -> float:
    """Thumb-tip to index-tip distance, NORMALISED by the hand's own size.

    The raw normalised-image distance was unusable: it scales with how far
    the hand is from the camera, so a relaxed hand held close reads the same
    as a deliberate pinch held far away. Measured live, a resting hand sat at
    0.02-0.05 -- permanently under the old absolute 0.05 "pinching" threshold,
    so pinch_close fired on EVERY frame (~20/sec) and the map zoomed out
    continuously without the user doing anything.

    Dividing by wrist->index-MCP length (a rigid part of the palm that does
    not change with finger pose) makes this a ratio of finger-gap to palm
    size, which is invariant to camera distance and is what actually
    distinguishes a real pinch.
    """
    dx, dy = lm[THUMB_TIP].x - lm[INDEX_TIP].x, lm[THUMB_TIP].y - lm[INDEX_TIP].y
    gap = float(np.hypot(dx, dy))
    px, py = lm[INDEX_MCP].x - lm[WRIST].x, lm[INDEX_MCP].y - lm[WRIST].y
    palm = float(np.hypot(px, py))
    if palm < 1e-6:
        return 1.0  # degenerate landmark set -- report "open", never pinching
    return gap / palm


class _OperationArbiter:
    """
    Decides WHICH hand owns an operation when both could perform it.

    In two-hand mode either hand may do any single-hand operation -- the hands
    are not assigned fixed roles. What must never happen is BOTH hands firing
    the SAME operation, which would page twice per swipe or double every
    scroll step. So each operation ("swipe", "scroll", "cursor", "lock", ...)
    is claimed by the first hand to perform it, and the other hand is refused
    that operation until the claim lapses.

    Because the claim is per-OPERATION and not per-hand, two DIFFERENT
    operations proceed simultaneously: the left hand can hold the cursor while
    the right scrolls, or the left can swipe while the right zooms. That is
    the whole point -- exclusivity where the hands would collide, full
    parallelism everywhere else.

    A claim is refreshed for as long as its owner keeps performing the
    operation and expires shortly after they stop, so handing an operation
    over is just a matter of one hand pausing.
    """

    def __init__(self, ttl: float):
        self._ttl = ttl
        self._claims: dict[str, tuple[str, float]] = {}   # op -> (hand, expires)

    def claim(self, op: str, hand: str, now: float) -> bool:
        owner = self._claims.get(op)
        if owner is None or owner[1] <= now or owner[0] == hand:
            self._claims[op] = (hand, now + self._ttl)
            return True
        return False

    def release(self, op: str, hand: str):
        owner = self._claims.get(op)
        if owner and owner[0] == hand:
            del self._claims[op]

    def owner(self, op: str, now: float):
        owner = self._claims.get(op)
        return owner[0] if owner and owner[1] > now else None


class _HandTrack:
    """Per-hand rolling state: position history (for swipe/velocity),
    current static-shape hold timer, and entry-grace timer."""

    def __init__(self):
        self.history: deque[tuple[float, float, float]] = deque(maxlen=60)  # (t, x, y)
        self.first_seen = time.time()
        self.shape_since: dict[str, float] = {}
        self.last_swipe_time = 0.0
        self.lockout_until = 0.0
        # Pinch state machine: "open" | "closed". Zoom fires only on a real
        # TRANSITION between the two, with a cooldown -- previously pinch was
        # evaluated per-frame with no state and no cooldown, so a hand simply
        # resting in view emitted a continuous ~20/sec stream of pinch_close.
        self.pinch_state = "open"
        self.last_pinch_fire = 0.0
        # 2026-07-31 additions
        self.pointing_since: float | None = None
        self.pointing_lost_at: float | None = None
        self.last_scroll_time = 0.0
        self.last_seen = time.time()
        # True from the moment a swipe fires until the hand comes to rest.
        # Stops the RETURN stroke (bringing the hand back to where it started)
        # from registering as a swipe the other way.
        self.needs_settle = False

    def update(self, x: float, y: float):
        self.history.append((time.time(), x, y))

    def _window(self, seconds: float):
        now = time.time()
        return [(t, x, y) for t, x, y in self.history if now - t <= seconds]

    def travel_x(self, seconds: float) -> tuple[float, float]:
        """(signed displacement, elapsed) in normalised frame widths over the
        last `seconds`. Used instead of a long-window average velocity, which
        smeared a fast 0.25 s swipe across a full second of stationary history
        and put it under the firing threshold."""
        w = self._window(seconds)
        if len(w) < 2:
            return 0.0, 0.0
        return w[-1][1] - w[0][1], w[-1][0] - w[0][0]

    def travel_y(self, seconds: float) -> tuple[float, float]:
        w = self._window(seconds)
        if len(w) < 2:
            return 0.0, 0.0
        return w[-1][2] - w[0][2], w[-1][0] - w[0][0]

    def velocity_x(self) -> float:
        now = time.time()
        recent = [(t, x) for t, x, _ in self.history if now - t <= config.GESTURE_HISTORY_SECONDS]
        if len(recent) < 2:
            return 0.0
        (t0, x0), (t1, x1) = recent[0], recent[-1]
        dt = t1 - t0
        return (x1 - x0) / dt if dt > 0 else 0.0

    def velocity_y(self) -> float:
        """Vertical velocity, needed for two-hand scroll direction. Was
        missing entirely, which is why the scroll code tried to derive
        direction by subtracting a landmark's y from itself (always 0, so
        scroll_down could never fire -- every scroll came out as up)."""
        now = time.time()
        recent = [(t, y) for t, _, y in self.history if now - t <= config.GESTURE_HISTORY_SECONDS]
        if len(recent) < 2:
            return 0.0
        (t0, y0), (t1, y1) = recent[0], recent[-1]
        dt = t1 - t0
        return (y1 - y0) / dt if dt > 0 else 0.0

    def is_moving(self, threshold: float = 0.15) -> bool:
        return abs(self.velocity_x()) > threshold


class _Listener:
    """
    One connected client.

    Holds the LATEST hand position, not a queue of them. hand_move is a
    continuous position sample at ~20Hz: if the consumer falls behind even
    briefly, a FIFO queue replays a backlog of stale coordinates, so the
    cursor traces where the hand USED to be and every gesture appears to
    happen seconds after it was made. That is the "lagging / sticking"
    behaviour, and it compounds the longer the app runs.

    So positions are COALESCED -- a newer sample simply overwrites the
    pending one, and superseded positions are discarded rather than stored.
    Discrete events (swipe, select, lock...) DO queue, because dropping one
    loses a real user action, but the queue is small and drops the OLDEST on
    overflow so a stalled client can never accumulate unbounded work.
    """

    __slots__ = ("events", "latest_move", "dropped")

    def __init__(self, maxlen: int):
        self.events: deque[dict] = deque(maxlen=maxlen)   # bounded: drops oldest
        self.latest_move: dict | None = None
        self.dropped = 0

    def put(self, event: dict):
        if event.get("type") == "hand_move":
            self.latest_move = event       # overwrite; never accumulate
            return
        if len(self.events) == self.events.maxlen:
            self.dropped += 1              # deque drops the oldest for us
        self.events.append(event)

    def drain(self):
        """Everything pending right now, oldest discrete events first."""
        out = []
        while self.events:
            out.append(self.events.popleft())
        if self.latest_move is not None:
            out.append(self.latest_move)
            self.latest_move = None
        return out


class GestureController:
    def __init__(self):
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running = False
        self._listeners: list[_Listener] = []
        self._frame_listeners: list[dict] = []
        self._lock = threading.Lock()
        self._last_move_ts = 0.0  # throttle gate for the continuous hand_move broadcast
        self._dropped_listeners = 0
        self._frames_processed = 0
        self._last_listener_ts = 0.0   # when a client was last attached

    def is_running(self) -> bool:
        return self._running

    def diagnostics(self) -> dict:
        """Live counts so a suspected listener leak can be MEASURED rather than
        guessed at. A steadily climbing listener count is the signature of
        EventSource reconnects piling up server-side."""
        with self._lock:
            return {
                "event_listeners": len(self._listeners),
                "frame_listeners": len(self._frame_listeners),
                "dropped_listeners": self._dropped_listeners,
                "frames_processed": self._frames_processed,
            }

    def start(self):
        if self._running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._running = True

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3)
        self._running = False

    async def event_stream_async(self):
        """
        ASYNC generator — this is load-bearing, not a style choice.

        Starlette runs a *sync* generator passed to StreamingResponse in the
        anyio worker threadpool, and a streaming response lives for as long as
        the client stays connected. So the previous sync version parked one
        threadpool thread PER open gesture stream, permanently, alongside one
        per MJPEG viewer and one per in-flight request. With a couple of
        streams open and a slow endpoint running (stats_area measured at 71 s),
        the pool starved and every subsequent request -- including the status
        poll and the gesture stream itself -- queued behind it. That is the
        real reason the whole app got progressively less responsive the longer
        it ran and the more was done in it.

        As an async generator this occupies ZERO threadpool threads.
        """
        listener = _Listener(config.GESTURE_EVENT_BUFFER)
        with self._lock:
            while len(self._listeners) >= config.GESTURE_MAX_LISTENERS:
                self._listeners.pop(0)
                self._dropped_listeners += 1
            self._listeners.append(listener)
            self._last_listener_ts = time.time()
        last_ping = time.time()
        try:
            while True:
                for event in listener.drain():
                    yield event
                now = time.time()
                if now - last_ping > 5.0:
                    # Forces a write so a vanished client is actually noticed;
                    # EventSource ignores an unknown event type.
                    last_ping = now
                    yield {"type": "ping", "ts": now}
                if not self._running and not listener.events:
                    break
                await asyncio.sleep(config.GESTURE_STREAM_POLL)
        finally:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

    async def mjpeg_stream_async(self):
        """Async for the same reason as event_stream_async — an MJPEG viewer
        held a threadpool thread for the whole time the preview was on screen."""
        holder: dict = {"frame": None}
        with self._lock:
            while len(self._frame_listeners) >= config.GESTURE_MAX_LISTENERS:
                self._frame_listeners.pop(0)
                self._dropped_listeners += 1
            self._frame_listeners.append(holder)
            self._last_listener_ts = time.time()
        try:
            while self._running:
                frame = holder.get("frame")
                if frame is not None:
                    holder["frame"] = None      # latest-only, same as positions
                    yield frame
                await asyncio.sleep(config.GESTURE_STREAM_POLL)
        finally:
            with self._lock:
                if holder in self._frame_listeners:
                    self._frame_listeners.remove(holder)

    def _broadcast(self, event: dict):
        # Lock held only to COPY the list, never across the puts -- this runs
        # ~30x/sec on the capture thread and must not contend with clients
        # connecting or disconnecting.
        with self._lock:
            listeners = list(self._listeners)
        for l in listeners:
            l.put(event)

    def _broadcast_frame(self, jpeg_bytes: bytes):
        with self._lock:
            holders = list(self._frame_listeners)
        for h in holders:
            # Latest frame only. A backlog of stale JPEGs is worse than
            # useless: it delays the live frame AND holds the memory.
            h["frame"] = jpeg_bytes

    # ------------------------------------------------------------------
    def _run_loop(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                HandLandmarker, HandLandmarkerOptions, RunningMode,
            )
        except ImportError as e:  # noqa: BLE001
            self._broadcast({"type": "error", "msg": f"mediapipe not available: {e}"})
            self._running = False
            return

        _ensure_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=config.GESTURE_MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.GESTURE_MIN_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.GESTURE_MIN_TRACKING_CONFIDENCE,
        )
        landmarker = HandLandmarker.create_from_options(options)

        cap = cv2.VideoCapture(config.GESTURE_CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.GESTURE_CAPTURE_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.GESTURE_CAPTURE_SIZE[1])

        tracks: dict[str, _HandTrack] = {}
        # Authoritative lock state. Fist locks, open palm unlocks, and each
        # only fires from its opposite state -- see the lock/unlock block below.
        lock_state = "unlocked"
        last_lock_fire = 0.0
        last_two_hand_fire = 0.0
        # point + opposite-hand fist = select
        arbiter = _OperationArbiter(config.GESTURE_CLAIM_TTL)
        last_two_hand = False
        mode_change_since: float | None = None
        select_fist_since: float | None = None
        last_select_fire = 0.0
        select_armed = True
        frame_idx = 0
        start_ts = time.time()
        last_client_ts = time.time()

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                frame_idx += 1
                self._frames_processed = frame_idx

                # ---- ORPHAN SHUTDOWN ----
                # If nothing has been listening for a while, shut the camera
                # down instead of running MediaPipe forever against nobody.
                # Closing the ARIA window used to leave this thread and the
                # webcam alive in the backend process ("when i close the app
                # the gesture control is leaving behind"): the frontend never
                # told the backend to stop, and nothing here noticed the
                # audience had gone. The Electron main process now also sends
                # an explicit stop on quit; this is the backstop for a crash or
                # a force-kill, where no such message can ever arrive.
                with self._lock:
                    have_clients = bool(self._listeners or self._frame_listeners)
                if have_clients:
                    last_client_ts = time.time()
                elif time.time() - last_client_ts > config.GESTURE_IDLE_SHUTDOWN:
                    print("[gesture] no clients for "
                          f"{config.GESTURE_IDLE_SHUTDOWN}s — releasing camera", flush=True)
                    break

                # Encoding a JPEG every frame is the single most expensive
                # thing in this loop, so it is skipped entirely when no one is
                # watching the preview.
                if self._frame_listeners:
                    small_preview = cv2.resize(frame, (480, 360))
                    ok2, buf = cv2.imencode(".jpg", small_preview,
                                            [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if ok2:
                        self._broadcast_frame(buf.tobytes())

                if frame_idx % config.GESTURE_PROCESS_EVERY_N_FRAMES != 0:
                    continue

                proc = cv2.resize(frame, config.GESTURE_PROCESS_SIZE)
                rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int((time.time() - start_ts) * 1000)
                result = landmarker.detect_for_video(mp_image, ts_ms)


                # ------------------------------------------------------------
                # PER-HAND TRACKING (2026-07-31, 3rd pass)
                #
                # Tracks are keyed by the USER'S hand ("Left"/"Right"), not by
                # MediaPipe's detection order. The old key was f"{label}_{i}"
                # where i is the position in the results list -- that index
                # swaps between frames whenever the two hands cross or one is
                # briefly lost, and the old code DELETED any track whose id
                # wasn't seen this frame. So a two-hand session was constantly
                # destroying and recreating tracks with EMPTY history, and
                # travel_x/travel_y (which a swipe and a scroll are measured
                # from) kept returning 0. A stable per-hand key is what makes
                # two-handed use work at all.
                #
                # ROLE ALLOCATION -- strict, so the two hands never contend:
                #   LEFT  : point -> cursor | pinch -> zoom IN  | fist -> LOCK
                #                                              | palm -> UNLOCK
                #   RIGHT : swipe -> pages  | vertical -> scroll
                #           pinch -> zoom OUT | fist (while left points) -> SELECT
                #   BOTH  : hands together -> Home
                #
                # Each hand is evaluated INDEPENDENTLY and in the same frame, so
                # holding the left index up for the cursor while the right hand
                # scrolls works simultaneously -- no gate on one hand consults
                # the other except where a combo genuinely requires it (select).
                # ------------------------------------------------------------
                hands: dict[str, tuple] = {}
                for lm, handedness in zip(result.hand_landmarks, result.handedness):
                    which = user_hand(handedness[0].category_name)
                    # If MediaPipe reports two hands with the same label (it
                    # does, briefly, when one hand is partly occluded), keep the
                    # more confident one rather than letting the second clobber
                    # the first mid-gesture.
                    score = float(handedness[0].score)
                    if which in hands and hands[which][2] >= score:
                        continue
                    hands[which] = (lm, handedness[0].category_name, score)

                now = time.time()
                for which in ("Left", "Right"):
                    if which in hands:
                        tr = tracks.setdefault(which, _HandTrack())
                        tr.update(hands[which][0][WRIST].x, hands[which][0][WRIST].y)
                        tr.last_seen = now
                    elif which in tracks:
                        # Keep the track briefly instead of dropping it on the
                        # first missed frame. MediaPipe loses a hand for a frame
                        # or two constantly, and deleting rebuilt the track with
                        # first_seen = now, which re-armed the entry grace and
                        # swallowed the gesture in progress.
                        if now - tracks[which].last_seen > config.GESTURE_TRACK_KEEPALIVE:
                            del tracks[which]

                shapes = {w: classify_static_shape(hands[w][0], hands[w][1]) for w in hands}
                pointing = {w: is_pointing(hands[w][0], hands[w][1]) for w in hands}

                # A fist means CLICK while any hand is pointing, and LOCK
                # otherwise -- so this gate has to be known before either fires.
                any_pointing = any(pointing.values())

                # ---- TWO-HAND MODE ----
                # Showing both hands puts ARIA into an explicit mode where the
                # roles split and two things happen at once (left cursor while
                # the right scrolls, say). With ONE hand there is nobody to
                # split with, so that hand gets the full navigation set --
                # otherwise a single right hand could never drive the cursor
                # and a single left hand could never change page.
                two_hand = len(hands) == 2
                if two_hand != last_two_hand:
                    # Debounced: MediaPipe flickers a second hand in and out at
                    # the edge of frame, and announcing a mode change on every
                    # flicker would strobe the UI. Only a state that HOLDS is
                    # reported.
                    if mode_change_since is None:
                        mode_change_since = now
                    elif now - mode_change_since >= config.GESTURE_MODE_SWITCH_HOLD:
                        last_two_hand = two_hand
                        mode_change_since = None
                        self._broadcast({"type": "hands_mode",
                                         "two_hand": two_hand,
                                         "hands": sorted(hands.keys()),
                                         "ts": now})
                else:
                    mode_change_since = None

                # EITHER hand may drive the cursor -- there are no fixed roles.
                # The arbiter just stops both hands owning it at once; whoever
                # points first keeps it until they stop pointing.
                cursor_hand = None
                for w in hands:
                    if pointing.get(w) and arbiter.claim("cursor", w, now):
                        cursor_hand = w
                        break
                if cursor_hand is None:
                    # Nobody is pointing right now, but the previous owner keeps
                    # the cursor through the release grace so brief landmark
                    # noise mid-point doesn't strobe it off.
                    prev = arbiter.owner("cursor", now)
                    if prev in hands:
                        cursor_hand = prev

                # ---- cursor ----
                # Broadcast at GESTURE_MOVE_HZ. Unthrottled this would flood the
                # SSE channel at camera framerate and starve the discrete events,
                # which share the same queue. The INDEX FINGERTIP is the anchor,
                # not the wrist -- it's what a person actually aims with. x is
                # mirrored (1 - x) so the pointer follows the hand as seen on
                # screen rather than moving opposite to it.
                if (cursor_hand and cursor_hand in hands and cursor_hand in tracks
                        and now - self._last_move_ts >= (1.0 / config.GESTURE_MOVE_HZ)):
                    l_lm = hands[cursor_hand][0]
                    l_track = tracks[cursor_hand]
                    if pointing.get(cursor_hand, False):
                        l_track.pointing_lost_at = None
                        if l_track.pointing_since is None:
                            l_track.pointing_since = now
                    else:
                        if l_track.pointing_lost_at is None:
                            l_track.pointing_lost_at = now
                        if now - l_track.pointing_lost_at > config.GESTURE_POINT_RELEASE_GRACE:
                            l_track.pointing_since = None

                    cursor_on = (l_track.pointing_since is not None and
                                 now - l_track.pointing_since >= config.GESTURE_POINT_ACTIVATE_HOLD)
                    self._broadcast({
                        "type": "hand_move", "hand": cursor_hand,
                        "x": round(1.0 - float(l_lm[INDEX_TIP].x), 4),
                        "y": round(float(l_lm[INDEX_TIP].y), 4),
                        "pinch": round(_pinch_distance(l_lm), 4),
                        "pointing": bool(cursor_on),
                        "ts": now,
                    })
                    self._last_move_ts = now

                # ---- per-hand evaluation ----
                for which, (lm, mp_label, _score) in hands.items():
                    track = tracks.get(which)
                    if track is None:
                        continue
                    shape = shapes[which]
                    grace = now - track.first_seen < config.GESTURE_ENTRY_GRACE

                    # ---- RIGHT HAND: swipe = change page ----
                    # Excluded while this hand is a fist (that's the select
                    # trigger) or pointing. Nothing here consults the LEFT hand,
                    # so navigating while the cursor is up works.
                    # ANY hand may swipe. The arbiter guarantees only one of
                    # them owns the swipe operation, so two hands sweeping
                    # together still changes the page once, not twice.
                    if (not grace and shape != "fist"
                            and not pointing.get(which, False)
                            and now >= track.lockout_until):
                        dx, dt = track.travel_x(config.GESTURE_SWIPE_WINDOW)
                        vx = (-dx / dt) if dt > 0 else 0.0   # mirror the camera
                        if (abs(vx) > config.GESTURE_SWIPE_MIN_VELOCITY
                                and abs(dx) > config.GESTURE_SWIPE_MIN_TRAVEL
                                and now - track.last_swipe_time > config.GESTURE_COOLDOWN_SWIPE):
                            if arbiter.claim("swipe", which, now):
                                self._broadcast({"type": "swipe_right" if vx > 0 else "swipe_left",
                                                 "hand": which, "ts": now})
                            track.last_swipe_time = now
                            track.history.clear()
                            # RETURN-STROKE SUPPRESSION. Bringing the hand back
                            # to where it started is itself a fast movement in
                            # the opposite direction, so it read as a second
                            # swipe and bounced the user straight back a page.
                            # A fixed dead time can't fix this without also
                            # making deliberate repeat swipes feel sluggish, so
                            # the hand must instead come to REST before the next
                            # swipe arms (see the settle check below). The short
                            # lockout only covers the instant after firing.
                            track.lockout_until = now + config.GESTURE_SWIPE_LOCKOUT
                            track.needs_settle = True

                    # Re-arm once the hand has actually stopped. This is what
                    # lets a user swipe twice in the same direction quickly:
                    # move, pause briefly, move again -- while a continuous
                    # back-and-forth sweep produces exactly one page change.
                    if track.needs_settle:
                        sdx, sdt = track.travel_x(config.GESTURE_SETTLE_WINDOW)
                        speed = abs(sdx / sdt) if sdt > 0 else 0.0
                        if sdt > 0 and speed < config.GESTURE_SETTLE_MAX_SPEED:
                            track.needs_settle = False
                        else:
                            track.lockout_until = max(track.lockout_until, now + 0.02)

                    # ---- RIGHT HAND: vertical movement = scroll ----
                    # Deliberately NOT gated on the swipe lockout, and not on
                    # what the left hand is doing: an open right palm moving up
                    # and down must scroll while the left index holds the cursor.
                    # ANY hand may scroll -- and it runs in the SAME frame as
                    # the swipe/cursor/zoom checks, so one hand scrolling while
                    # the other points or zooms happens genuinely at once.
                    if (not grace and shape != "fist"
                            and not pointing.get(which, False)
                            and now - track.last_scroll_time > config.GESTURE_COOLDOWN_SCROLL_ONE_HAND):
                        dy, dt_y = track.travel_y(config.GESTURE_SCROLL_WINDOW)
                        dx_s, _ = track.travel_x(config.GESTURE_SCROLL_WINDOW)
                        vy = (dy / dt_y) if dt_y > 0 else 0.0
                        if (abs(vy) > config.GESTURE_SCROLL_MIN_VELOCITY
                                and abs(dy) > config.GESTURE_SCROLL_MIN_TRAVEL
                                and abs(dy) > abs(dx_s)):      # dominant axis wins
                            # image y grows downward: hand down = scroll down
                            if arbiter.claim("scroll", which, now):
                                self._broadcast({"type": "scroll_down" if vy > 0 else "scroll_up",
                                                 "hand": which, "ts": now})
                            track.last_scroll_time = now

                    # ---- static hold-to-fire shapes ----
                    if not track.is_moving() and not grace:
                        hold_start = track.shape_since.get(shape)
                        if hold_start is None:
                            track.shape_since = {shape: now}
                        else:
                            held = now - hold_start
                            fired = False
                            # LOCK / UNLOCK: LEFT hand only. An open palm is the
                            # default resting shape, so unlock only fires as the
                            # RELEASE of a fist-lock, never on its own. Keeping
                            # this on the left also means the RIGHT fist is free
                            # to mean "click" without ever locking the UI.
                            if shape == "fist" and held >= config.GESTURE_HOLD_TIME_LOCK and not any_pointing:
                                if (lock_state == "unlocked" and arbiter.claim("lock", which, now)
                                        and now - last_lock_fire > config.GESTURE_COOLDOWN_LOCK):
                                    lock_state = "locked"
                                    last_lock_fire = now
                                    self._broadcast({"type": "lock", "hand": which, "ts": now})
                                fired = True
                            elif shape == "open_palm" and held >= config.GESTURE_HOLD_TIME_LOCK:
                                if (lock_state == "locked" and arbiter.claim("lock", which, now)
                                        and now - last_lock_fire > config.GESTURE_COOLDOWN_LOCK):
                                    lock_state = "unlocked"
                                    last_lock_fire = now
                                    self._broadcast({"type": "unlock", "hand": which, "ts": now})
                                fired = True
                            elif shape == "peace" and held >= config.GESTURE_HOLD_TIME_PEACE:
                                self._broadcast({"type": "legend_toggle", "hand": which, "ts": now})
                                fired = True
                            elif shape == "thumbs_up" and held >= config.GESTURE_HOLD_TIME_THUMBS_UP:
                                self._broadcast({"type": "confirm", "hand": which, "ts": now})
                                fired = True
                            if fired:
                                track.shape_since = {}   # re-form the shape to fire again
                    else:
                        track.shape_since = {}

                    # ---- pinch zoom, direction by hand ----
                    # Left pinch zooms in, right pinch zooms out. Only the
                    # CLOSING transition emits: firing on release too meant
                    # every deliberate zoom was undone the moment the fingers
                    # relaxed. Hysteresis (two ratios) stops a hand hovering at
                    # the boundary from oscillating, and the ratio is normalised
                    # by palm length so it holds at any camera distance.
                    if shape not in ("fist", "open_palm"):
                        pinch = _pinch_distance(lm)
                        if track.pinch_state == "open" and pinch < config.GESTURE_PINCH_CLOSE_RATIO:
                            track.pinch_state = "closed"
                            if now - track.last_pinch_fire > config.GESTURE_COOLDOWN_PINCH:
                                direction = (config.GESTURE_ZOOM_LEFT_HAND if which == "Left"
                                             else config.GESTURE_ZOOM_RIGHT_HAND)
                                self._broadcast({"type": f"zoom_{direction}", "hand": which,
                                                 "user_hand": which,
                                                 "value": round(pinch, 4), "ts": now})
                                track.last_pinch_fire = now
                        elif track.pinch_state == "closed" and pinch > config.GESTURE_PINCH_OPEN_RATIO:
                            track.pinch_state = "open"    # re-arm only; silent

                # ---- LEFT index + RIGHT fist = SELECT ----
                # The explicit combo asked for. The pointing hand stays
                # perfectly still during the click, which is what makes a
                # hand-driven cursor usable -- a same-hand click always drags
                # the pointer off target at the moment it matters.
                # Symmetric: whichever hand points, a fist on the OTHER hand
                # clicks. Requiring specifically left-point + right-fist would
                # contradict "either hand can do any operation".
                fist_hand = next((w for w in hands if shapes.get(w) == "fist"), None)
                point_hand = next((w for w in hands if pointing.get(w)), None)
                if fist_hand and point_hand and fist_hand != point_hand:
                    if select_fist_since is None:
                        select_fist_since = now
                    elif (now - select_fist_since >= config.GESTURE_SELECT_FIST_HOLD
                            and select_armed
                            and now - last_select_fire > config.GESTURE_COOLDOWN_SELECT):
                        self._broadcast({"type": "select", "ts": now})
                        last_select_fire = now
                        select_armed = False     # right hand must open again
                else:
                    select_fist_since = None
                    if fist_hand is None:
                        select_armed = True

                # ---- both hands together = Home ----
                if len(hands) == 2:
                    l_lm, r_lm = hands["Left"][0], hands["Right"][0]
                    dist = float(np.hypot(l_lm[WRIST].x - r_lm[WRIST].x,
                                          l_lm[WRIST].y - r_lm[WRIST].y))
                    if dist < 0.08 and now - last_two_hand_fire > config.GESTURE_COOLDOWN_LOCK:
                        self._broadcast({"type": "clap_home", "ts": now})
                        last_two_hand_fire = now

        finally:
            cap.release()
            landmarker.close()
            self._running = False
