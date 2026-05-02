"""
╔═════════════════════════════════════════════════════════════════════════════╗
║                     AI GYM TRACKER                                          ║
║         Advanced Real-time Fitness Tracking with Computer Vision            ║
╚═════════════════════════════════════════════════════════════════════════════╝

DESCRIPTION:
  AI-powered workout tracker that uses webcam + MediaPipe to detect body pose
  and hand gestures in real-time. Automatically counts reps and provides form
  feedback for 4 exercises: Bicep Curls, Squats, Push-ups, Shoulder Press.

KEY FEATURES:
  • Hand gesture recognition for menu navigation (hold finger 2 seconds)
  • Full-body pose detection with skeleton visualization  
  • Real-time repetition counting using angle thresholds
  • Interactive UI with visual feedback & coaching tips
  • FPS monitoring & countdown timer between workouts
  • Auto-downloads MediaPipe models (~50MB) on first run

COMPATIBILITY: MediaPipe >= 0.10, Python 3.8+, OpenCV >= 4.8
"""

import cv2              # Image processing & video capture/display
import numpy as np      # Numerical computations (angles, vectors)
import time            # Timing for FPS tracking & countdowns
import math            # Trigonometric functions for visualization
import os              # Path handling for model files
import sys             # System operations & error handling
import urllib.request  # Automatic model file downloads
import warnings        # Suppress TensorFlow/MediaPipe warnings
import logging         # Control logging verbosity

# ═══════════════════════════ SUPPRESS VERBOSE WARNINGS ═══════════════════════
# MediaPipe and TensorFlow emit harmless warnings that clutter console output.
# These are suppressed while keeping all functionality intact.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # TensorFlow: 3=ERROR only
warnings.filterwarnings('ignore', category=FutureWarning)  # Ignore deprecated
logging.getLogger('tensorflow').setLevel(logging.ERROR)    # Silence TensorFlow
logging.getLogger('absl').setLevel(logging.ERROR)          # Silence absl
# ════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════ MODEL AUTO-DOWNLOAD ═══════════════════════════════════════════════
# MediaPipe models must be downloaded once from Google's servers (~50MB total).
# They are reused in all subsequent runs (stored in ./models/ directory).

MODELS_DIR   = os.path.join(os.path.dirname(__file__), "models")
POSE_MODEL   = os.path.join(MODELS_DIR, "pose_landmarker_full.task")    # ~40MB, detects 33 body landmarks
HAND_MODEL   = os.path.join(MODELS_DIR, "hand_landmarker.task")         # ~10MB, detects 21 hand landmarks

POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def _download(url: str, dest: str, label: str):
    """
    Downloads a model file from MediaPipe's official storage with progress bar.
    
    Args:
        url (str): Remote file URL
        dest (str): Local file destination path
        label (str): Display name for user feedback (e.g., 'Pose Landmarker')
    
    If download fails, user can manually download and place files in models/ dir.
    """
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  Downloading {label}...")

    def _progress(block, block_size, total):
        """Callback function for download progress - shows percentage & bar"""
        if total > 0:
            pct = min(block * block_size / total * 100, 100)
            bar = int(pct / 5)  # 20-character progress bar
            print(f"\r  [{'█'*bar}{'░'*(20-bar)}] {pct:.0f}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, dest, _progress)
        print()
    except Exception as e:
        print(f"\n  ERROR downloading {label}: {e}")
        print(f"  Please download manually from:\n  {url}\n  and save to: {dest}")
        sys.exit(1)


def ensure_models():
    missing = []
    if not os.path.exists(POSE_MODEL) or os.path.getsize(POSE_MODEL) < 1000:
        missing.append(("Pose Landmarker", POSE_URL, POSE_MODEL))
    if not os.path.exists(HAND_MODEL) or os.path.getsize(HAND_MODEL) < 1000:
        missing.append(("Hand Landmarker", HAND_URL, HAND_MODEL))

    if missing:
        print("=" * 55)
        print("  First-run setup: downloading MediaPipe models...")
        print("=" * 55)
        for label, url, dest in missing:
            _download(url, dest, label)
        print("  Models ready!\n")


# ─────────────────────────── MediaPipe setup ────────────────────────────────

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import (
    PoseLandmarker, PoseLandmarkerOptions,
    HandLandmarker, HandLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.vision import drawing_utils as mp_draw
from mediapipe.tasks.python.vision import drawing_styles as mp_styles

PL = mp_vision.PoseLandmark

POSE_CONNECTIONS = mp_vision.PoseLandmarksConnections.POSE_LANDMARKS
HAND_CONNECTIONS = mp_vision.HandLandmarksConnections.HAND_CONNECTIONS


def build_detectors():
    """
    Initializes MediaPipe pose & hand detectors with optimized settings.
    
    Returns:
        tuple: (PoseLandmarker, HandLandmarker) - ready for VIDEO mode detection
    
    Configuration Details:
        • RunningMode.VIDEO: Process frames sequentially with temporal tracking
        • num_poses/hands=1: Single-user mode (no multi-person detection)
        • min_*_confidence=0.6: Thresholds balancing accuracy vs false positives
    """
    # Suppress verbose MediaPipe C++ warnings during detector initialization
    _devnull = os.open(os.devnull, os.O_WRONLY)
    _old_stderr = os.dup(2)
    os.dup2(_devnull, 2)
    
    try:
        pose_opts = PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=RunningMode.VIDEO,  # Enables temporal landmark tracking
            num_poses=1,      # Single user only
            min_pose_detection_confidence=0.6,    # Detection quality threshold
            min_pose_presence_confidence=0.6,     # Presence confidence per frame
            min_tracking_confidence=0.6,          # Tracking stability threshold
            output_segmentation_masks=False,      # Not needed for rep tracking
        )
        hand_opts = HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        pose_det = PoseLandmarker.create_from_options(pose_opts)
        hand_det = HandLandmarker.create_from_options(hand_opts)
    finally:
        # Restore normal stderr output
        os.dup2(_old_stderr, 2)
        os.close(_old_stderr)
        os.close(_devnull)
    
    return pose_det, hand_det


# ─────────────────────────── Colours & fonts ────────────────────────────────

C_ACCENT   = (255, 140,   0)
C_GREEN    = ( 50, 220, 100)
C_BLUE     = ( 80, 180, 255)
C_PINK     = (220,  80, 180)
C_WHITE    = (255, 255, 255)
C_DARK     = ( 20,  20,  30)
C_CARD_BG  = ( 40,  40,  55)
C_CARD_HOV = ( 55, 100, 175)

FONT      = cv2.FONT_HERSHEY_DUPLEX
FONT_BOLD = cv2.FONT_HERSHEY_SIMPLEX

# ─────────────────────────── Exercises ──────────────────────────────────────

EXERCISES = {
    "Bicep Curls":    {"color": (255, 120,  60), "icon": "curl"},
    "Squats":         {"color": ( 60, 180, 255), "icon": "squat"},
    "Push-ups":       {"color": ( 80, 220, 120), "icon": "pushup"},
    "Shoulder Press": {"color": (220, 100, 220), "icon": "press"},
}
EXERCISE_LIST = list(EXERCISES.keys())

# ─────────────────────────── Utility helpers ────────────────────────────────

def angle3(a, b, c):
    """
    Calculates the 3-point angle ABC (in degrees) using vector dot product.
    
    Args:
        a, b, c: Point coordinates as tuples/lists (x, y)
                 'b' is the VERTEX where angle is measured
    
    Returns:
        float: Angle in degrees (0-180)
    
    Mathematical Approach:
        • Create vectors BA and BC from vertex to endpoints
        • Use dot product: cos(angle) = (BA·BC) / (|BA| × |BC|)
        • Convert radians to degrees
        • Clamp to [-1, 1] to handle floating-point errors
    
    Application in Rep Counting:
        Bicep Curls → Elbow angle: 45° to 155°
        Squats → Knee angle: 90° to 165°
        Push-ups → Elbow angle: 75° to 158°
        Shoulder Press → Elbow angle: 65° to 158°
    """
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc  = a - b, c - b  # Vectors from vertex to endpoints
    cos_v   = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)  # 1e-9 prevents div by 0
    return float(np.degrees(np.arccos(np.clip(cos_v, -1.0, 1.0))))


def lm_px(lm_list, idx, W, H):
    lm = lm_list[idx]
    return int(lm.x * W), int(lm.y * H)


def draw_text_bg(img, text, pos, font=FONT, scale=0.9, color=C_WHITE,
                 thickness=2, outline=(10, 10, 20)):
    x, y = pos
    for dx, dy in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, text, (x+dx, y+dy), font, scale, outline, thickness+2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def rounded_rect_fill(img, x, y, w, h, r, color, alpha=0.72):
    overlay = img.copy()
    pts = np.concatenate([
        cv2.ellipse2Poly((x+r,   y+r),   (r, r), 180, 0, 90, 4),
        cv2.ellipse2Poly((x+w-r, y+r),   (r, r), 270, 0, 90, 4),
        cv2.ellipse2Poly((x+w-r, y+h-r), (r, r),   0, 0, 90, 4),
        cv2.ellipse2Poly((x+r,   y+h-r), (r, r),  90, 0, 90, 4),
    ])
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def rounded_rect_outline(img, x, y, w, h, r, color, thickness=2):
    pts = np.concatenate([
        cv2.ellipse2Poly((x+r,   y+r),   (r, r), 180, 0, 90, 4),
        cv2.ellipse2Poly((x+w-r, y+r),   (r, r), 270, 0, 90, 4),
        cv2.ellipse2Poly((x+w-r, y+h-r), (r, r),   0, 0, 90, 4),
        cv2.ellipse2Poly((x+r,   y+h-r), (r, r),  90, 0, 90, 4),
    ])
    cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)


def glow_dot(img, cx, cy, r, color):
    for i in range(5, 0, -1):
        ov = img.copy()
        cv2.circle(ov, (cx, cy), r + i * 3, color, -1)
        cv2.addWeighted(ov, 0.12, img, 0.88, 0, img)
    cv2.circle(img, (cx, cy), r, color, -1)


def draw_icon(img, kind, cx, cy, size, color, lw=2):
    s = max(size // 5, 1)
    if kind == "curl":
        cv2.circle(img, (cx, cy - size//2), s, color, -1)
        cv2.line(img, (cx, cy-size//2+s), (cx, cy), color, lw)
        cv2.line(img, (cx, cy-size//4), (cx-s*2, cy-size//3), color, lw)
        cv2.line(img, (cx-s*2, cy-size//3), (cx-s*3, cy-size//8), color, lw)
        cv2.line(img, (cx, cy-size//4), (cx+s*2, cy-size//6), color, lw)
        cv2.line(img, (cx+s*2, cy-size//6), (cx+s*3, cy+size//4), color, lw)
        cv2.line(img, (cx, cy), (cx-s*2, cy+size//2), color, lw)
        cv2.line(img, (cx, cy), (cx+s*2, cy+size//2), color, lw)
    elif kind == "squat":
        cv2.circle(img, (cx, cy-size//2), s, color, -1)
        b = cy + size//8
        cv2.line(img, (cx, cy-size//2+s), (cx, b-s), color, lw)
        cv2.line(img, (cx, b-s), (cx-s*2, b+size//4), color, lw)
        cv2.line(img, (cx, b-s), (cx+s*2, b+size//4), color, lw)
        cv2.line(img, (cx-s*2, b+size//4), (cx-s, b+size//2), color, lw)
        cv2.line(img, (cx+s*2, b+size//4), (cx+s, b+size//2), color, lw)
        cv2.line(img, (cx, b-s), (cx-s*3, b), color, lw)
        cv2.line(img, (cx, b-s), (cx+s*3, b), color, lw)
    elif kind == "pushup":
        cv2.circle(img, (cx-size//3, cy-s), s, color, -1)
        cv2.line(img, (cx-size//3+s, cy-s), (cx+size//3, cy), color, lw)
        cv2.line(img, (cx-size//4, cy-s), (cx-size//4, cy+s*2), color, lw)
        cv2.line(img, (cx+size//4, cy), (cx+size//4, cy+s*2), color, lw)
    elif kind == "press":
        cv2.circle(img, (cx, cy-size//2), s, color, -1)
        cv2.line(img, (cx, cy-size//2+s), (cx, cy), color, lw)
        cv2.line(img, (cx-s*3, cy-size//2), (cx+s*3, cy-size//2), color, lw+1)
        cv2.line(img, (cx, cy-size//2), (cx-s*3, cy-size//2+s), color, lw)
        cv2.line(img, (cx, cy-size//2), (cx+s*3, cy-size//2+s), color, lw)
        cv2.line(img, (cx, cy), (cx-s*2, cy+size//2), color, lw)
        cv2.line(img, (cx, cy), (cx+s*2, cy+size//2), color, lw)


def draw_skeleton(img, landmarks, W, H, connections,
                  dot_color=C_PINK, line_color=C_BLUE, r=4, lw=2):
    """
    Draws the body skeleton on the frame.
    
    Args:
        img: OpenCV image to draw on
        landmarks: List of MediaPipe landmark objects with (x, y) normalized coordinates
        W, H: Frame width/height for coordinate scaling
        connections: List of landmark connection pairs (defines skeleton structure)
        dot_color, line_color: RGB tuples for visualization
        r: Radius of joint circles in pixels
        lw: Line width for skeleton connections
    
    Visualization: Pink circles at joints, blue lines connecting them
    """
    pts = [(int(lm.x * W), int(lm.y * H)) for lm in landmarks]  # Scale to pixel coordinates
    for conn in connections:
        a, b = conn.start, conn.end
        if 0 <= a < len(pts) and 0 <= b < len(pts):
            cv2.line(img, pts[a], pts[b], line_color, lw, cv2.LINE_AA)  # Draw skeleton
    for pt in pts:
        cv2.circle(img, pt, r, dot_color, -1, cv2.LINE_AA)  # Draw joint circles


# ═══════════════════════════ REPETITION COUNTER ═══════════════════════════════════════════════
# Core engine for rep counting. Uses angle-based state machine for each exercise.
# STATE MACHINE: [None] → [down] → [up] → [down]... (increment on down→up transition)

class RepCounter:
    """
    Tracks exercise repetitions using angle-based state transitions.
    
    State Machine Logic:
        Position 'down': Exercise in starting position (arm extended, etc.)
        Position 'up': Exercise at peak/contracted position
        Rep Count Trigger: Transition from 'down' → 'up' (not up → down)
    
    Each exercise checks different joint angles:
        Bicep Curls: Right elbow angle (45° curl, 155° extended)
        Squats: Right knee angle (90° down, 165° up)
        Push-ups: Right elbow angle (75° down, 158° extended)
        Shoulder Press: Right elbow angle (65° down, 158° overhead)
    """
    def __init__(self):
        self.count    = 0        # Total reps in current workout
        self.stage    = None     # Current phase: 'up', 'down', or None
        self.angle    = 0.0      # Current measured joint angle
        self.feedback = ""       # Coaching message shown to user

    def reset(self):
        self.__init__()

    def _curl(self, lm, W, H):
        """
        Bicep Curl Detection - Elbow angle based counting
        
        Exercise Form:
            Down: Arm extended at side (angle > 155°)
            Up: Arm fully flexed (angle < 45°)
        
        Landmarks Used:
            Shoulder → Elbow → Wrist (measures angle at elbow)
        """
        sh = lm_px(lm, PL.RIGHT_SHOULDER.value, W, H)  # Shoulder pivot point
        el = lm_px(lm, PL.RIGHT_ELBOW.value,    W, H)  # Elbow (vertex for angle)
        wr = lm_px(lm, PL.RIGHT_WRIST.value,    W, H)  # Wrist endpoint
        self.angle = angle3(sh, el, wr)  # Calculate elbow angle
        if self.angle > 155:
            self.stage = "down";  self.feedback = "Curl up!"
        if self.angle < 45 and self.stage == "down":
            self.stage = "up";    self.count += 1;  self.feedback = "Great rep!"
        return el  # Return elbow for visualization

    def _squat(self, lm, W, H):
        """
        Squat Detection - Knee angle based counting
        
        Exercise Form:
            Up: Standing fully (angle > 165°)
            Down: Below 90° knee angle (angle < 90°)
        
        Landmarks: Hip → Knee → Ankle (measures angle at knee)
        """
        hip   = lm_px(lm, PL.RIGHT_HIP.value,   W, H)
        knee  = lm_px(lm, PL.RIGHT_KNEE.value,  W, H)  # Vertex for angle
        ankle = lm_px(lm, PL.RIGHT_ANKLE.value, W, H)
        self.angle = angle3(hip, knee, ankle)
        if self.angle > 165:
            self.stage = "up";   self.feedback = "Squat down!"
        if self.angle < 90 and self.stage == "up":
            self.stage = "down"; self.count += 1;  self.feedback = "Stand up!"
        return knee

    def _pushup(self, lm, W, H):
        """
        Push-up Detection - Elbow angle based counting
        
        Exercise Form:
            Up: Arms extended (angle > 158°)
            Down: Elbows bent (angle < 75°)
        """
        sh = lm_px(lm, PL.RIGHT_SHOULDER.value, W, H)
        el = lm_px(lm, PL.RIGHT_ELBOW.value,    W, H)
        wr = lm_px(lm, PL.RIGHT_WRIST.value,    W, H)
        self.angle = angle3(sh, el, wr)
        if self.angle > 158:
            self.stage = "up";   self.feedback = "Go down!"
        if self.angle < 75 and self.stage == "up":
            self.stage = "down"; self.count += 1;  self.feedback = "Push up!"
        return el

    def _press(self, lm, W, H):
        """
        Shoulder Press Detection - Elbow angle based counting
        
        Exercise Form:
            Down: Arms at shoulder height (angle < 65°)
            Up: Arms fully overhead (angle > 158°)
        """
        sh = lm_px(lm, PL.RIGHT_SHOULDER.value, W, H)
        el = lm_px(lm, PL.RIGHT_ELBOW.value,    W, H)
        wr = lm_px(lm, PL.RIGHT_WRIST.value,    W, H)
        self.angle = angle3(sh, el, wr)
        if self.angle < 65:
            self.stage = "down"; self.feedback = "Press up!"
        if self.angle > 158 and self.stage == "down":
            self.stage = "up";   self.count += 1;  self.feedback = "Lower slowly!"
        return el

    def process(self, exercise, lm, W, H):
        try:
            if exercise == "Bicep Curls":    return self._curl(lm,   W, H)
            if exercise == "Squats":         return self._squat(lm,  W, H)
            if exercise == "Push-ups":       return self._pushup(lm, W, H)
            if exercise == "Shoulder Press": return self._press(lm,  W, H)
        except Exception:
            pass
        return None


# ═══════════════════════════ MAIN APPLICATION ═════════════════════════════════════════════════
# GymTracker: Complete UI + state management + MediaPipe integration
# States: MENU (exercise selection) → COUNTDOWN (prepare) → WORKOUT (rep tracking)

class GymTracker:
    """
    Main application controller managing UI, state transitions, and detection pipeline.
    
    STATE MACHINE:
        S_MENU      : Exercise selection via hand gestures
        S_COUNTDOWN : 5-second preparation countdown
        S_WORKOUT   : Active rep tracking with live feedback
    
    INTERACTION FLOW:
        1. User points finger at exercise card on MENU screen
        2. Hold for 2 seconds → hover progress bar fills
        3. Transition to COUNTDOWN (5 seconds)
        4. Transition to WORKOUT (pose detection starts)
        5. Reps counted in real-time with visual/text feedback
        6. User controls: Q=quit, R=reset counter, M=back to menu
    """
    S_MENU      = "menu"       # Exercise selection state
    S_COUNTDOWN = "countdown"  # Preparation timer state
    S_WORKOUT   = "workout"    # Active workout state

    HOVER_SEC     = 2.0  # Hover duration required to select exercise
    COUNTDOWN_SEC = 5    # Seconds before workout begins

    def __init__(self, pose_det, hand_det):
        self.pose_det = pose_det
        self.hand_det = hand_det

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("[Error] Cannot open webcam!")
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.state       = self.S_MENU
        self.selected    = None
        self.hover_ex    = None
        self.hover_t     = None
        self.hover_prog  = 0.0
        self.cd_start    = None
        self.sess_start  = None
        self.rep_counter = RepCounter()

        self.card_rects  = {}
        self.pulse_t     = 0.0
        self.ts_ms       = 0

        self._fps_t      = time.time()
        self._fps_cnt    = 0
        self.fps         = 0

        cv2.namedWindow("AI Gym Tracker", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("AI Gym Tracker", 1280, 720)

    def _tick_fps(self):
        self._fps_cnt += 1
        now = time.time()
        if now - self._fps_t >= 1.0:
            self.fps      = self._fps_cnt
            self._fps_cnt = 0
            self._fps_t   = now

    def _layout_cards(self, W, H):
        n   = len(EXERCISE_LIST)
        mg  = int(W * 0.035)
        cw  = int((W - mg * (n + 1)) / n)
        ch  = int(H * 0.44)
        cy  = int(H * 0.33)
        self.card_rects = {
            name: (mg + i * (cw + mg), cy, cw, ch)
            for i, name in enumerate(EXERCISE_LIST)
        }

    def _in_card(self, px, py, name):
        if name not in self.card_rects:
            return False
        cx, cy, cw, ch = self.card_rects[name]
        return cx <= px <= cx + cw and cy <= py <= cy + ch

    def _gradient_bg(self, img, W, H):
        for row in range(H):
            t = row / H
            v = int(18 + t * 8)
            img[row, :] = (v, v, v + 14)

    def _draw_menu(self, img, W, H, hand_pt):
        self._gradient_bg(img, W, H)

        bar_h = int(H * 0.20)
        ov = img.copy()
        cv2.rectangle(ov, (0, 0), (W, bar_h), (12, 12, 22), -1)
        cv2.addWeighted(ov, 0.82, img, 0.18, 0, img)

        ts = W / 680
        draw_text_bg(img, "AI  GYM  TRACKER",
                     (int(W * 0.21), int(bar_h * 0.62)),
                     scale=ts, color=C_ACCENT, thickness=3)
        draw_text_bg(img, "Hold your finger over an exercise  (2 sec)  to select",
                     (int(W * 0.1), int(bar_h * 0.89)),
                     scale=W / 1700, color=C_BLUE, thickness=1)

        self._layout_cards(W, H)
        pulse = 0.5 + 0.5 * math.sin(self.pulse_t * 3)

        for name, info in EXERCISES.items():
            cx, cy, cw, ch = self.card_rects[name]
            color   = info["color"]
            is_hov  = (name == self.hover_ex)
            bg      = C_CARD_HOV if is_hov else C_CARD_BG
            alpha   = 0.82 if is_hov else 0.58
            rounded_rect_fill(img, cx, cy, cw, ch, 18, bg, alpha)

            bc_f = 0.7 + 0.3 * pulse if is_hov else 0.55
            border_col = tuple(int(c * bc_f) for c in color)
            rounded_rect_outline(img, cx, cy, cw, ch, 18, border_col, 3 if is_hov else 2)

            icon_sz = int(min(cw, ch) * 0.36)
            draw_icon(img, info["icon"],
                      cx + cw//2, cy + int(ch * 0.40),
                      icon_sz, color, lw=max(2, icon_sz//15))

            ts2 = W / 1750
            (tw, _), _ = cv2.getTextSize(name, FONT, ts2, 2)
            draw_text_bg(img, name,
                         (cx + (cw - tw)//2, cy + int(ch * 0.83)),
                         scale=ts2, color=C_WHITE, thickness=2)

            if is_hov and self.hover_prog > 0:
                bx, by2 = cx + 10, cy + ch - 16
                bw = cw - 20
                cv2.rectangle(img, (bx, by2), (bx+bw, by2+9), (45, 45, 60), -1)
                cv2.rectangle(img, (bx, by2), (bx+int(bw*self.hover_prog), by2+9), color, -1)

        if hand_pt:
            glow_dot(img, hand_pt[0], hand_pt[1], 11, C_PINK)

        cv2.putText(img, f"FPS {self.fps}", (8, H-8),
                    FONT, 0.48, (90, 90, 110), 1, cv2.LINE_AA)

    def _draw_countdown(self, img, W, H):
        elapsed   = time.time() - self.cd_start
        remaining = self.COUNTDOWN_SEC - elapsed
        if remaining <= 0:
            self.state      = self.S_WORKOUT
            self.sess_start = time.time()
            self.rep_counter.reset()
            return

        self._gradient_bg(img, W, H)
        info  = EXERCISES[self.selected]
        color = info["color"]
        cx, cy = W//2, H//2
        R      = int(min(W, H) * 0.20)

        cv2.circle(img, (cx, cy), R+12, (38, 38, 52), -1)
        arc_end = int(360 * (1 - remaining / self.COUNTDOWN_SEC))
        cv2.ellipse(img, (cx, cy), (R+6, R+6), -90, 0, arc_end, color, 10)
        cv2.circle(img, (cx, cy), R, (28, 28, 42), -1)

        num = str(int(math.ceil(remaining)))
        (tw, th), _ = cv2.getTextSize(num, FONT_BOLD, 6.5, 5)
        draw_text_bg(img, num, (cx - tw//2, cy + th//2),
                     font=FONT_BOLD, scale=6.5, color=color, thickness=5)

        draw_text_bg(img, "Get ready for",
                     (int(W*0.28), int(H*0.18)), scale=W/900, color=C_WHITE, thickness=2)
        draw_text_bg(img, self.selected,
                     (int(W*0.22), int(H*0.28)), scale=W/650, color=color, thickness=3)

    def _draw_workout(self, img, pose_lms, W, H):
        info  = EXERCISES[self.selected]
        color = info["color"]
        joint = None

        if pose_lms:
            draw_skeleton(img, pose_lms, W, H, POSE_CONNECTIONS,
                          dot_color=C_PINK, line_color=C_BLUE)
            joint = self.rep_counter.process(self.selected, pose_lms, W, H)

        panel_w = int(W * 0.23)
        ov = img.copy()
        cv2.rectangle(ov, (0, 0), (panel_w, H), (12, 12, 22), -1)
        cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)

        draw_text_bg(img, self.selected, (10, 46), scale=W/1450, color=color, thickness=2)

        rc_x = panel_w // 2
        rc_y = int(H * 0.27)
        rc_r = int(panel_w * 0.29)
        cv2.circle(img, (rc_x, rc_y), rc_r + 5, (45, 45, 62), -1)
        cv2.circle(img, (rc_x, rc_y), rc_r,     color,         4)
        rep_s = str(self.rep_counter.count)
        (tw, th), _ = cv2.getTextSize(rep_s, FONT_BOLD, 3.6, 4)
        draw_text_bg(img, rep_s, (rc_x - tw//2, rc_y + th//2),
                     font=FONT_BOLD, scale=3.6, color=C_WHITE, thickness=4)
        draw_text_bg(img, "REPS", (rc_x - 22, rc_y + rc_r + 24),
                     scale=0.68, color=C_ACCENT, thickness=2)

        if joint:
            jx, jy = joint
            ang    = int(self.rep_counter.angle)
            cv2.ellipse(img, (jx, jy), (38, 38), 0, 0, ang, color, 3)
            draw_text_bg(img, f"{ang}°", (jx+42, jy+6), scale=0.58, color=color, thickness=1)

        stage_col = C_GREEN if self.rep_counter.stage == "up" else C_BLUE
        draw_text_bg(img,
                     self.rep_counter.stage.upper() if self.rep_counter.stage else "---",
                     (12, int(H * 0.51)), scale=W/1250, color=stage_col, thickness=2)

        draw_text_bg(img, self.rep_counter.feedback,
                     (10, int(H * 0.63)), scale=W/1850, color=C_WHITE, thickness=1)

        elapsed = int(time.time() - self.sess_start)
        m, s = divmod(elapsed, 60)
        draw_text_bg(img, f"{m:02d}:{s:02d}",
                     (12, int(H * 0.77)), scale=W/1550, color=C_ACCENT, thickness=2)

        draw_text_bg(img, "Q=quit  R=reset  M=menu",
                     (int(W * 0.32), H - 12), scale=W/2400, color=(90, 90, 110), thickness=1)
        cv2.putText(img, f"FPS {self.fps}", (W-88, H-8),
                    FONT, 0.48, (90, 90, 110), 1, cv2.LINE_AA)

    def run(self):
        print("[AI Gym Tracker] Running!  Q=quit  R=reset  M=menu")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[Error] Camera read failed.")
                break

            frame  = cv2.flip(frame, 1)
            H, W   = frame.shape[:2]
            canvas = frame.copy()
            self._tick_fps()
            self.pulse_t += 0.045
            self.ts_ms   += 33

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            hand_res = self.hand_det.detect_for_video(mp_image, self.ts_ms)
            hand_pt  = None
            if hand_res.hand_landmarks:
                hl = hand_res.hand_landmarks[0]
                for conn in HAND_CONNECTIONS:
                    a = (int(hl[conn.start].x*W), int(hl[conn.start].y*H))
                    b = (int(hl[conn.end].x*W),   int(hl[conn.end].y*H))
                    cv2.line(canvas, a, b, (150, 60, 140), 1, cv2.LINE_AA)
                for lm in hl:
                    cv2.circle(canvas, (int(lm.x*W), int(lm.y*H)), 3, C_PINK, -1)
                tip = hl[8]
                hand_pt = (int(tip.x * W), int(tip.y * H))

            pose_lms = None
            if self.state == self.S_WORKOUT:
                pose_res = self.pose_det.detect_for_video(mp_image, self.ts_ms)
                if pose_res.pose_landmarks:
                    pose_lms = pose_res.pose_landmarks[0]

            if self.state == self.S_MENU:
                hovered = None
                if hand_pt:
                    for name in EXERCISE_LIST:
                        if self._in_card(hand_pt[0], hand_pt[1], name):
                            hovered = name
                            break

                now = time.time()
                if hovered:
                    if hovered != self.hover_ex:
                        self.hover_ex   = hovered
                        self.hover_t    = now
                        self.hover_prog = 0.0
                    else:
                        self.hover_prog = min((now - self.hover_t) / self.HOVER_SEC, 1.0)
                        if self.hover_prog >= 1.0:
                            self.selected   = self.hover_ex
                            self.state      = self.S_COUNTDOWN
                            self.cd_start   = now
                            self.hover_ex   = None
                            self.hover_prog = 0.0
                else:
                    self.hover_ex   = None
                    self.hover_t    = None
                    self.hover_prog = 0.0

                self._draw_menu(canvas, W, H, hand_pt)

            elif self.state == self.S_COUNTDOWN:
                self._gradient_bg(canvas, W, H)
                ov2 = canvas.copy()
                cv2.addWeighted(frame, 0.28, ov2, 0.72, 0, canvas)
                self._draw_countdown(canvas, W, H)

            elif self.state == self.S_WORKOUT:
                self._draw_workout(canvas, pose_lms, W, H)

            cv2.imshow("AI Gym Tracker", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('r'):
                self.rep_counter.reset()
            elif key == ord('m'):
                self.state      = self.S_MENU
                self.selected   = None
                self.hover_ex   = None
                self.hover_prog = 0.0

        self.cap.release()
        cv2.destroyAllWindows()
        self.pose_det.close()
        self.hand_det.close()


# ─────────────────────────── Entry point ────────────────────────────────────

if __name__ == "__main__":
    ensure_models()
    print("[AI Gym Tracker] Initialising detectors...")
    pose_det, hand_det = build_detectors()
    print("[AI Gym Tracker] Done. Opening camera...")
    app = GymTracker(pose_det, hand_det)
    app.run()