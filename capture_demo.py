#!/usr/bin/env python3
"""
AI Gym Tracker - Screen Capture & Demo Recording Tool

This script demonstrates the AI Gym Tracker application and captures
screenshots or video of the workout session for documentation purposes.

Usage:
    python capture_demo.py --mode screenshots  # Capture key frames
    python capture_demo.py --mode video        # Record full session
    python capture_demo.py --mode auto         # Auto-detect best mode
"""

import cv2
import os
import sys
import time
import argparse
from datetime import datetime

def create_demo_images():
    """
    Generates demo images by launching the app and taking screenshots
    at key moments:
    - Menu screen
    - Exercise selection (hover state)
    - Countdown timer
    - Active workout with rep counting
    
    Output: PNG screenshots saved in ./demo_screenshots/
    """
    demo_dir = os.path.join(os.path.dirname(__file__), "demo_screenshots")
    os.makedirs(demo_dir, exist_ok=True)
    
    print("=" * 70)
    print("  AI GYM TRACKER - DEMO SCREENSHOT CAPTURE")
    print("=" * 70)
    print()
    print("INSTRUCTIONS:")
    print("  1. The application will launch in 3 seconds")
    print("  2. The camera window shows the AI tracking in real-time")
    print("  3. Key moments will be automatically captured:")
    print()
    print("     • Frame 1 (0s):   MENU state - exercise selection")
    print("     • Frame 2 (5s):   Hold finger over an exercise")
    print("     • Frame 3 (10s):  Exercise SELECTED for 2 seconds")
    print("     • Frame 4 (15s):  COUNTDOWN timer (preparing)")
    print("     • Frame 5 (25s):  WORKOUT active (rep tracking)")
    print("     • Frame 6 (45s):  Multiple reps completed")
    print()
    print("  Press Q to exit application at any time")
    print("  Press R to reset rep counter during workout")
    print("  Press M to return to menu")
    print()
    print("=" * 70)
    print()
    
    time.sleep(3)
    print("[Screenshot Capture] Launching application...")
    print(f"[Screenshot Capture] Screenshots will be saved to: {demo_dir}/")
    print()
    
    # Launch application and capture frames
    from gym_tracker import GymTracker, build_detectors, ensure_models
    
    ensure_models()
    print("[Screenshot Capture] Initializing detectors...")
    pose_det, hand_det = build_detectors()
    print("[Screenshot Capture] Starting application...")
    
    app = GymTracker(pose_det, hand_det)
    
    # Modified run loop with screenshot capture
    print("[Screenshot Capture] Ready to capture. Perform exercises!")
    print()
    
    frame_count = 0
    capture_frames = {0, 150, 300, 450, 600, 1200}  # Frames to capture
    screenshot_count = 0
    
    while True:
        ret, frame = app.cap.read()
        if not ret:
            print("[Error] Camera read failed.")
            break
        
        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        canvas = frame.copy()
        
        app._tick_fps()
        app.pulse_t += 0.045
        app.ts_ms += 33
        
        # Process normally
        import mediapipe as mp
        import numpy as np
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        from gym_tracker import HAND_CONNECTIONS, EXERCISE_LIST, mp_vision, mp_draw
        hand_res = app.hand_det.detect_for_video(mp_image, app.ts_ms)
        hand_pt = None
        if hand_res.hand_landmarks:
            hl = hand_res.hand_landmarks[0]
            for conn in HAND_CONNECTIONS:
                a = (int(hl[conn.start].x*W), int(hl[conn.start].y*H))
                b = (int(hl[conn.end].x*W), int(hl[conn.end].y*H))
                cv2.line(canvas, a, b, (150, 60, 140), 1, cv2.LINE_AA)
            for lm in hl:
                cv2.circle(canvas, (int(lm.x*W), int(lm.y*H)), 3, (220, 80, 180), -1)
            tip = hl[8]
            hand_pt = (int(tip.x * W), int(tip.y * H))
        
        pose_lms = None
        if app.state == app.S_WORKOUT:
            pose_res = app.pose_det.detect_for_video(mp_image, app.ts_ms)
            if pose_res.pose_landmarks:
                pose_lms = pose_res.pose_landmarks[0]
        
        # Render states
        if app.state == app.S_MENU:
            hovered = None
            if hand_pt:
                for name in EXERCISE_LIST:
                    if app._in_card(hand_pt[0], hand_pt[1], name):
                        hovered = name
                        break
            now = time.time()
            if hovered:
                if hovered != app.hover_ex:
                    app.hover_ex = hovered
                    app.hover_t = now
                    app.hover_prog = 0.0
                else:
                    app.hover_prog = min((now - app.hover_t) / app.HOVER_SEC, 1.0)
                    if app.hover_prog >= 1.0:
                        app.selected = app.hover_ex
                        app.state = app.S_COUNTDOWN
                        app.cd_start = now
                        app.hover_ex = None
                        app.hover_prog = 0.0
            else:
                app.hover_ex = None
                app.hover_t = None
                app.hover_prog = 0.0
            app._draw_menu(canvas, W, H, hand_pt)
        
        elif app.state == app.S_COUNTDOWN:
            app._gradient_bg(canvas, W, H)
            ov2 = canvas.copy()
            cv2.addWeighted(frame, 0.28, ov2, 0.72, 0, canvas)
            app._draw_countdown(canvas, W, H)
        
        elif app.state == app.S_WORKOUT:
            app._draw_workout(canvas, pose_lms, W, H)
        
        cv2.imshow("AI Gym Tracker | Screenshots being captured...", canvas)
        
        # Save screenshot at key frames
        if frame_count in capture_frames:
            screenshot_count += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            state_name = app.state.upper()
            filename = f"frame_{screenshot_count:02d}_{state_name}_{timestamp}.png"
            filepath = os.path.join(demo_dir, filename)
            
            cv2.imwrite(filepath, canvas)
            print(f"[Screenshot {screenshot_count}] Saved: {filename}")
            print(f"    State: {app.state} | Frame: {frame_count} | FPS: {app.fps}")
            print()
        
        frame_count += 1
        
        # Keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # Q or Esc
            print("[Screenshot Capture] User exited application")
            break
        elif key == ord('r'):
            app.rep_counter.reset()
        elif key == ord('m'):
            app.state = app.S_MENU
            app.selected = None
            app.hover_ex = None
            app.hover_prog = 0.0
    
    app.cap.release()
    cv2.destroyAllWindows()
    app.pose_det.close()
    app.hand_det.close()
    
    print()
    print("=" * 70)
    print(f"[Screenshot Capture] Complete! {screenshot_count} screenshots saved")
    print(f"[Screenshot Capture] Location: {demo_dir}/")
    print("=" * 70)
    print()
    return demo_dir


def create_demo_video():
    """
    Records a complete workout session as MP4 video.
    
    Captures:
    - Menu interface
    - Exercise selection
    - Countdown
    - Live rep counting with pose overlay
    
    Output: demo_video.mp4 in the project root
    """
    video_path = os.path.join(os.path.dirname(__file__), "demo_workout.mp4")
    
    print("=" * 70)
    print("  AI GYM TRACKER - DEMO VIDEO RECORDING")
    print("=" * 70)
    print()
    print("INSTRUCTIONS:")
    print("  1. Application launches in 2 seconds")
    print("  2. Perform a complete workout session:")
    print()
    print("     • Select an exercise from the menu")
    print("     • Wait for countdown (5 seconds)")
    print("     • Perform 3-5 repetitions")
    print("     • Observe rep counting and feedback")
    print()
    print("  3. Press Q to stop recording")
    print()
    print("=" * 70)
    print()
    
    time.sleep(2)
    
    from gym_tracker import GymTracker, build_detectors, ensure_models
    import mediapipe as mp
    import numpy as np
    from gym_tracker import HAND_CONNECTIONS, EXERCISE_LIST
    
    ensure_models()
    print("[Video Recording] Initializing detectors...")
    pose_det, hand_det = build_detectors()
    
    app = GymTracker(pose_det, hand_det)
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    out = cv2.VideoWriter(video_path, fourcc, 30.0, (1280, 720))
    
    print("[Video Recording] Starting capture...")
    print(f"[Video Recording] Output: {video_path}")
    print()
    
    frame_count = 0
    while True:
        ret, frame = app.cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]
        canvas = frame.copy()
        
        app._tick_fps()
        app.pulse_t += 0.045
        app.ts_ms += 33
        
        # Detection
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        hand_res = app.hand_det.detect_for_video(mp_image, app.ts_ms)
        hand_pt = None
        if hand_res.hand_landmarks:
            hl = hand_res.hand_landmarks[0]
            for conn in HAND_CONNECTIONS:
                a = (int(hl[conn.start].x*W), int(hl[conn.start].y*H))
                b = (int(hl[conn.end].x*W), int(hl[conn.end].y*H))
                cv2.line(canvas, a, b, (150, 60, 140), 1, cv2.LINE_AA)
            for lm in hl:
                cv2.circle(canvas, (int(lm.x*W), int(lm.y*H)), 3, (220, 80, 180), -1)
            tip = hl[8]
            hand_pt = (int(tip.x * W), int(tip.y * H))
        
        pose_lms = None
        if app.state == app.S_WORKOUT:
            pose_res = app.pose_det.detect_for_video(mp_image, app.ts_ms)
            if pose_res.pose_landmarks:
                pose_lms = pose_res.pose_landmarks[0]
        
        # Render
        if app.state == app.S_MENU:
            hovered = None
            if hand_pt:
                for name in EXERCISE_LIST:
                    if app._in_card(hand_pt[0], hand_pt[1], name):
                        hovered = name
                        break
            now = time.time()
            if hovered:
                if hovered != app.hover_ex:
                    app.hover_ex = hovered
                    app.hover_t = now
                    app.hover_prog = 0.0
                else:
                    app.hover_prog = min((now - app.hover_t) / app.HOVER_SEC, 1.0)
                    if app.hover_prog >= 1.0:
                        app.selected = app.hover_ex
                        app.state = app.S_COUNTDOWN
                        app.cd_start = now
                        app.hover_ex = None
                        app.hover_prog = 0.0
            else:
                app.hover_ex = None
                app.hover_t = None
                app.hover_prog = 0.0
            app._draw_menu(canvas, W, H, hand_pt)
        
        elif app.state == app.S_COUNTDOWN:
            app._gradient_bg(canvas, W, H)
            ov2 = canvas.copy()
            cv2.addWeighted(frame, 0.28, ov2, 0.72, 0, canvas)
            app._draw_countdown(canvas, W, H)
        
        elif app.state == app.S_WORKOUT:
            app._draw_workout(canvas, pose_lms, W, H)
        
        # Write frame to video
        out.write(canvas)
        cv2.imshow("AI Gym Tracker - Recording...", canvas)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"[Video Recording] {frame_count} frames recorded ({frame_count/30:.1f}s)")
        
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            print("[Video Recording] User stopped recording")
            break
        elif key == ord('r'):
            app.rep_counter.reset()
        elif key == ord('m'):
            app.state = app.S_MENU
            app.selected = None
            app.hover_ex = None
            app.hover_prog = 0.0
    
    out.release()
    app.cap.release()
    cv2.destroyAllWindows()
    app.pose_det.close()
    app.hand_det.close()
    
    print()
    print("=" * 70)
    print(f"[Video Recording] Complete! {frame_count} frames recorded")
    print(f"[Video Recording] Duration: {frame_count/30:.1f} seconds")
    print(f"[Video Recording] Output: {video_path}")
    print("=" * 70)
    print()
    return video_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Capture demo screenshots or video of AI Gym Tracker"
    )
    parser.add_argument("--mode", choices=["screenshots", "video", "auto"],
                       default="auto",
                       help="Capture mode: screenshots, video, or auto-detect")
    
    args = parser.parse_args()
    
    if args.mode == "auto":
        print("\n[Demo Capture] Auto-mode: Capturing screenshots...")
        result_path = create_demo_images()
    elif args.mode == "screenshots":
        result_path = create_demo_images()
    elif args.mode == "video":
        result_path = create_demo_video()
    
    print()
    print(f"✓ Demo files ready! Check: {result_path}")
    print()
