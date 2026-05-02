# AI Gym Tracker

A real-time fitness tracking application that uses your webcam to automatically count exercise repetitions. The app uses MediaPipe for pose and hand detection, allowing hands-free control through gestures.

## Installation

First, install the required packages:

```bash
pip install -r requirements.txt
```

The app requires Python 3.8 or higher.

## Running the App

To start the application:

```bash
python gym_tracker.py
```

On the first run, the app will download two AI models (about 50MB total) from Google's servers. This requires an internet connection, but after download, the app works completely offline.

## How to Use

The app has three main screens:

**Menu Screen**: When you start, you'll see four exercise options. Point your index finger at the exercise you want and hold still for 2 seconds. A progress bar will fill and you'll move to the countdown.

**Countdown Screen**: A 5-second timer appears to let you get ready.

**Workout Screen**: The app shows your body position and counts repetitions in real-time. You'll see your current angle and form feedback at the bottom of the screen.

### Keyboard Controls

- Q or Esc: Quit the app
- R: Reset the rep counter
- M: Return to the menu

## Supported Exercises

The app tracks four exercises:

- **Bicep Curls**: Position yourself sideways to the camera. Keep your elbow at your side.
- **Squats**: Face the camera or turn to the side. Go below 90 degrees at the knee.
- **Push-ups**: Position yourself sideways to the camera. Make sure you fully extend your arms at the top.
- **Shoulder Press**: Face the camera. Fully extend your arms above your head.

## Common Issues

**Camera not found**: Make sure no other program is using your webcam.

**Reps not counting**: Make sure your full body is visible in the frame. Step back from the camera if needed.

**Low FPS (slow video)**: Close other programs. If performance is still slow, you can lower the camera resolution in the code (look for 1280/720 and change it to 640/480).

**Models won't download**: If the automatic download fails, you can manually download the model files from these URLs:
- Pose: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
- Hand: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Save them in a `models/` folder in the same directory as the script.

## Technical Details

The app is built with:
- **MediaPipe**: For detecting body pose and hand gestures
- **OpenCV**: For capturing video and drawing the UI
- **NumPy**: For calculating angles between joints

Performance metrics:
- Runs at 25-30 FPS on a standard laptop
- Uses about 800MB of memory
- Latency of about 100ms between movement and detection

## How It Works

The app uses angle calculations at key joints to determine when you complete a repetition. For example, with bicep curls, it tracks the angle at your elbow. When your arm extends (angle > 155°), it marks the "down" position. When you curl up (angle < 45°), it counts a rep, then waits for you to extend again before counting the next one.

Each exercise has its own detection logic based on the joint angles that matter most for that movement.
