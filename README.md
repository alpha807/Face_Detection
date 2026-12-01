# Face Detection

A simple Python project that detects faces in images or from a live webcam feed using OpenCV's Haar Cascade classifier.

## Features

- Real-time face detection from the webcam
- Face detection in image files
- Draws a box around each detected face and shows the face count
- Saves the processed image as `result.jpg`

## Requirements

- Python 3
- OpenCV 4.x
- NumPy
- A webcam (for live detection only)

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install "opencv-python<5" numpy
```

## Usage

Detect faces from the webcam (press `q` to quit):

```bash
python face_detection.py
```

Detect faces in an image (press any key to close the window):

```bash
python face_detection.py photo.jpg
```

## How It Works

1. The frame is converted to grayscale and its histogram is equalized to improve contrast.
2. The pre-trained Haar Cascade model scans the frame at multiple scales.
3. A green rectangle is drawn around each detected face.

## Configuration

You can tune these parameters of `detectMultiScale` in `face_detection.py`:

| Parameter | Default | Description |
|---|---|---|
| `scaleFactor` | `1.1` | How much the image is shrunk at each scale step |
| `minNeighbors` | `5` | Higher values reduce false positives but may miss faces |
| `minSize` | `(40, 40)` | Smallest face size to detect, in pixels |

## Limitations

- Works best with front-facing faces.
- Accuracy drops with tilted or side-view faces and poor lighting.
- Detects faces only; it does not identify who they are.
