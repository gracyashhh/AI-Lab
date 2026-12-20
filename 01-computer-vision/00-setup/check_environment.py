import platform
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import scipy
import matplotlib
import PIL

print("\n===== SYSTEM =====")
print("Python:", sys.version)
print("Architecture:", platform.machine())
print("Environment:", sys.executable)

print("\n===== LIBRARIES =====")
print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Pillow:", PIL.__version__)

print("\n===== MODEL TEST =====")

root = Path(__file__).resolve().parents[2]
model = root / "models" / "face_landmarker.task"

if not model.is_file():
    raise FileNotFoundError(model)

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model)
    ),
    num_faces=1
)

with mp.tasks.vision.FaceLandmarker.create_from_options(
    options
) as detector:

    print("Face landmark model loaded successfully.")

    print("\n===== CAMERA TEST =====")

    camera = cv2.VideoCapture(0)

    try:
        if not camera.isOpened():
            raise RuntimeError("Camera unavailable.")

        frame = None

        for _ in range(15):
            success, frame = camera.read()

        if not success or frame is None:
            raise RuntimeError("Cannot read camera frame.")

        print("Camera working.")
        print("Frame dimensions:", frame.shape)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(image)

        if result.face_landmarks:
            print("Face detected.")
            print("Landmarks:", len(result.face_landmarks[0]))
        else:
            print("No face detected. Try better lighting.")

        cv2.imshow("AI Lab - Camera Test", frame)
        cv2.waitKey(2000)

    finally:
        camera.release()
        cv2.destroyAllWindows()

print("\nEnvironment test completed.")
