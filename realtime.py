from __future__ import annotations

import argparse

import cv2
import numpy as np
import tensorflow as tf

from src.data import CLASS_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time face mask classification using a webcam."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = tf.keras.models.load_model(args.model_path)

    detector_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(detector_path)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )

            for x, y, width, height in faces:
                face = frame[y:y + height, x:x + width]
                if face.size == 0:
                    continue

                rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (args.image_size, args.image_size))
                batch = np.expand_dims(resized.astype("float32") / 255.0, axis=0)

                probabilities = model.predict(batch, verbose=0)[0]
                class_index = int(np.argmax(probabilities))
                label = CLASS_NAMES[class_index]
                confidence = float(probabilities[class_index])

                cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"{label}: {confidence:.2f}",
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Face Mask Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
