"""
Face Detection باستخدام OpenCV (Haar Cascade)

التشغيل:
    python face_detection.py              # من الكاميرا
    python face_detection.py photo.jpg    # من صورة
"""

import sys

import cv2
import numpy as np
from cv2 import CascadeClassifier
from cv2.data import haarcascades

# موديل جاهز لاكتشاف الوجوه، بييجي مع مكتبة OpenCV
face_cascade = CascadeClassifier(
    haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_faces(frame):
    """ترسم مربع حوالين كل وش وترجع عدد الوجوه."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # تحسين الإضاءة

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,  # نسبة تصغير الصورة في كل خطوة
        minNeighbors=5,  # كل ما يزيد، الاكتشافات الغلط تقل
        minSize=(40, 40),  # أصغر حجم وش
    )

    for x, y, w, h in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    return len(faces)


def run_on_image(path):
    # الطريقة دي بتقرأ المسارات اللي فيها حروف عربي كمان
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        sys.exit(f"مش قادر أفتح الملف: {path}")

    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        sys.exit(f"الملف مش صورة صالحة: {path}")

    count = detect_faces(image)
    print(f"عدد الوجوه: {count}")

    cv2.imwrite("result.jpg", image)
    print("النتيجة اتحفظت في result.jpg")

    cv2.imshow("Face Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_camera():
    cap = cv2.VideoCapture(0)  # 0 = الكاميرا الأساسية
    if not cap.isOpened():
        sys.exit("مش قادر أفتح الكاميرا")

    print("اضغط q للخروج")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detect_faces(frame)
        cv2.imshow("Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if face_cascade.empty():
        sys.exit("فشل تحميل موديل اكتشاف الوجوه")

    if len(sys.argv) > 1:
        run_on_image(sys.argv[1])
    else:
        run_on_camera()
