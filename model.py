import cv2
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("best.pt")

# Class colors (BGR)
colors = {
    0: (0, 255, 0),      # with_mask → Green
    1: (0, 0, 255),      # without_mask → Red
    2: (0, 255, 255)     # mask_weared_incorrect → Yellow
}


def detect(frame):

    with_mask = 0
    without_mask = 0
    incorrect_mask = 0

    results = model.predict(frame, conf=0.5, imgsz=416, verbose=False)

    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            label = model.names[cls]
            color = colors.get(cls, (255, 255, 255))

            if cls == 0:
                with_mask += 1
            elif cls == 1:
                without_mask += 1
            else:
                incorrect_mask += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    return frame, with_mask, without_mask, incorrect_mask