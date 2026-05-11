import cv2
from ultralytics import YOLO
import time

# Load trained model
model = YOLO("train/runs/detect/train3/weights/best.pt")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("Press 'q' to quit")

# Class colors (BGR)
colors = {
    0: (0, 255, 0),     # with_mask → Green
    1: (0, 0, 255),     # without_mask → Red
    2: (0, 255, 255)    # mask_weared_incorrect → Yellow
}

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Counters
    with_mask_count = 0
    without_mask_count = 0
    incorrect_mask_count = 0

    # Run detection
    frame_small = cv2.resize(frame, (640, 480))
    results = model.predict(frame_small, conf=0.5, imgsz=416, verbose=False)

    for result in results:
        boxes = result.boxes

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            label = model.names[cls]
            color = colors.get(cls, (255, 255, 255))

            # Update counters
            if cls == 0:
                with_mask_count += 1
            elif cls == 1:
                without_mask_count += 1
            elif cls == 2:
                incorrect_mask_count += 1

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label text
            text = f"{label} {conf:.2f}"
            cv2.putText(frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)

    # FPS calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Display FPS
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Display counters
    cv2.putText(frame, f"With Mask: {with_mask_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Without Mask: {without_mask_count}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(frame, f"Incorrect Mask: {incorrect_mask_count}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Show frame
    cv2.imshow("Face Mask Detection - Real Time", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()