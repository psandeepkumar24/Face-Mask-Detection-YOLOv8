from flask import Flask, render_template, Response, jsonify
import cv2
import time
from model import detect   # keep your old detect()

app = Flask(__name__)

camera = cv2.VideoCapture(0)

with_mask = 0
without_mask = 0
incorrect_mask = 0
fps = 0
prev_time = 0

frame_count = 0
last_frame = None

def generate_frames():
    global with_mask, without_mask, incorrect_mask
    global fps, prev_time, frame_count, last_frame

    while True:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.resize(frame, (520, 340))
        frame_count += 1

        # ✅ Frame skipping (performance boost)
        if frame_count % 2 == 0:
            frame, with_mask, without_mask, incorrect_mask = detect(frame)
            last_frame = frame
        else:
            if last_frame is not None:
                frame = last_frame

        # FPS calculation (ONLY on detection frame)
        # if frame_count % 1 == 0:
        #     curr_time = time.time()
        #
        #     if prev_time != 0:
        #         instant_fps = 1 / (curr_time - prev_time)
        #         fps = int(0.9 * fps + 0.1 * instant_fps)
        #
        #     prev_time = curr_time

        # Show FPS
        # cv2.putText(frame, f"FPS: {fps}", (20, 40),
        #             cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/stats')
def stats():
    return jsonify({
        "with_mask": with_mask,
        "without_mask": without_mask,
        "incorrect_mask": incorrect_mask,
        # "fps": fps
    })


if __name__ == "__main__":
    print("Starting Flask Server...")
    app.run(host="0.0.0.0", port=5000, debug=True)