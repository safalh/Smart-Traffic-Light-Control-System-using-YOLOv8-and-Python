import cv2
from ultralytics import YOLO
import threading
import time
model = YOLO("yolov8n.pt")
camera_sources = [0, 1, 2]

class Camera:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.ret, self.frame = self.cap.read()
        self.running = True
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            self.ret, self.frame = self.cap.read()

    def read(self):
        return self.ret, self.frame

cameras = [Camera(src) for src in camera_sources]

def detect_vehicles(frame):
    results = model(frame, conf=0.4)
    count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]

            if name in ["car", "bus", "truck", "motorcycle","cell phone"]:
                count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, name, (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    return count, frame
current_green_lane = 0
last_switch_time = time.time()
MIN_GREEN_TIME = 8  

while True:
    lane_counts = []
    frames = []

    for cam in cameras:
        ret, frame = cam.read()
        if not ret:
            lane_counts.append(0)
            frames.append(None)
            continue

        count, frame = detect_vehicles(frame)
        lane_counts.append(count)
        frames.append(frame)

    max_vehicles = max(lane_counts)

    lanes_with_max = [i for i, c in enumerate(lane_counts) if c == max_vehicles]

    current_time = time.time()

    if len(lanes_with_max) == 1:
        current_green_lane = lanes_with_max[0]

    else:
        if current_time - last_switch_time > MIN_GREEN_TIME:
            current_green_lane = (current_green_lane + 1) % len(cameras)
            last_switch_time = current_time

    for i, frame in enumerate(frames):
        if frame is None:
            continue

        signal = "GREEN" if i == current_green_lane else "RED"
        color = (0,255,0) if signal == "GREEN" else (0,0,255)

        cv2.putText(frame, f"Lane {i+1}", (20,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Vehicles: {lane_counts[i]}", (20,70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(frame, f"Signal: {signal}", (20,110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow(f"Lane {i+1}", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

for cam in cameras:
    cam.running = False
    cam.cap.release()

cv2.destroyAllWindows()

