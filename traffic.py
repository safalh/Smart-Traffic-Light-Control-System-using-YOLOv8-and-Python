import cv2
from ultralytics import YOLO
import threading

model = YOLO("yolov8n.pt") 

# List of camera sources (0, 1 for USB webcams, or IP camera URLs)
camera_sources = [0, 1]  # add more cameras if needed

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

# Initialize cameras
cameras = [Camera(src) for src in camera_sources]

def detect_vehicles(frame):
    results = model(frame, conf=0.4)
    vehicle_count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]

            if name in ["car", "bus", "truck", "motorcycle","cell phone"]:
                vehicle_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, name, (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
    return vehicle_count, frame

while True:
    for i, cam in enumerate(cameras):
        ret, frame = cam.read()
        if not ret:
            continue

        vehicle_count, frame = detect_vehicles(frame)
        signal = "GREEN" if vehicle_count > 3 else "RED"

        cv2.putText(frame, f"Vehicles: {vehicle_count}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(frame, f"Signal: {signal}", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        cv2.imshow(f"Camera {i+1}", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Stop cameras
for cam in cameras:
    cam.running = False
    cam.cap.release()

cv2.destroyAllWindows()

