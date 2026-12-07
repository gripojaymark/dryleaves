import cv2
from ultralytics import YOLO

model = YOLO(r"C:\Users\user\dryleaves\runs\detect\train\weights\best.pt")
cam = cv2.VideoCapture(0)

while True:
    ok, frame = cam.read()
    if not ok:
        break
    result = model(frame, imgsz=416, verbose=False)[0]
    cv2.imshow("Live detection", result.plot())
    if cv2.waitKey(1) == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()