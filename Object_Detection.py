import cv2
import urllib.request
import os

# -------------------------------
# FILE NAMES
# -------------------------------
CFG = "yolov3.cfg"
WEIGHTS = "yolov3.weights"
NAMES = "coco.names"

# -------------------------------
# DOWNLOAD MODELS IF NOT PRESENT
# -------------------------------
def download(url, file):
    if not os.path.exists(file):
        print("Downloading", file)
        urllib.request.urlretrieve(url, file)

download("https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg", CFG)
download("https://pjreddie.com/media/files/yolov3.weights", WEIGHTS)
download("https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names", NAMES)

# -------------------------------
# LOAD LABELS
# -------------------------------
with open(NAMES, "r") as f:
    labels = [line.strip() for line in f.readlines()]

# -------------------------------
# LOAD YOLO MODEL
# -------------------------------
net = cv2.dnn.readNet(WEIGHTS, CFG)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# -------------------------------
# CAPTURE CAMERA
# -------------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # YOLO INPUT
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    # PARSE OUTPUT
    for output in outputs:
        for det in output:
            scores = det[5:]
            class_id = int(scores.argmax())
            confidence = scores[class_id]

            if confidence > 0.5:
                cx, cy, bw, bh = det[0:4] * [w, h, w, h]
                x = int(cx - bw/2)
                y = int(cy - bh/2)

                boxes.append([x, y, int(bw), int(bh)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # NMS TO REMOVE DUPLICATES
    idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    # DRAW BOXES
    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, bw, bh = boxes[i]
            label = labels[class_ids[i]]

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

    cv2.imshow("YOLO Object Detection (ALL OBJECTS)", frame)

    if cv2.waitKey(1) == 27:   # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
