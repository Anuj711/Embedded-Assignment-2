import cv2
import time
import numpy as np
import sys
import os

INPUT_VIDEO_PATH = "input.mp4"
TOTAL_OBJ_NUM = 100
MIN_CONFIDENCE_THRESHOLD =  0.3

# Labels for classification
labels = "models/labelmap.prototxt"  # The file path to your label map
# Defines structure of neural net (layers, conv, pooling, parameters, etc.)
model_structure = "models/deploy.prototxt"
# Actual learned trained weights of the model
model_weights = "models/mobilenet_iter_73000.caffemodel"

def load_labels(path):
    if not os.path.exists(path):
        print(f"Error: Label file not found at {path}")
        exit(1)

    with open(path, 'r') as f:
        labels = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(labels)} clases from {path}")
    return labels

if __name__ == "__main__":
    LABELS = load_labels(labels)

    # use cv's deep neural network module (dnn)
    # caffe is a type of conv network
    loaded_model = cv2.dnn.readNetFromCaffe(model_structure, model_weights)

    input_video_file = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not input_video_file.isOpened():
        print(f"Error: Could not open video at {INPUT_VIDEO_PATH}")
        exit(1) 

    detections_count = 0
    start_time = time.time()

    while True:
        ret, frame = input_video_file.read()
        if not ret:
            break

        (h, w) = frame.shape[:2]
        if h == 0 or w == 0:
            continue

        # use normalization vals (0.007843, 127.5) from MobileNet-SSD
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                    0.007843, (300, 300), 127.5)
        loaded_model.setInput(blob)

        # get results on this frame
        detections = loaded_model.forward()
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > MIN_CONFIDENCE_THRESHOLD:
                class_num = int(detections[0, 0, i, 1])

                # ensure the class ID is within the bounds of our loaded LABELS list
                if class_num < len(LABELS):
                    detections_count += 1
                
                    # calculate bounding box coordinates
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (startX, startY, endX, endY) = box.astype("int")

                    # Get the label name using the class ID
                    label_name = LABELS[class_num]
                    label = f"{label_name}: {confidence:.2f}"
                    
                    # Draw the bounding box and label
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                    cv2.putText(frame, label, (startX, startY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, MIN_CONFIDENCE_THRESHOLD, (0, 255, 0), 2)

                    # --- Timing Analysis ---
                    if detections_count == 1:
                        t1 = time.time()
                        print(f"Time to first detection: {t1 - start_time:.4f}s")

                    if detections_count == TOTAL_OBJ_NUM:
                        t100 = time.time()
                        print("-" * 35)
                        print(f"Time to {TOTAL_OBJ_NUM}th detection: {t100 - start_time:.4f}s")
                        print("-" * 35)
                        input_video_file.release()
                        cv2.destroyAllWindows() # Added to clean up windows
                        exit()

        # Display the result frame
        cv2.imshow("Detections", frame)
        
        # Check for 'q' key press to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup after loop ends (either by video end or 'q' press)
    input_video_file.release()
    cv2.destroyAllWindows()
    print(f"Video ended before {TOTAL_OBJ_NUM} detections were reached. Total detections: {detections_count}.")
