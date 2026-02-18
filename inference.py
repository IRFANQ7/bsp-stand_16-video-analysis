import cv2
from ultralytics import YOLO

# ==============================
# Configuration
# ==============================
MODEL_PATH = r"/data1/Bsp_Video_Analysis/Stand16/10mm_weights/10mm_weights.pt"  # Path to your trained YOLOv11 pose model
SOURCE = r"/data1/Bsp_Video_Analysis/video_storage/stand16/2026/February/12/20mm/06/20260212_065316.mp4"  # 0 for webcam, or path to image/video file
CONF_THRESHOLD = 0.5

# ==============================
# Load Model
# ==============================
model = YOLO(MODEL_PATH)

# ==============================
# Run Inference
# ==============================
results = model.predict(
    source=SOURCE,
    conf=CONF_THRESHOLD,
    show=False,
    save=False,
    stream=True  # Enables frame-by-frame streaming for video/webcam
)

# ==============================
# Process Results
# ==============================
for result in results:
    frame = result.orig_img.copy()

    if result.keypoints is not None:
        keypoints = result.keypoints.xy  # (num_objects, num_keypoints, 2)
        scores = result.keypoints.conf   # confidence per keypoint

        for person_kpts, person_scores in zip(keypoints, scores):
            for (x, y), score in zip(person_kpts, person_scores):
                if score > CONF_THRESHOLD:
                    cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)

    # Draw bounding boxes + skeleton automatically (optional)
    annotated_frame = result.plot()

    cv2.imshow("YOLOv11 Keypoints Inference", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
