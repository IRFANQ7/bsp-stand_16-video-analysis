######### simple code to inference the model

from ultralytics import YOLO

CONFIDENCE_THRESH = 0.15
op_video_width = 1280
op_video_height = 720
label_mapping = {'diverter-upper': 0 , 'diverter-lower': 1, 'tyrod-lower': 2, 'tyrod-upper': 3}

results_list = []
frame_idx = 0

# Load your trained model
model = YOLO(r"C:\muskan\train_keypoint\runs\pose\train6\weights\best.pt")  # path to your trained weights



# Run prediction on an image
results = model.predict(source=r"C:\BSP videos\line 2\cobble\192_168_1_10_20250506_035742.mp4",
                        save=True,          # save output video
                        conf= CONFIDENCE_THRESH,           # confidence threshold
                        device = 0,         # use GPU ( default if availible
                        save_txt=True,      # save output values as txt
                        vid_stride=1,       # Process every frame (increase to skip frames)
                        )