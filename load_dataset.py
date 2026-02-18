import os
import cv2
print(os.getcwd())


class SplitVideoToFrames:

    def __init__(self, file_name, video_dir_path,output_dir, fps_to_extract):
        self.saved_count = 0
        self.file_name = file_name
        self.fps_to_extract= fps_to_extract
        self.output_dir= output_dir
        self.video_dir_path = video_dir_path

    def split_one_singe_video_into_frames(self):
        video_path = os.path.join(self.video_dir_path, self.file_name)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Failed to open video.")
            exit()
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(original_fps // self.fps_to_extract)

        print(f"Original video FPS: {original_fps}")
        print(f"Extracting every {frame_interval} frame(s)")
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                filename = f"frame_{self.saved_count:04d}.jpg"
                cv2.imwrite(os.path.join(self.output_dir, filename), frame)
                self.saved_count += 1

            frame_count += 1

        cap.release()
        print(f"✅ Done. Saved {self.saved_count} frames to '{self.output_dir}'")

    def split_all_videos_in_dir_to_frames(self):

        for video_file in os.listdir(self.video_dir_path):
            if video_file.endswith(".mp4"):
                self.split_one_singe_video_into_frames()
            else:
                print(f"Skipping file: {video_file}, not a .mp4 file")

if __name__== "__main__":
    video_dir_path = r"C:\BSP videos\cvr_l1_new"
    file_name = "20250922_140040.mp4"
    output_dir = r"C:\BSP videos\cvr_l1_new\frames_and_annotations"
    os.makedirs(output_dir, exist_ok=True)
    saved_count = 0

    fps_to_extract = 3  # how many frames per second you want to extract

    split_one_video = False
    split_all_videos_in_the_dir = True

    split_video_to_frames_obj = SplitVideoToFrames(file_name=file_name, video_dir_path=video_dir_path,output_dir=output_dir, fps_to_extract=fps_to_extract)

    if split_one_video:
        split_video_to_frames_obj.split_one_singe_video_into_frames()
    if split_all_videos_in_the_dir:
        split_video_to_frames_obj.split_all_videos_in_dir_to_frames()

