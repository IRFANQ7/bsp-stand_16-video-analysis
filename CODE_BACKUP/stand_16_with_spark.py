import sys
import threading
import time
import queue
import neoapi
import cv2
import numpy as np
import os
from datetime import datetime
from func_call import track_looper
import argparse
from flask import Flask, Response
from waitress import serve
import tkinter as tk
from tkinter import messagebox

# ---------------- ERROR POPUP ----------------
def show_camera_error_popup(message):
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("Camera Error", message)
    root.destroy()

# ---------------- FLASK APP ----------------
app = Flask(__name__)

class MemoryMode:
    cpu = cv2.USAGE_ALLOCATE_HOST_MEMORY
    gpu = cv2.USAGE_ALLOCATE_DEVICE_MEMORY

class CamBuffer(neoapi.BufferBase):
    def __init__(self, width, height, memtype):
        neoapi.BufferBase.__init__(self)
        self.cpu_mat = np.ndarray((height, width, 1), np.uint8)
        self.RegisterMemory(self.cpu_mat, width * height * 1)

    def __del__(self):
        self.UnregisterMemory()

# ---------------- CAMERA PROCESSOR CLASS ----------------
class CameraProcessor:
    def __init__(self, serialnumber, profile_size, model_weights):
        self._camera = neoapi.Cam()
        self._camera.Connect(serialnumber)
        self._camera.f.ExposureTime.Set(35000)
        self._camera.DisableChunk()
        self._pixelformat = self._camera.f.PixelFormat.Get()
        self._identifier = serialnumber
        
        self._video_writer = None
        self._frames = 0
        self._run = False
        self._buffers = []
        self._clip_duration = 2 * 60  # 2 minutes
        self.profile_size = profile_size
        self.model_weights = model_weights
        
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._base_directory = "/data1/Bsp_Video_Analysis/video_storage/stand16"
        self.frame_queue = queue.Queue(maxsize=30)

        print(f"Camera Temperature: {self._camera.f.DeviceTemperature.Get()}°C")

    # --------------- SETUP ---------------
    def Setup(self, memtype):
        self._SetupBuffers(3, memtype)
        self._camera.SetUserBufferMode()

    def _SetupBuffers(self, count, memtype):
        width = self._camera.f.Width.Get()
        height = self._camera.f.Height.Get()
        self.FreeCamBuffers()
        for _ in range(count):
            buf = CamBuffer(width, height, memtype)
            self._buffers.append(buf)
            self._camera.AddUserBuffer(buf)

    def FreeCamBuffers(self):
        while self._buffers:
            self._camera.RevokeUserBuffer(self._buffers.pop())

    # ---------------- RECORDING SETUP ----------------
    def _InitializeVideoWriter(self):
        now = datetime.now()
        folder_path = os.path.join(
            self._base_directory,
            str(now.year),
            now.strftime("%B"),
            f"{now.day:02d}",
            self.profile_size,
            f"{now.hour:02d}"
        )
        os.makedirs(folder_path, exist_ok=True)

        filename = f"{now.strftime('%Y%m%d_%H%M%S')}.mp4"
        video_path = os.path.join(folder_path, filename)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._video_writer = cv2.VideoWriter(
            video_path, fourcc, 14,
            (self._camera.f.Width.Get(), self._camera.f.Height.Get()),
            True
        )
        print(f"🎥 Recording started: {video_path}")

    # ---------------- THREAD START ----------------
    def Start(self):
        self._run = True
        self._detect_thread = threading.Thread(target=self._ProcessFrames)
        self._process_thread = threading.Thread(target=self._ProcessDetection)
        self._detect_thread.start()
        self._process_thread.start()

    # ---------------- FRAME CAPTURE + VIDEO WRITE ----------------
    def _ProcessFrames(self):
        try:

            self._InitializeVideoWriter()
            first_frame_time = time.time()
            frame_count = 0
            max_frames = 1600   # approx 2 min @ 14 fps

            while self._run:
                image = self._camera.GetImage()
                if image.IsEmpty():
                    time.sleep(0.5)
                    continue

                cambuf = image.GetUserBuffer()
                img_mat = cambuf.cpu_mat

                # keep original conversion as you requested (not modifying)
                if self._pixelformat == neoapi.PixelFormat_BayerRG8:
                    img_mat = cv2.cvtColor(img_mat, cv2.COLOR_BayerRG2RGB)

                frame = img_mat.copy()

                # Put frame into processing queue
                if not self.frame_queue.full():
                    self.frame_queue.put(frame)

                # Write video file
                if self._video_writer is not None:
                    self._video_writer.write(frame)
                    frame_count += 1

                # Rotate video every 2 minutes
                if frame_count >= max_frames or (time.time() - first_frame_time) >= self._clip_duration:
                    self._video_writer.release()
                    self._InitializeVideoWriter()
                    frame_count = 0
                    first_frame_time = time.time()

        except Exception as e:
                print(f"FRAME ERROR: {e}")

    # ---------------- UPDATED SPARK + LOOPER DETECTION ----------------
    def _ProcessDetection(self):
        # ROI FIXED FOR STAND16
        ROI_X, ROI_Y, ROI_W, ROI_H = 203, 253, 280, 202
        SPARK_THRESHOLD = 10.0
        SNAP_DIR = "/data1/Bsp_Video_Analysis/spark_snapshots"
        os.makedirs(SNAP_DIR, exist_ok=True)

        # HSV_FULL adaptive thresholds
        H_LOWER, S_LOWER = 0, 120
        H_UPPER, S_UPPER, V_UPPER = 40, 255, 255
        V_MULTIPLIER = 2.0
        MIN_V = 160

        kernel_open = np.ones((3, 3), np.uint8)
        kernel_close = np.ones((5, 5), np.uint8)

        while self._run:
            if self.frame_queue.empty():
                time.sleep(0.002)
                continue

            frame = self.frame_queue.get()

            # ---------------- LOOPER DETECTION ----------------
            try:
                processed_frame = track_looper(frame, self.model_weights)
                if processed_frame is None:
                    processed_frame = frame
            except:
                processed_frame = frame

            # ---------------- ROI CHECK ----------------
            x1, y1 = ROI_X, ROI_Y
            x2, y2 = ROI_X + ROI_W, ROI_Y + ROI_H
            h, w = processed_frame.shape[:2]

            if x2 > w or y2 > h:
                # nothing detected
                spark_ratio = 0
                cv2.putText(processed_frame, "Spark: 0.00%", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
                with self._frame_lock:
                    _, b = cv2.imencode('.jpg', processed_frame)
                    self._latest_frame = b.tobytes()
                continue

            roi = processed_frame[y1:y2, x1:x2].copy()
            spark_ratio = 0.0

            if roi.size > 0:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV_FULL)
                H, S, V = cv2.split(hsv)

                mean_v = int(np.mean(V))
                std_v = int(np.std(V))
                v_lower = int(max(MIN_V, min(mean_v + V_MULTIPLIER * std_v, V_UPPER)))

                lower = np.array([H_LOWER, S_LOWER, v_lower], dtype=np.uint8)
                upper = np.array([H_UPPER, S_UPPER, V_UPPER], dtype=np.uint8)

                mask = cv2.inRange(hsv, lower, upper)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

                spark_pixels = cv2.countNonZero(mask)
                total_pixels = roi.shape[0] * roi.shape[1]
                if total_pixels > 0:
                    spark_ratio = (spark_pixels / total_pixels) * 100.0

                # Draw spark clusters
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if cv2.contourArea(cnt) > 15:
                        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                        cv2.circle(processed_frame,
                                   (int(cx + x1), int(cy + y1)),
                                   int(radius), (0, 0, 255), 2)

                # Save snapshot
                if spark_ratio >= SPARK_THRESHOLD:
                    name = f"SPARK_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{spark_ratio:.2f}.png"
                    cv2.imwrite(os.path.join(SNAP_DIR, name), roi)
                    print(f"⚠ Spark snapshot saved: {spark_ratio:.2f}%")

            # Draw ROI + spark %
            color = (0,0,255) if spark_ratio >= SPARK_THRESHOLD else (255,255,0)
            cv2.rectangle(processed_frame, (x1,y1), (x2,y2), (255,255,0), 2)
            cv2.putText(processed_frame, f"Spark: {spark_ratio:.2f}%",
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            # send frame
            with self._frame_lock:
                _, buffer = cv2.imencode('.jpg', processed_frame)
                self._latest_frame = buffer.tobytes()

    def get_latest_frame(self):
        with self._frame_lock:
            return self._latest_frame

# ---------------- UTILITIES ----------------
def parse_args():
    parser = argparse.ArgumentParser(description="Stand16 Spark + Looper System")
    parser.add_argument('--profile', type=str, required=True, choices=['10mm','12mm','16mm','20mm','40mm'])
    parser.add_argument('--model_weights', type=str, required=True)
    parser.add_argument('--serial', type=str, required=True)
    return parser.parse_args()

def FindDevices(args):
    devices = []
    for device_info in neoapi.CamInfoList_Get():
        if device_info.GetSerialNumber() == args.serial:
            cam = CameraProcessor(args.serial, args.profile, args.model_weights)
            devices.append(cam)
            print(f"Connected to camera {args.serial}")
            break
    return devices

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(devices[0]),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

def generate_frames(camera_processor):
    while True:
        frame = camera_processor.get_latest_frame()
        if frame:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

# ---------------- MAIN ----------------
def main():
    global devices
    args = parse_args()
    devices = FindDevices(args)
    devices[0].Setup(MemoryMode.cpu)
    devices[0].Start()

    print("VIDEO STREAM: http://0.0.0.0:8002/video_feed")
    serve(app, host="0.0.0.0", port=8002)

if __name__ == "__main__":
    main()
