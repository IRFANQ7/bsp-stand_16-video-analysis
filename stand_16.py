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
from influx_config import write_api, Point, BUCKET as bucket, ORG as org
from waitress import serve

# for camera failed to connect error
import tkinter as tk
from tkinter import messagebox

def show_camera_error_popup(message):
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("Camera Error", message)
    root.destroy()

app = Flask(__name__)

class MemoryMode:
    cpu = cv2.USAGE_ALLOCATE_HOST_MEMORY
    gpu = cv2.USAGE_ALLOCATE_DEVICE_MEMORY
    shared = cv2.USAGE_ALLOCATE_SHARED_MEMORY

class CamBuffer(neoapi.BufferBase):
    """Implementation for user buffer mode"""
    def __init__(self, width, height, memtype):
        neoapi.BufferBase.__init__(self)
        self.memtype = memtype
        if memtype == MemoryMode.cpu:
            self.cpu_mat = np.ndarray((height, width, 1), np.uint8)
            self.RegisterMemory(self.cpu_mat, width * height * 1)
        else:
            self.gpu_mat = cv2.UMat(height, width, cv2.CV_8UC1)
            self.cpu_mat = self.gpu_mat.get()
            self.RegisterMemory(self.cpu_mat, width * height * 1)

    def __del__(self):
        self.UnregisterMemory()

class CameraProcessor:
    def __init__(self, serialnumber, profile_size, model_weights):  
        self._camera = neoapi.Cam()
        self._camera.Connect(serialnumber)
        self._camera.f.ExposureTime.Set(35000)
        self._camera.DisableChunk()

        try:
            self._camera.f.AcquisitionStop.Execute()
        except Exception:
            pass

        self._width = self._camera.f.Width.Get()
        self._height = self._camera.f.Height.Get()

        try:
            self._camera.f.AcquisitionStart.Execute()
        except Exception:
            pass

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
        self.frame_queue = queue.Queue(maxsize=10)
        print(f"Camera Temperature: {self._camera.f.DeviceTemperature.Get()}°C")

    def Setup(self, memtype):
        cv2.ocl.setUseOpenCL(MemoryMode.cpu != memtype)
        self._SetupBuffers(3, memtype)
        self._camera.SetUserBufferMode()

    def ProcessedFrames(self):
        frames = self._frames
        self._frames = 0
        return frames

    # ================== CHANGE 1 (daemon=True) ==================
    def Start(self):
        self._run = True
        self._detect_thread = threading.Thread(
            target=self._ProcessFrames,
            daemon=True   # <-- CHANGE
        )
        self._process_thread = threading.Thread(
            target=self._ProcessDetection,
            daemon=True   # <-- CHANGE
        )
        self._detect_thread.start()
        self._process_thread.start()
    # ============================================================

    def Stop(self):
        self._run = False
        if self._detect_thread.is_alive():
            self._detect_thread.join()
        if self._process_thread.is_alive():
            self._process_thread.join()

    def FreeCamBuffers(self):
        while self._buffers:
            self._camera.RevokeUserBuffer(self._buffers.pop())

    def _SetupBuffers(self, count, memtype):
        width = self._width
        height = self._height
        self.FreeCamBuffers()
        for _ in range(count):
            buf = CamBuffer(width, height, memtype)
            self._buffers.append(buf)
            self._camera.AddUserBuffer(buf)

    def _ProcessFrames(self):
        try:
            self._InitializeVideoWriter()
            first_frame_time = time.time()
            frame_count = 0
            max_frames_per_clip = 1680
            while self._run:
                try:
                    image = self._camera.GetImage()
                    if image.IsEmpty():
                        time.sleep(0.5)
                        continue
                    cambuf = image.GetUserBuffer()
                    img_mat = cambuf.cpu_mat
                    if self._pixelformat == neoapi.PixelFormat_BayerRG8:
                        img_mat = cv2.cvtColor(img_mat, cv2.COLOR_BayerRG2RGB)
                    frame = img_mat.copy()
                    if not self.frame_queue.full():
                        self.frame_queue.put(frame)
                    if self._video_writer is not None:
                        self._video_writer.write(frame)
                        frame_count += 1
                    self._frames += 1
                    elapsed_time = time.time() - first_frame_time
                    if elapsed_time >= self._clip_duration or frame_count >= max_frames_per_clip:
                        self._video_writer.release()
                        self._InitializeVideoWriter()
                        first_frame_time = time.time()
                        frame_count = 0
                except neoapi.NeoException as e:
                    print(f"[{self._identifier}] 🚨 Camera offline: {e}. Retrying in 5 sec...")
                    time.sleep(5)
                    try:
                        self._camera.Connect(self._identifier)
                        print(f"[{self._identifier}] ✅ Reconnected to camera.")
                    except Exception as reconnect_error:
                        print(f"[{self._identifier}] ❌ Reconnect failed: {reconnect_error}")
        except Exception as exc:
            print(f"{self._identifier} Unexpected error in _ProcessFrames: {exc}")

    def _ProcessDetection(self):
        while self._run:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                processed_frame = track_looper(frame, self.model_weights)
                with self._frame_lock:
                    _, buffer = cv2.imencode('.jpg', processed_frame)
                    self._latest_frame = buffer.tobytes()

    def get_latest_frame(self):
        with self._frame_lock:
            return self._latest_frame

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
        video_filename = f'{now.strftime("%Y%m%d_%H%M%S")}.mp4'
        video_path = os.path.join(folder_path, video_filename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._video_writer = cv2.VideoWriter(
            video_path, fourcc, 14,
            (self._width, self._height),
            isColor=True
        )
        if not self._video_writer.isOpened():
            print(f"Error: Failed to initialize VideoWriter for {video_path}")
            self._video_writer = None

# ================= REST OF ORIGINAL CODE =================

def GetGpuCapabilities():
    memtypes = {MemoryMode.cpu: "cpu"}
    if cv2.ocl.haveOpenCL():
        memtypes[MemoryMode.gpu] = "gpu"
    return memtypes

def PrintMetrics(devices):
    try:
        while True:
            time.sleep(1.0)
            for device in devices:
                pass
    except KeyboardInterrupt:
        print("\nStopping metrics display... (Ctrl+C detected)")

def RunProcessing(devices):
    if devices:
        print("Running on CPU only")
        for device in devices:
            device.Setup(MemoryMode.cpu)
        for device in devices:
            device.Start()
        PrintMetrics(devices)
        for device in devices:
            device.Stop()

def FreeDevices(devices):
    while devices:
        devices.pop().FreeCamBuffers()

def parse_args():
    parser = argparse.ArgumentParser(description="Rod Vibration Video Streaming and InfluxDB Integration")
    parser.add_argument('--profile', type=str, required=True, choices=['10mm', '12mm', '16mm', '20mm', '40mm'])
    parser.add_argument('--model_weights', type=str, required=True,
                        help="Full path to YOLO model weights (.pt file)")
    parser.add_argument('--serial', type=str, required=True)
    return parser.parse_args()

def FindDevices(args):
    devices = []
    all_serials = [device.GetSerialNumber() for device in neoapi.CamInfoList_Get()]
    print("📷 Detected cameras:", all_serials)
    for device_info in neoapi.CamInfoList_Get():
        if device_info.GetSerialNumber() == args.serial:
            try:
                cam = CameraProcessor(args.serial, args.profile, args.model_weights)
                devices.append(cam)
                print(f"✅ Connected to camera {args.serial}")
            except neoapi.NeoException as exc:
                show_camera_error_popup("Camera failed to connect.\nNo camera detected.")
                print(f"❌ Error connecting to camera {args.serial}: {exc}")
            break
    if not devices:
        print(f"❌ No camera found with serial number: {args.serial}")
    return devices

def generate_frames(camera_processor):
    while True:
        frame = camera_processor.get_latest_frame()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    if not devices:
        return "No camera connected", 404
    return Response(generate_frames(devices[0]),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def main():
    args = parse_args()
    global devices
    devices = FindDevices(args)
    if not devices:
        sys.exit(1)

    # ================== CHANGE 2 (already daemon) ==================
    processing_thread = threading.Thread(
        target=RunProcessing,
        args=(devices,),
        daemon=True
    )
    processing_thread.start()
    # ===============================================================

    serve(app, host='0.0.0.0', port=8002)

    FreeDevices(devices)
    sys.exit(0)

if __name__ == "__main__":
    main()

























# import sys
# import threading
# import time
# import queue
# import neoapi
# import cv2
# import numpy as np
# import os
# from datetime import datetime
# from func_call import track_looper 
# import argparse 
# from flask import Flask, Response
# from influx_config import write_api, Point, BUCKET as bucket, ORG as org
# from waitress import serve



# # for camera failed to connect error
# import tkinter as tk
# from tkinter import messagebox

# def show_camera_error_popup(message):
#     root = tk.Tk()
#     root.withdraw()  # hide main window
#     messagebox.showerror("Camera Error", message)
#     root.destroy()


# # Add Flask app setup
# app = Flask(__name__)

# class MemoryMode:
#     cpu = cv2.USAGE_ALLOCATE_HOST_MEMORY
#     gpu = cv2.USAGE_ALLOCATE_DEVICE_MEMORY
#     shared = cv2.USAGE_ALLOCATE_SHARED_MEMORY

# class CamBuffer(neoapi.BufferBase):
#     """Implementation for user buffer mode"""
#     def __init__(self, width, height, memtype):
#         neoapi.BufferBase.__init__(self)
#         self.memtype = memtype
#         if memtype == MemoryMode.cpu:
#             self.cpu_mat = np.ndarray((height, width, 1), np.uint8)
#             self.RegisterMemory(self.cpu_mat, width * height * 1)
#         else:
#             self.gpu_mat = cv2.UMat(height, width, cv2.CV_8UC1)
#             self.cpu_mat = self.gpu_mat.get()
#             self.RegisterMemory(self.cpu_mat, width * height * 1)

#     def __del__(self):
#         self.UnregisterMemory()

# class CameraProcessor:
#     def __init__(self, serialnumber, profile_size, model_weights):  
#         self._camera = neoapi.Cam()
#         self._camera.Connect(serialnumber)
#         self._camera.f.ExposureTime.Set(35000)
#         self._camera.DisableChunk()
#         self._pixelformat = self._camera.f.PixelFormat.Get()
#         self._identifier = serialnumber
#         self._video_writer = None
#         self._frames = 0
#         self._run = False
#         self._buffers = []
#         self._clip_duration = 2 * 60  # 2 minutes
#         self.profile_size = profile_size
#         self.model_weights = model_weights
#         self._latest_frame = None
#         self._frame_lock = threading.Lock()
#         self._base_directory = "/data1/Bsp_Video_Analysis/video_storage/stand16"
#         self.frame_queue = queue.Queue(maxsize=10)
#         print(f"Camera Temperature: {self._camera.f.DeviceTemperature.Get()}°C")

#     def Setup(self, memtype):
#         cv2.ocl.setUseOpenCL(MemoryMode.cpu != memtype)
#         self._SetupBuffers(3, memtype)
#         self._camera.SetUserBufferMode()

#     def ProcessedFrames(self):
#         frames = self._frames
#         self._frames = 0
#         return frames
    
#     # def _MonitorTemperature(self):
#     #     error_count = 0
#     #     max_errors_before_pause = 5
#     #     while self._run:
#     #         try:
#     #             temperature = self._camera.f.DeviceTemperature.Get()
#     #             print(f"[{self._identifier}] 🌡️ Temperature: {temperature:.2f}°C")
#     #             point = (
#     #                 Point("camera_temperature_Stand16")
#     #                 .tag("camera_id", self._identifier)
#     #                 .tag("profile_size", self.profile_size)
#     #                 .field("temperature", float(temperature))
#     #                 .time(datetime.utcnow())
#     #             )
#     #             write_api.write(bucket=bucket, org=org, record=point)
#     #             error_count = 0
#     #         except Exception as e:
#     #             error_count += 1
#     #             print(f"[{self._identifier}] ⚠️ Temperature/InﬂuxDB error: {e}")
#     #         time.sleep(5 if error_count < max_errors_before_pause else 10)

#     def Start(self):
#         self._run = True
#         self._detect_thread = threading.Thread(target=self._ProcessFrames)
#         self._process_thread = threading.Thread(target=self._ProcessDetection)
#         # self._temp_thread = threading.Thread(target=self._MonitorTemperature)
#         self._detect_thread.start()
#         self._process_thread.start()
#         # self._temp_thread.start()

#     def Stop(self):
#         self._run = False
#         if self._detect_thread.is_alive():
#             self._detect_thread.join()
#         if self._process_thread.is_alive():
#             self._process_thread.join()
#         if self._temp_thread.is_alive():
#             self._temp_thread.join()

#     def FreeCamBuffers(self):
#         while self._buffers:
#             self._camera.RevokeUserBuffer(self._buffers.pop())

#     def _SetupBuffers(self, count, memtype):
#         width = self._camera.f.Width.Get()
#         height = self._camera.f.Height.Get()
#         self.FreeCamBuffers()
#         for _ in range(count):
#             buf = CamBuffer(width, height, memtype)
#             self._buffers.append(buf)
#             self._camera.AddUserBuffer(buf)

#     def _ProcessFrames(self):
#         try:
#             self._InitializeVideoWriter()
#             first_frame_time = time.time()
#             frame_count = 0
#             max_frames_per_clip = 1680
#             while self._run:
#                 try:
#                     image = self._camera.GetImage()
#                     if image.IsEmpty():
#                         time.sleep(0.5)
#                         continue
#                     cambuf = image.GetUserBuffer()
#                     img_mat = cambuf.cpu_mat
#                     if self._pixelformat == neoapi.PixelFormat_BayerRG8:
#                         img_mat = cv2.cvtColor(img_mat, cv2.COLOR_BayerRG2RGB)
#                     frame = img_mat.copy()
#                     if not self.frame_queue.full():
#                         self.frame_queue.put(frame)
#                     if self._video_writer is not None:
#                         self._video_writer.write(frame)
#                         frame_count += 1
#                     self._frames += 1
#                     elapsed_time = time.time() - first_frame_time
#                     if elapsed_time >= self._clip_duration or frame_count >= max_frames_per_clip:
#                         self._video_writer.release()
#                         self._InitializeVideoWriter()
#                         first_frame_time = time.time()
#                         frame_count = 0
#                 except neoapi.NeoException as e:
#                     print(f"[{self._identifier}] 🚨 Camera offline: {e}. Retrying in 5 sec...")
#                     time.sleep(5)
#                     try:
#                         self._camera.Connect(self._identifier)
#                         print(f"[{self._identifier}] ✅ Reconnected to camera.")
#                     except Exception as reconnect_error:
#                         print(f"[{self._identifier}] ❌ Reconnect failed: {reconnect_error}")
#         except Exception as exc:
#             print(f"{self._identifier} Unexpected error in _ProcessFrames: {exc}")

#     def _ProcessDetection(self):
#         while self._run:
#             if not self.frame_queue.empty():
#                 frame = self.frame_queue.get()
#                 processed_frame = track_looper(frame,  self.model_weights)
#                 with self._frame_lock:
#                     _, buffer = cv2.imencode('.jpg', processed_frame)
#                     self._latest_frame = buffer.tobytes()

#     def get_latest_frame(self):
#         with self._frame_lock:
#             return self._latest_frame

#     def _InitializeVideoWriter(self):
#         now = datetime.now()
#         folder_path = os.path.join(
#             self._base_directory,
#             str(now.year),
#             now.strftime("%B"),
#             f"{now.day:02d}",
#             self.profile_size,
#             f"{now.hour:02d}"
#         )
#         os.makedirs(folder_path, exist_ok=True)
#         video_filename = f'{now.strftime("%Y%m%d_%H%M%S")}.mp4'
#         video_path = os.path.join(folder_path, video_filename)
#         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#         self._video_writer = cv2.VideoWriter(
#             video_path, fourcc, 14,
#             (self._camera.f.Width.Get(), self._camera.f.Height.Get()),
#             isColor=True
#         )
#         if not self._video_writer.isOpened():
#             print(f"Error: Failed to initialize VideoWriter for {video_path}")
#             self._video_writer = None

# def GetGpuCapabilities():
#     memtypes = {MemoryMode.cpu: "cpu"}
#     if cv2.ocl.haveOpenCL():
#         memtypes[MemoryMode.gpu] = "gpu"
#     return memtypes

# def PrintMetrics(devices):
#     try:
#         while True:
#             time.sleep(1.0)
#             for device in devices:
#                 pass
#     except KeyboardInterrupt:
#         print("\nStopping metrics display... (Ctrl+C detected)")

# def RunProcessing(devices):
#     if devices:
#         print("Running on CPU only")
#         for device in devices:
#             device.Setup(MemoryMode.cpu)
#         for device in devices:
#             device.Start()
#         PrintMetrics(devices)
#         for device in devices:
#             device.Stop()

# def FreeDevices(devices):
#     while devices:
#         devices.pop().FreeCamBuffers()

# def parse_args():
#     parser = argparse.ArgumentParser(description="Rod Vibration Video Streaming and InfluxDB Integration")
#     parser.add_argument('--profile', type=str, required=True, choices=['10mm', '12mm', '16mm', '20mm', '40mm'])
#     parser.add_argument('--model_weights', type=str, required=True,
#                         help="Full path to YOLO model weights (.pt file)")
#     parser.add_argument('--serial', type=str, required=True)
#     return parser.parse_args()


# def FindDevices(args):
#     devices = []
#     all_serials = [device.GetSerialNumber() for device in neoapi.CamInfoList_Get()]
#     print("📷 Detected cameras:", all_serials)
#     for device_info in neoapi.CamInfoList_Get():
#         if device_info.GetSerialNumber() == args.serial:
#             try:
#                 cam = CameraProcessor(args.serial, args.profile, args.model_weights)
#                 devices.append(cam)
#                 print(f"✅ Connected to camera {args.serial}")
#             except neoapi.NeoException as exc:
#                 show_camera_error_popup("Camera failed to connect.\nNo camera detected.")
#                 print(f"❌ Error connecting to camera {args.serial}: {exc}")
#             break
#     if not devices:
#         print(f"❌ No camera found with serial number: {args.serial}")
#     return devices

# def generate_frames(camera_processor):
#     while True:
#         frame = camera_processor.get_latest_frame()
#         if frame is not None:
#             yield (b'--frame\r\n'
#                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# @app.route('/video_feed')
# def video_feed():
#     if not devices:
#         return "No camera connected", 404
#     return Response(generate_frames(devices[0]),
#                     mimetype='multipart/x-mixed-replace; boundary=frame')

# def main():
#     args = parse_args()
#     global devices
#     devices = FindDevices(args)
#     if not devices:
#         sys.exit(1)

#     processing_thread = threading.Thread(target=RunProcessing, args=(devices,))
#     processing_thread.daemon = True
#     processing_thread.start()

#     print("Video feed available at:")
#     # print(" - http://localhost:8002/video_feed")
#     # print(" - http://<your-ip>:8002/video_feed")

#     serve(app, host='0.0.0.0', port=8002)

#     FreeDevices(devices)
#     sys.exit(0)

# if __name__ == "__main__":
#     main()











# new code 6 october



# import sys
# import threading
# import time
# import queue
# import neoapi
# import cv2
# import numpy as np
# import os
# from datetime import datetime
# from func_call import track_looper
# import argparse
# from flask import Flask, Response
# from waitress import serve
# import psycopg2
# from dotenv import load_dotenv

# # Load environment variables
# load_dotenv('/data1/Bsp_Video_Analysis/.env')

# # ---------------- POSTGRES ALERT SETTINGS ----------------
# STUCK_MIN_PERCENTAGE = 30
# STUCK_MAX_PERCENTAGE = 80
# STUCK_DURATION_SEC = 3
# stuck_start_time = None

# DB_NAME = os.getenv("DB_NAME")
# DB_USER = os.getenv("DB_USER")
# DB_PASSWORD = os.getenv("DB_PASSWORD")
# DB_HOST = os.getenv("DB_HOST")
# DB_PORT = os.getenv("DB_PORT")


# def get_db_connection():
#     return psycopg2.connect(
#         dbname=DB_NAME,
#         user=DB_USER,
#         password=DB_PASSWORD,
#         host=DB_HOST,
#         port=DB_PORT
#     )


# def insert_looper_alert(frame, obj1_percentage):
#     """Insert looper stuck alert into PostgreSQL"""
#     global stuck_start_time
#     if obj1_percentage is None or obj1_percentage < 70:
#         stuck_start_time = None
#         return

#     if STUCK_MIN_PERCENTAGE <= obj1_percentage <= STUCK_MAX_PERCENTAGE:
#         if stuck_start_time is None:
#             stuck_start_time = time.time()
#         elif time.time() - stuck_start_time >= STUCK_DURATION_SEC:
#             timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#             folder = "CVAH_L2_ALERTS"
#             os.makedirs(folder, exist_ok=True)
#             screenshot_path = os.path.join(folder, f"alert_{timestamp_str}.png")
#             cv2.imwrite(screenshot_path, frame)

#             try:
#                 conn = get_db_connection()
#                 cur = conn.cursor()
#                 cur.execute("""
#                     INSERT INTO video_alerts
#                     (timestamp, profile, alert_type, threshold, current_value, screenshot_path)
#                     VALUES (%s, %s, %s, %s, %s, %s)
#                 """, (
#                     datetime.now(),
#                     "12mm",
#                     "Looper_Stuck",
#                     f"{STUCK_MIN_PERCENTAGE}-{STUCK_MAX_PERCENTAGE}",
#                     round(obj1_percentage, 2),
#                     screenshot_path
#                 ))
#                 conn.commit()
#                 cur.close()
#                 conn.close()
#                 print(f"🟡 ALERT inserted at {timestamp_str} | Value: {obj1_percentage:.2f}%")
#             except Exception as e:
#                 print(f"❌ Failed to insert alert: {e}")
#             stuck_start_time = None
#     else:
#         stuck_start_time = None


# # ---------------- CAMERA PROCESSING ----------------

# class MemoryMode:
#     cpu = cv2.USAGE_ALLOCATE_HOST_MEMORY
#     gpu = cv2.USAGE_ALLOCATE_DEVICE_MEMORY
#     shared = cv2.USAGE_ALLOCATE_SHARED_MEMORY


# class CamBuffer(neoapi.BufferBase):
#     """Implementation for user buffer mode"""
#     def __init__(self, width, height, memtype):
#         neoapi.BufferBase.__init__(self)
#         self.memtype = memtype
#         if memtype == MemoryMode.cpu:
#             self.cpu_mat = np.ndarray((height, width, 1), np.uint8)
#             self.RegisterMemory(self.cpu_mat, width * height * 1)
#         else:
#             self.gpu_mat = cv2.UMat(height, width, cv2.CV_8UC1)
#             self.cpu_mat = self.gpu_mat.get()
#             self.RegisterMemory(self.cpu_mat, width * height * 1)

#     def __del__(self):
#         self.UnregisterMemory()


# class CameraProcessor:
#     def __init__(self, serialnumber, profile_size, model_weights):
#         self._camera = neoapi.Cam()
#         self._camera.Connect(serialnumber)
#         self._camera.f.ExposureTime.Set(35000)
#         self._camera.DisableChunk()
#         self._pixelformat = self._camera.f.PixelFormat.Get()
#         self._identifier = serialnumber
#         self._video_writer = None
#         self._frames = 0
#         self._run = False
#         self._buffers = []
#         self._clip_duration = 2 * 60  # 2 minutes
#         self.profile_size = profile_size
#         self.model_weights = model_weights
#         self._latest_frame = None
#         self._frame_lock = threading.Lock()
#         self._base_directory = "/data1/Bsp_Video_Analysis/video_storage/stand16"
#         self.frame_queue = queue.Queue(maxsize=10)
#         print(f"Camera Temperature: {self._camera.f.DeviceTemperature.Get()}°C")

#     def Setup(self, memtype):
#         cv2.ocl.setUseOpenCL(MemoryMode.cpu != memtype)
#         self._SetupBuffers(3, memtype)
#         self._camera.SetUserBufferMode()

#     def Start(self):
#         self._run = True
#         self._detect_thread = threading.Thread(target=self._ProcessFrames)
#         self._process_thread = threading.Thread(target=self._ProcessDetection)
#         self._detect_thread.start()
#         self._process_thread.start()

#     def Stop(self):
#         self._run = False
#         if self._detect_thread.is_alive():
#             self._detect_thread.join()
#         if self._process_thread.is_alive():
#             self._process_thread.join()

#     def FreeCamBuffers(self):
#         while self._buffers:
#             self._camera.RevokeUserBuffer(self._buffers.pop())

#     def _SetupBuffers(self, count, memtype):
#         width = self._camera.f.Width.Get()
#         height = self._camera.f.Height.Get()
#         self.FreeCamBuffers()
#         for _ in range(count):
#             buf = CamBuffer(width, height, memtype)
#             self._buffers.append(buf)
#             self._camera.AddUserBuffer(buf)

#     def _ProcessFrames(self):
#         self._InitializeVideoWriter()
#         first_frame_time = time.time()
#         frame_count = 0
#         max_frames_per_clip = 1680
#         while self._run:
#             try:
#                 image = self._camera.GetImage()
#                 if image.IsEmpty():
#                     time.sleep(0.5)
#                     continue
#                 cambuf = image.GetUserBuffer()
#                 img_mat = cambuf.cpu_mat
#                 if self._pixelformat == neoapi.PixelFormat_BayerRG8:
#                     img_mat = cv2.cvtColor(img_mat, cv2.COLOR_BayerRG2RGB)
#                 frame = img_mat.copy()
#                 if not self.frame_queue.full():
#                     self.frame_queue.put(frame)
#                 if self._video_writer is not None:
#                     self._video_writer.write(frame)
#                     frame_count += 1
#                 self._frames += 1
#                 elapsed_time = time.time() - first_frame_time
#                 if elapsed_time >= self._clip_duration or frame_count >= max_frames_per_clip:
#                     self._video_writer.release()
#                     self._InitializeVideoWriter()
#                     first_frame_time = time.time()
#                     frame_count = 0
#             except neoapi.NeoException as e:
#                 print(f"[{self._identifier}] 🚨 Camera offline: {e}. Retrying in 5 sec...")
#                 time.sleep(5)
#                 try:
#                     self._camera.Connect(self._identifier)
#                     print(f"[{self._identifier}] ✅ Reconnected to camera.")
#                 except Exception as reconnect_error:
#                     print(f"[{self._identifier}] ❌ Reconnect failed: {reconnect_error}")

#     def _ProcessDetection(self):
#         while self._run:
#             if not self.frame_queue.empty():
#                 frame = self.frame_queue.get()
#                 processed_frame, obj1_percentage = track_looper(frame, self.model_weights)

#                 # Trigger looper alert
#                 insert_looper_alert(frame, obj1_percentage)

#                 with self._frame_lock:
#                     _, buffer = cv2.imencode('.jpg', processed_frame)
#                     self._latest_frame = buffer.tobytes()

#     def get_latest_frame(self):
#         with self._frame_lock:
#             return self._latest_frame

#     def _InitializeVideoWriter(self):
#         now = datetime.now()
#         folder_path = os.path.join(
#             self._base_directory,
#             str(now.year),
#             now.strftime("%B"),
#             f"{now.day:02d}",
#             self.profile_size,
#             f"{now.hour:02d}"
#         )
#         os.makedirs(folder_path, exist_ok=True)
#         video_filename = f'{now.strftime("%Y%m%d_%H%M%S")}.mp4'
#         video_path = os.path.join(folder_path, video_filename)
#         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#         self._video_writer = cv2.VideoWriter(
#             video_path, fourcc, 14,
#             (self._camera.f.Width.Get(), self._camera.f.Height.Get()),
#             isColor=True
#         )
#         if not self._video_writer.isOpened():
#             print(f"Error: Failed to initialize VideoWriter for {video_path}")
#             self._video_writer = None

# # ---------------- FLASK STREAM ----------------
# app = Flask(__name__)
# devices = []

# def generate_frames(camera_processor):
#     while True:
#         frame = camera_processor.get_latest_frame()
#         if frame is not None:
#             yield (b'--frame\r\n'
#                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# @app.route('/video_feed')
# def video_feed():
#     if not devices:
#         return "No camera connected", 404
#     return Response(generate_frames(devices[0]),
#                     mimetype='multipart/x-mixed-replace; boundary=frame')

# # ---------------- MAIN ----------------
# def parse_args():
#     parser = argparse.ArgumentParser(description="Stand16 YOLO Detection and Alerts")
#     parser.add_argument('--profile', type=str, required=True, choices=['10mm', '12mm', '16mm', '20mm', '40mm'])
#     parser.add_argument('--model_weights', type=str, required=True, help="Path to YOLO weights (.pt)")
#     parser.add_argument('--serial', type=str, required=True)
#     return parser.parse_args()


# def FindDevices(args):
#     devices_local = []
#     all_serials = [device.GetSerialNumber() for device in neoapi.CamInfoList_Get()]
#     print("📷 Detected cameras:", all_serials)
#     for device_info in neoapi.CamInfoList_Get():
#         if device_info.GetSerialNumber() == args.serial:
#             try:
#                 cam = CameraProcessor(args.serial, args.profile, args.model_weights)
#                 devices_local.append(cam)
#                 print(f"✅ Connected to camera {args.serial}")
#             except neoapi.NeoException as exc:
#                 print(f"❌ Error connecting to camera {args.serial}: {exc}")
#             break
#     if not devices_local:
#         print(f"❌ No camera found with serial number: {args.serial}")
#     return devices_local


# def main():
#     global devices
#     args = parse_args()
#     devices = FindDevices(args)
#     if not devices:
#         sys.exit(1)

#     # Start camera processing
#     for device in devices:
#         device.Setup(MemoryMode.cpu)
#         device.Start()

#     print("Video feed available at http://0.0.0.0:8002/video_feed")
#     serve(app, host='0.0.0.0', port=8002)

#     # Free devices on exit
#     for device in devices:
#         device.Stop()
#         device.FreeCamBuffers()


# if __name__ == "__main__":
#     main()
