from ultralytics import YOLO
import cv2
import numpy as np
import time
import threading
import tkinter as tk
from tkinter import Label
import os
from datetime import datetime
import pyautogui
import psycopg2
from dotenv import load_dotenv

# ================================
# Load environment variables from .env
# ================================
load_dotenv()

DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
PROFILE = os.getenv("PROFILE", "UnknownProfile")

# ================================
# Global variables
# ================================
stuck_start_time = None
stuck_min_percentage = 25
stuck_max_percentage = 60
stuck_duration_sec = 3  # seconds to confirm stuck
alert_cooldown_sec = 30  # seconds between alerts
last_alert_time = None
MODEL = None  # YOLO model will be loaded once

# ================================
# Insert alert into PostgreSQL
# ================================
def insert_alert_to_db(current_value, screenshot_path):
    timestamp = datetime.now()
    profile = PROFILE

    query = """
        INSERT INTO video_alerts (timestamp, profile, alert_type, threshold, current_value, screenshot_path)
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    try:
        conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT
        )
        print("✅ Successfully connected to the database.")
        cur = conn.cursor()
        cur.execute(query, (
            timestamp,
            profile,
            None,       # alert_type NULL
            None,       # threshold NULL
            current_value,
            screenshot_path
        ))
        conn.commit()
        cur.close()
        conn.close()
        print(f"[✅ DB] Alert inserted: value={current_value}, screenshot={screenshot_path}")
    except Exception as e:
        print(f"[❌ DB] Failed to insert alert: {e}")

# ================================
# Load YOLO model
# ================================
def init_model(model_weights):
    global MODEL
    if MODEL is None:
        print(f"[INFO] Loading YOLO model: {model_weights}")
        MODEL = YOLO(model_weights)

# ================================
# Show Alert Window (async)
# ================================
def show_looper_alert(obj1_percentage):
    def _alert():
        root = tk.Tk()
        root.title("⚠ Looper Alert")
        root.geometry("500x250+400+200")
        root.configure(bg="red")

        log_time = datetime.now()
        Label(root, text=f"⚠ Looper Stuck at {obj1_percentage:.1f}%", 
              font=("Arial", 16, "bold"), fg="white", bg="red").pack(pady=20)
        Label(root, text=f"Time: {log_time.strftime('%Y-%m-%d %H:%M:%S')}",
              font=("Arial", 12), fg="white", bg="red").pack(pady=10)

        os.makedirs("alerts", exist_ok=True)
        root.update()
        time.sleep(0.5)

        x, y, width, height = root.winfo_x(), root.winfo_y(), root.winfo_width(), root.winfo_height()
        screenshot_path = os.path.join("alerts", f"alert_{log_time.strftime('%Y%m%d_%H%M%S')}.png")
        pyautogui.screenshot(region=(x, y, width, height)).save(screenshot_path)
        print(f"[📸] Screenshot saved: {screenshot_path}")

        # Insert alert into DB with screenshot path
        insert_alert_to_db(obj1_percentage, screenshot_path)

        root.after(30000, root.destroy)
        root.mainloop()

    threading.Thread(target=_alert, daemon=True).start()

# ================================
# Main Tracking Function
# ================================
def track_looper(frame, model_weights):
    global stuck_start_time, last_alert_time, MODEL

    if MODEL is None:
        init_model(model_weights)

    h, w = frame.shape[:2]

    # Draw reference lines
    cv2.line(frame, (362, 689), (390, 689), (0, 0, 255), 2)
    cv2.line(frame, (367, 542), (401, 542), (0, 255, 0), 2)
    cv2.putText(frame, "REF LINE 1", (362, 689), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(frame, "REF LINE 2", (367, 542), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Run YOLO keypoint detection
    results = MODEL.predict(frame, verbose=False, save=False)

    first_points = []
    obj1_percentage = None



    if results[0].keypoints is not None:
        keypoints_array = results[0].keypoints.xyn.cpu().numpy()

        # print("Detected objects this frame:", len(keypoints_array))
        # for i, k in enumerate(keypoints_array):
        #     print("  idx:", i, "y_pix:", int(k[0][1] * h))

        for obj_idx, keypoints in enumerate(keypoints_array):
            if keypoints.shape[0] == 0:
                continue

            x_norm, y_norm = keypoints[0]
            x_pix = int(x_norm * w)
            y_pix = int(y_norm * h)
            first_points.append((x_pix, y_pix))

            # Draw keypoint
            cv2.circle(frame, (x_pix, y_pix), 5, (0, 255, 0), -1)

            # print(f"151 --> Detected y_pix = {y_pix}")
            cv2.putText(frame, f"y={y_pix}", (x_pix+10, y_pix+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)



            # Calculate lift percentage
             ######## y_min, y_max = 582, 640
            y_min, y_max = 494, 560
            percentage_up = ((y_max - y_pix) / (y_max - y_min)) * 100
            percentage_up = np.clip(percentage_up, 0, 100)

            if obj_idx == 1:
                obj1_percentage = percentage_up
                cv2.putText(frame,
                            f"{percentage_up:.1f}% up",
                            (x_pix + 10, y_pix - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2)

    # Draw yellow line between first two objects
    if len(first_points) >= 2:
        cv2.line(frame, first_points[0], first_points[1], (0, 255, 255), 2)

    # # --- DUMMY TEMP VALUE FOR TESTING ALERT ---
    # temp = 55  # Simulated stuck percentage
    # obj1_percentage = temp

    if obj1_percentage is not None:
        if stuck_min_percentage <= obj1_percentage <= stuck_max_percentage:
            # print(f"176 [DEBUG] Looper at {obj1_percentage:.1f}% - checking for stuck...")
            if stuck_start_time is None:
                stuck_start_time = time.time()
            # print(f"179 time.time() - stuck_start_time:{time.time() - stuck_start_time}")
            if time.time() - stuck_start_time >= stuck_duration_sec:
                # print("179 [DEBUG] Looper confirmed stuck.")
                now = time.time()
                if (last_alert_time is None) or (now - last_alert_time >= alert_cooldown_sec):
                    # print("184 [DEBUG] Triggering alert...")
                    # Trigger alert window + DB insert
                    show_looper_alert(obj1_percentage)
                    last_alert_time = now
                    stuck_start_time = None
                    # print(f"189 [ALERT] Looper stuck at {obj1_percentage:.1f}%")
        else:
            # print(f"[DEBUG] Looper not stuck range: {obj1_percentage:.1f} (resetting timer)")
            stuck_start_time = None

    return frame




# from ultralytics import YOLO
# import cv2
# import numpy as np
# import time
# import threading
# import tkinter as tk
# from tkinter import Label
# import os
# from datetime import datetime
# import pyautogui
# import psycopg2
# from dotenv import load_dotenv

# # ================================
# # Load environment variables
# # ================================
# load_dotenv()

# DB_NAME = os.getenv("DB_NAME")
# DB_USER = os.getenv("DB_USER")
# DB_PASSWORD = os.getenv("DB_PASSWORD")
# DB_HOST = os.getenv("DB_HOST")
# DB_PORT = os.getenv("DB_PORT")
# PROFILE = os.getenv("PROFILE", "UnknownProfile")

# # ================================
# # Global variables
# # ================================
# stuck_start_time = None
# stuck_min_percentage = 25
# stuck_max_percentage = 60
# stuck_duration_sec = 3
# alert_cooldown_sec = 30
# last_alert_time = None
# MODEL = None


# # ================================
# # DB Connection Test
# # ================================
# def test_db_connection():
#     print("\n[🔌 DB TEST] Checking PostgreSQL connection...")
#     try:
#         conn = psycopg2.connect(
#             dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD,
#             host=DB_HOST, port=DB_PORT
#         )
#         conn.close()
#         print("[🟩 DB TEST] Connection OK")
#     except Exception as e:
#         print(f"[🟥 DB TEST] FAILED: {e}")


# # ================================
# # Debug fetch last rows
# # ================================
# def debug_fetch_latest_alerts(limit=5):
#     print("\n[🔍 DEBUG] Fetching latest alerts from DB...")
#     try:
#         conn = psycopg2.connect(
#             dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD,
#             host=DB_HOST, port=DB_PORT
#         )
#         cur = conn.cursor()
#         cur.execute(f"""
#             SELECT id, timestamp, current_value, screenshot_path
#             FROM video_alerts
#             ORDER BY id DESC
#             LIMIT {limit}
#         """)
#         rows = cur.fetchall()

#         if not rows:
#             print("⚠ No data found in video_alerts table!")
#         else:
#             print("✅ Latest Rows:")
#             for row in rows:
#                 print("   ", row)

#         cur.close()
#         conn.close()

#     except Exception as e:
#         print(f"[❌ DEBUG ERROR] {e}")


# # ================================
# # Insert alert into PostgreSQL
# # ================================
# def insert_alert_to_db(current_value, screenshot_path):
#     timestamp = datetime.now()
#     profile = PROFILE

#     print("\n[🟦 DB-DEBUG] Attempting alert insert:")
#     print(f"   timestamp      = {timestamp}")
#     print(f"   profile        = {profile}")
#     print(f"   current_value  = {current_value}")
#     print(f"   screenshot     = {screenshot_path}")

#     query = """
#         INSERT INTO video_alerts (
#             timestamp, profile, alert_type, threshold, current_value, screenshot_path
#         )
#         VALUES (%s, %s, %s, %s, %s, %s)
#         RETURNING id
#     """

#     try:
#         conn = psycopg2.connect(
#             dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD,
#             host=DB_HOST, port=DB_PORT
#         )
#         cur = conn.cursor()

#         cur.execute(query, (
#             timestamp,
#             profile,
#             None,
#             None,
#             current_value,
#             screenshot_path
#         ))

#         inserted_id = cur.fetchone()[0]
#         conn.commit()

#         print(f"[✅ DB] Insert SUCCESS → ID = {inserted_id}")

#         cur.close()
#         conn.close()

#         debug_fetch_latest_alerts()

#         return True

#     except Exception as e:
#         print(f"[❌ DB ERROR] Insert FAILED: {e}")
#         return False


# # ================================
# # Load YOLO model
# # ================================
# def init_model(model_weights):
#     global MODEL
#     if MODEL is None:
#         print(f"[INFO] Loading YOLO model: {model_weights}")
#         MODEL = YOLO(model_weights)


# # ================================
# # Display alert window + screenshot + DB insert
# # ================================
# def show_looper_alert(obj1_percentage):
#     def _alert():
#         root = tk.Tk()
#         root.title("⚠ Looper Alert")
#         root.geometry("500x250+400+200")
#         root.configure(bg="red")

#         log_time = datetime.now()

#         Label(root, text=f"⚠ Looper Stuck at {obj1_percentage:.1f}%",
#               font=("Arial", 16, "bold"), fg="white", bg="red").pack(pady=20)
#         Label(root, text=f"Time: {log_time.strftime('%Y-%m-%d %H:%M:%S')}",
#               font=("Arial", 12), fg="white", bg="red").pack(pady=10)

#         os.makedirs("alerts", exist_ok=True)
#         root.update()
#         time.sleep(0.5)

#         x, y, width, height = root.winfo_x(), root.winfo_y(), root.winfo_width(), root.winfo_height()
#         screenshot_path = os.path.join("alerts", f"alert_{log_time.strftime('%Y%m%d_%H%M%S')}.png")
#         pyautogui.screenshot(region=(x, y, width, height)).save(screenshot_path)

#         print(f"[📸] Screenshot saved: {screenshot_path}")

#         # Insert into DB
#         insert_alert_to_db(obj1_percentage, screenshot_path)

#         root.after(30000, root.destroy)
#         root.mainloop()

#     threading.Thread(target=_alert, daemon=True).start()


# # ================================
# # Main Tracking Function
# # ================================
# def track_looper(frame, model_weights):
#     global stuck_start_time, last_alert_time, MODEL

#     if MODEL is None:
#         init_model(model_weights)

#     h, w = frame.shape[:2]

#     # Draw reference lines
#     cv2.line(frame, (362, 689), (390, 689), (0, 0, 255), 2)
#     cv2.line(frame, (367, 542), (401, 542), (0, 255, 0), 2)

#     # Run YOLO
#     results = MODEL.predict(frame, verbose=False, save=False)

#     first_points = []
#     obj1_percentage = None

#     if results[0].keypoints is not None:
#         keypoints_array = results[0].keypoints.xyn.cpu().numpy()

#         for obj_idx, keypoints in enumerate(keypoints_array):
#             if keypoints.shape[0] == 0:
#                 continue

#             x_norm, y_norm = keypoints[0]
#             x_pix = int(x_norm * w)
#             y_pix = int(y_norm * h)

#             first_points.append((x_pix, y_pix))
#             cv2.circle(frame, (x_pix, y_pix), 5, (0, 255, 0), -1)

#             y_min, y_max = 494, 560
#             percentage_up = ((y_max - y_pix) / (y_max - y_min)) * 100
#             percentage_up = np.clip(percentage_up, 0, 100)

#             if obj_idx == 1:
#                 obj1_percentage = percentage_up

#     # Alert logic
#     if obj1_percentage is not None:
#         if stuck_min_percentage <= obj1_percentage <= stuck_max_percentage:
#             if stuck_start_time is None:
#                 stuck_start_time = time.time()

#             if time.time() - stuck_start_time >= stuck_duration_sec:
#                 now = time.time()
#                 if (last_alert_time is None) or (now - last_alert_time >= alert_cooldown_sec):
#                     show_looper_alert(obj1_percentage)
#                     last_alert_time = now
#                     stuck_start_time = None
#         else:
#             stuck_start_time = None

#     return frame
