import threading
import tkinter as tk
from tkinter import Label
from datetime import datetime
import os
import pyautogui
import time
import psycopg2
from dotenv import load_dotenv
import traceback

# Load environment variables
load_dotenv('/data1/Bsp_Video_Analysis/.env')

# -------------------- DB UTILITIES --------------------
def test_connection():
    try:
        conn = psycopg2.connect(
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            host=os.getenv("DB_HOST"),
            port=os.getenv("DB_PORT")
        )
        print("✅ Successfully connected to the database.")
        conn.close()
    except Exception:
        print("❌ Failed to connect to the database:")
        traceback.print_exc()

def create_alerts_table():
    try:
        conn = psycopg2.connect(
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            host=os.getenv("DB_HOST"),
            port=os.getenv("DB_PORT")
        )
        cur = conn.cursor()
        create_table_query = """
        CREATE TABLE IF NOT EXISTS video_alerts (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            profile VARCHAR(100),
            alert_type VARCHAR(200),
            threshold NUMERIC,
            current_value NUMERIC,
            screenshot_path TEXT
        );
        """
        cur.execute(create_table_query)
        conn.commit()
        cur.close()
        conn.close()
        print("✅ Alerts table ready.")
    except Exception:
        print("❌ Error creating alerts table:")
        traceback.print_exc()

# -------------------- GENERIC ALERT HANDLER --------------------
def log_alert_to_db(log_time, profile, alert_type, threshold, current_value, screenshot_path):
    try:
        conn = psycopg2.connect(
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            host=os.getenv("DB_HOST"),
            port=os.getenv("DB_PORT")
        )
        cur = conn.cursor()
        insert_query = """
            INSERT INTO video_alerts (timestamp, profile, alert_type, threshold, current_value, screenshot_path)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        cur.execute(insert_query, (log_time, profile, alert_type, threshold, current_value, screenshot_path))
        conn.commit()
        cur.close()
        conn.close()
        print(f"✅ {alert_type} alert logged to database.")
    except Exception:
        print("❌ Failed to insert alert into DB:")
        traceback.print_exc()

def show_alert_window(profile, alert_type, message, log_time, event_folder, screenshot_name):
    def run_alert():
        root = tk.Tk()
        root.title("CVAH L2 VIDEO ANALYSIS ALERT")
        root.geometry("600x350+400+250")
        root.configure(bg="yellow")
        root.after(10000, root.destroy)

        Label(root, text=log_time.strftime("%Y-%m-%d %H:%M:%S"), font=("Arial", 20, "bold"), fg="red", bg="yellow").pack(pady=5)
        Label(root, text=f"Profile: {profile}", font=("Arial", 18, "bold"), fg="red", bg="yellow").pack(pady=5)
        Label(root, text="⚠ WARNING ⚠", font=("Arial", 18, "bold"), fg="red", bg="yellow").pack(pady=10)
        Label(root, text=message, font=("Arial", 11, "bold"), fg="red", bg="yellow").pack(pady=5)

        root.update()
        time.sleep(0.5)  # ensure window is rendered
        root.update_idletasks()

        x, y, width, height = root.winfo_x(), root.winfo_y(), root.winfo_width(), root.winfo_height()
        screenshot = pyautogui.screenshot(region=(x, y, width, height))
        screenshot_path = os.path.join(event_folder, screenshot_name)
        screenshot.save(screenshot_path)

        # Save to DB
        log_alert_to_db(log_time, profile, alert_type, None, None, screenshot_path)

        root.mainloop()

    threading.Thread(target=run_alert, daemon=True).start()

# -------------------- ALERT TYPES --------------------
def show_alert(profile, alert_type, threshold, current_value):
    if not isinstance(current_value, (int, float)):
        print(f"⚠️ Error: current_value ({current_value}) is not a number.")
        return
    if current_value <= threshold:
        return

    log_time = datetime.now()
    event_folder = os.path.join("CVAH_L2_ALERTS", log_time.strftime("%Y-%m-%d %H-%M-%S"))
    os.makedirs(event_folder, exist_ok=True)

    message = f"{alert_type}: {int(current_value)} exceeded {threshold}!"
    show_alert_window(profile, alert_type, message, log_time, event_folder, "alert_screenshot.png")

def show_rod_vibration_alert(profile, center_y):
    log_time = datetime.now()

    if center_y < 240:
        alert_message = "Rod Vibration Increased: Dog House Line 2 | Line 2B"
    elif center_y > 285:
        alert_message = "Rod Vibration Increased: Dog House Line 2 | Line 2A"
    elif 253 < center_y <= 273:
        alert_message = "Rod Vibration Detected: Intermediate Zone Line 2B"
    elif 273 < center_y <= 285:
        alert_message = "Rod Vibration Detected: Intermediate Zone Line 2A"
    else:
        return

    event_folder = os.path.join("CVAH_L2_ALERTS", log_time.strftime("%Y-%m-%d %H-%M-%S"))
    os.makedirs(event_folder, exist_ok=True)

    show_alert_window(profile, "Rod Vibration", alert_message, log_time, event_folder, "rod_vibration_alert.png")

def show_short_metal_alert(profile, start_time):
    current_time = datetime.now()

    # ensure start_time is datetime
    if isinstance(start_time, str):
        try:
            start_time = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            print(f"⚠️ Invalid start_time format: {start_time}")
            return

    elapsed_time = (current_time - start_time).seconds

    if elapsed_time < 20:
        log_time = current_time
        event_folder = os.path.join("CVAH_L2_ALERTS", log_time.strftime("%Y-%m-%d %H-%M-%S"))
        os.makedirs(event_folder, exist_ok=True)

        show_alert_window(profile, "Short Metal Travel", "Short Metal Travel Detected", log_time, event_folder, "short_metal_travel_alert.png")

# -------------------- DUMMY DATA PUSHER --------------------
# def insert_dummy_data_continuously():
#     def push_dummy():
#         while True:
#             try:
#                 log_time = datetime.now()
#                 profile = "20mm"
#                 alert_type = "Looper_Percentage_Up" if datetime.now().second % 2 == 0 else "Looper_Percentage_Down"
#                 threshold = 95.0
#                 current_value = round(threshold + 5 * (datetime.now().second % 3), 2)
#                 screenshot_path = "dummy/path/to/screenshot.png"

#                 conn = psycopg2.connect(
#                     dbname=os.getenv("DB_NAME"),
#                     user=os.getenv("DB_USER"),
#                     password=os.getenv("DB_PASSWORD"),
#                     host=os.getenv("DB_HOST"),
#                     port=os.getenv("DB_PORT")
#                 )
#                 cur = conn.cursor()
#                 insert_query = """
#                     INSERT INTO video_alerts (timestamp, profile, alert_type, threshold, current_value, screenshot_path)
#                     VALUES (%s, %s, %s, %s, %s, %s)
#                 """
#                 cur.execute(insert_query, (log_time, profile, alert_type, threshold, current_value, screenshot_path))
#                 conn.commit()
#                 cur.close()
#                 conn.close()
#                 print(f"🟢 Dummy data inserted at {log_time}")
#             except Exception:
#                 print("❌ Error inserting dummy data:")
#                 traceback.print_exc()

#             time.sleep(1)

#     threading.Thread(target=push_dummy, daemon=True).start()

# -------------------- MAIN --------------------
if __name__ == "__main__":
    try:
        test_connection()
        create_alerts_table()
        # insert_dummy_data_continuously()
        print("🚀 System is running. Real-time alerts and dummy inserts are active.")
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("🛑 Interrupted by user.")
    except Exception:
        print("❌ Unexpected error during startup:")
        traceback.print_exc()











