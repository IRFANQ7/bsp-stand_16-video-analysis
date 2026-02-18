# import os
# from datetime import datetime
# import psycopg2
# from dotenv import load_dotenv

# # Load environment variables from .env file
# load_dotenv()

# DB_NAME = os.getenv("DB_NAME")
# DB_USER = os.getenv("DB_USER")
# DB_PASSWORD = os.getenv("DB_PASSWORD")
# DB_HOST = os.getenv("DB_HOST")
# DB_PORT = os.getenv("DB_PORT")
# PROFILE = os.getenv("PROFILE")  # e.g., 16mm

# def insert_alert(obj_percentage, current_percentage):
#     """
#     Insert alert data into PostgreSQL table 'video_alerts'.
#     Columns assumed: timestamp, profile, obj_percentage, current_percentage
#     """
#     timestamp = datetime.now()  # current timestamp
    
#     query = """
#         INSERT INTO video_alerts (timestamp, profile, obj_percentage, current_percentage)
#         VALUES (%s, %s, %s, %s)
#     """

#     try:
#         # Connect to PostgreSQL
#         conn = psycopg2.connect(
#             dbname=DB_NAME,
#             user=DB_USER,
#             password=DB_PASSWORD,
#             host=DB_HOST,
#             port=DB_PORT
#         )
#         cursor = conn.cursor()
#         cursor.execute(query, (timestamp, PROFILE, obj_percentage, current_percentage))
#         conn.commit()
#         print(f"[INFO] Alert inserted into DB: {obj_percentage=} {current_percentage=}")
#     except Exception as e:
#         print(f"[ERROR] Failed to insert alert: {e}")
#     finally:
#         if cursor:
#             cursor.close()
#         if conn:
#             conn.close()



#30/01/2026

import os
from datetime import datetime
import psycopg2
from psycopg2 import pool
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
PROFILE = os.getenv("PROFILE")  # e.g. 16mm

# ---- Create connection pool ONCE ----
DB_POOL = psycopg2.pool.SimpleConnectionPool(
    minconn=1,
    maxconn=5,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT
)

def insert_alert(obj_percentage, current_percentage):
    """
    Insert alert data into PostgreSQL table 'video_alerts'.
    Columns:
    timestamp | profile | obj_percentage | current_percentage
    """
    conn = None
    cursor = None

    query = """
        INSERT INTO video_alerts
        (timestamp, profile, obj_percentage, current_percentage)
        VALUES (%s, %s, %s, %s)
    """

    try:
        conn = DB_POOL.getconn()
        cursor = conn.cursor()

        cursor.execute(
            query,
            (datetime.now(), PROFILE, obj_percentage, current_percentage)
        )

        conn.commit()
        print(f"[DB] Alert inserted: obj={obj_percentage:.2f}, current={current_percentage:.2f}")

    except Exception as e:
        print(f"[DB ERROR] Failed to insert alert: {e}")

    finally:
        if cursor:
            cursor.close()
        if conn:
            DB_POOL.putconn(conn)
