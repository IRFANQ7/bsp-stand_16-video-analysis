import json
import redis

# Connect to Redis
redis_client = redis.Redis(host='localhost', port=6379, db=0)

# Updated configuration with new key names
config_json = {
    "models": {
        "10mm_weights": "10mm_weights/10mm_rod_flapper_key_points.pt",
        "12mm_weights": "12mm_weights/12mm_looper.pt.pt",
        "16mm_weights": "16mm_weights/16mm_rod_flapper_key_points.pt",
        "20mm_weights": "20mm_weights/20mm_rod_flapper_key_points.pt",
        "40mm_weights": "40mm_weights/40mm_rod_flapper_key_points.pt"
    },
    "profiles": {
        "10mm": {
            "y_min": 335,
            "y_max": 370,
            "stand_fixed_x1": 406,
            "stand_fixed_y1": 4,
            "stand_fixed_x2": 861,
            "stand_fixed_y2": 527
        },
        "12mm": {
            "y_min": 340,
            "y_max": 375,
            "stand_fixed_x1": 400,
            "stand_fixed_y1": 10,
            "stand_fixed_x2": 860,
            "stand_fixed_y2": 520
        },
        "16mm": {
            "y_min": 330,
            "y_max": 368,
            "stand_fixed_x1": 405,
            "stand_fixed_y1": 5,
            "stand_fixed_x2": 859,
            "stand_fixed_y2": 526
        },
        "20mm": {
            "y_min": 337,
            "y_max": 372,
            "stand_fixed_x1": 407,
            "stand_fixed_y1": 8,
            "stand_fixed_x2": 862,
            "stand_fixed_y2": 525
        },
        "40mm": {
            "y_min": 335,
            "y_max": 370,
            "stand_fixed_x1": 406,
            "stand_fixed_y1": 4,
            "stand_fixed_x2": 861,
            "stand_fixed_y2": 527
        }
    }
}

# Store config in Redis
redis_client.set("profile_config", json.dumps(config_json))
print("Configuration stored in Redis!")

# Function to retrieve config
def get_config():
    config_data = redis_client.get("profile_config")
    if config_data:
        return json.loads(config_data)
    else:
        print("No configuration found in Redis.")
        return None

# Retrieve and print
retrieved_config = get_config()
if retrieved_config:
    print("Models:", json.dumps(retrieved_config.get("models", {}), indent=4))
    print("Profiles:", json.dumps(retrieved_config.get("profiles", {}), indent=4))
