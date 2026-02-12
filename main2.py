import pathlib
import sys
import time
import argparse
import cv2
import numpy as np
import os
import json
import uuid
import base64
import threading
import serial
import subprocess
import re
from datetime import datetime, timezone, timedelta
from collections import Counter
import paho.mqtt.client as mqtt

# --- IMPORTS (Your existing modules) ---
from face_detection import FaceDetector
from eye_landmark import EyeMesher
from face_landmark import FaceMesher
from obj_detect import ObjectDetector
from utils import *
from face_recognition import Facenet
from face_database import FaceDatabase

# ==========================================
# --- PART 1: AUTOMATIC INTERNET SETUP ---
# ==========================================
AT_PORT = '/dev/ttyUSB0'  # Check if this matches your board
APN = "airtelgprs.com"

def send_at(ser, cmd, wait=1):
    # print(f"[MODEM] CMD: {cmd}") # Uncomment for debug
    ser.write((cmd + '\r\n').encode())
    time.sleep(wait)
    return ser.read_all().decode(errors='ignore')

def setup_internet():
    print("\n[SYSTEM] 📡 Initializing Internet Connection...")
    ser = None
    try:
        ser = serial.Serial(AT_PORT, 115200, timeout=1)
        
        # 1. Initialize Modem
        send_at(ser, 'AT&D0')  # Prevent disconnect on close
        send_at(ser, f'AT+CGDCONT=1,"IP","{APN}"')
        send_at(ser, 'AT+CGACT=1,1', wait=2)
        send_at(ser, 'AT+QNETDEVCTL=1,1,1', wait=1) # Force ECM packet flow

        # 2. Get Public IP
        resp = send_at(ser, 'AT+CGCONTRDP=1', wait=1)
        match = re.search(r'"(\d+\.\d+\.\d+\.\d+)', resp)
        
        if match:
            wan_ip = match.group(1)
            print(f"[SYSTEM] ✅ Found Public IP: {wan_ip}")
            
            # 3. Configure Linux Network (MTU + NOARP + Route)
            subprocess.run("ip link set usb0 down", shell=True)
            subprocess.run("ip link set usb0 mtu 1300", shell=True) # Fix packet loss
            subprocess.run("ip link set usb0 arp off", shell=True)  # Fix unreachable
            subprocess.run("ip link set usb0 up", shell=True)
            subprocess.run("ip addr flush dev usb0", shell=True)
            subprocess.run(f"ip addr add {wan_ip}/32 dev usb0", shell=True, check=True)
            subprocess.run("ip route add default dev usb0 metric 1", shell=True, check=True)
            
            print("[SYSTEM] ✅ Network Configured.")
            
            # 4. Quick Ping Test
            res = subprocess.run(["ping", "-I", "usb0", "-c", "2", "8.8.8.8"], stdout=subprocess.DEVNULL)
            if res.returncode == 0:
                print("[SYSTEM] 🚀 ONLINE! Starting DMS...")
                return True
            else:
                print("[SYSTEM] ⚠️ Internet Configured but Ping Failed. Retrying...")
        else:
            print("[SYSTEM] ❌ Could not get IP from Modem.")

    except Exception as e:
        print(f"[SYSTEM] Modem Setup Error: {e}")
    finally:
        if ser: ser.close()
    return False

# RUN SETUP BEFORE ANYTHING ELSE
setup_internet()

# ==========================================
# --- PART 2: MQTT CONFIGURATION ---
# ==========================================
MQTT_BROKER = "43.205.58.131"
MQTT_PORT = 1884
MQTT_CLIENT_ID = "Thinture-client-adas"
MQTT_TOPIC = "adas1"
MQTT_USER = "Thinture"
MQTT_PASS = "Thinture"
DEVICE_ID = "ADAS_001"
ALERT_COOLDOWN = 5.0 

try:
    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=MQTT_CLIENT_ID)
except AttributeError:
    mqtt_client = mqtt.Client(client_id=MQTT_CLIENT_ID)

mqtt_client.username_pw_set(MQTT_USER, MQTT_PASS)
mqtt_connected = False

def on_connect(client, userdata, flags, rc, properties=None):
    global mqtt_connected
    if rc == 0:
        mqtt_connected = True
        print(f"\n[MQTT] ✅ Connected to Server!")
    else:
        print(f"\n[MQTT] ❌ Connection Failed. Code: {rc}")

def on_disconnect(client, userdata, rc, properties=None):
    global mqtt_connected
    mqtt_connected = False
    print(f"\n[MQTT] ⚠️ Disconnected")

try:
    mqtt_client.on_connect = on_connect
    mqtt_client.on_disconnect = on_disconnect
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_start()
except Exception as e:
    print(f"[MQTT ERROR] Failed to connect: {e}")

# ==========================================
# --- PART 3: ALERT LOGIC ---
# ==========================================
last_alert_time = 0

def send_alert_thread(payload):
    try:
        if mqtt_connected:
            mqtt_client.publish(MQTT_TOPIC, json.dumps(payload))
            states = payload.get("driverState", [])
            ts = payload.get("timestamp", "").split('T')[1].split('+')[0]
            print(f"\n[🚀 SENT @ {ts} IST] Alert: {states}")
        else:
            print("\n[❌ FAIL] Could not send: No Connection.")
    except Exception as e: 
        print(f"\n[❌ ERROR] {e}")

def trigger_iot_alert(image, driver_name, state_list):
    global last_alert_time
    if (time.time() - last_alert_time) < ALERT_COOLDOWN:
        return
    last_alert_time = time.time()

    try:
        h, w = image.shape[:2]
        scale = 480 / w
        small_img = cv2.resize(image, (480, int(h * scale)), interpolation=cv2.INTER_AREA)
        _, buffer = cv2.imencode('.jpg', small_img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        img_str = base64.b64encode(buffer).decode('utf-8')

        IST = timezone(timedelta(hours=5, minutes=30))
        timestamp_ist = datetime.now(IST).strftime("%Y-%m-%dT%H:%M:%S+05:30")

        payload = {
            "event_id": str(uuid.uuid4()),
            "deviceId": DEVICE_ID,
            "timestamp": timestamp_ist,
            "driver_name": driver_name or "Unknown",
            "driverState": state_list,
            "image_data": img_str
        }
        t = threading.Thread(target=send_alert_thread, args=(payload,))
        t.start()
    except Exception as e:
        print(f"[ERROR] Alert failed: {e}")

# ==========================================
# --- PART 4: YOUR DMS LOGIC ---
# ==========================================
MODEL_PATH = pathlib.Path("../models/")
DETECT_MODEL = "face_detection_front_128_full_integer_quant.tflite"
LANDMARK_MODEL = "face_landmark_192_full_integer_quant.tflite"
EYE_MODEL = "iris_landmark_quant.tflite"
PHONE_MODEL = "ssd_mobilenet_v1_quant.tflite"
RECOG_MODEL = "facenet_512_int_quantized.tflite"
DB_FILE = "driver_database.npy"

PHONE_CLASS_ID = 76
EYE_CLOSED_THRESHOLD = 0.30
RECOGNITION_THRESHOLD = 10.0
VOTE_FRAMES = 15  # Reduced from 30 for faster login
VOTE_PASS_COUNT = 8 # Reduced from 5 (needs ~50% confidence now)
SAMPLES_TO_TAKE = 40

# --- [NEW] IDENTITY PERSISTENCE SETTINGS ---
GRACE_PERIOD_SECONDS = 4.0   # How long to keep ID if face is lost
RE_VERIFY_INTERVAL = 60      # Re-verify embedding every 60 frames
# -------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument('-i', '--input', default='/dev/video0', help='input device')
parser.add_argument('-d', '--delegate', default='', help='delegate path')
parser.add_argument('--register', type=str, default=None)
parser.add_argument('--delete', type=str, default=None)
parser.add_argument('--list', action='store_true')
args = parser.parse_args()

# --- DATABASE OPERATIONS ---
if args.list:
    if os.path.exists(DB_FILE):
        db = np.load(DB_FILE, allow_pickle=True).item()
        # Extract the name part before '_' and use a set to get unique names only
        unique_names = sorted(list(set([k.split('_')[0] for k in db.keys()])))
        print(f"Registered Drivers: {unique_names}")
    else:
        print("Database not found or is empty.")
    sys.exit(0)

if args.delete:
    if os.path.exists(DB_FILE):
        db = np.load(DB_FILE, allow_pickle=True).item()
        keys = [k for k in db.keys() if k.startswith(args.delete)]
        for k in keys: del db[k]
        np.save(DB_FILE, db)
        print(f"Deleted {len(keys)} entries.")
    sys.exit(0)

# --- INIT MODELS ---
print("[INFO] Loading Models...", end=' ', flush=True)
face_detector = FaceDetector(model_path=str(MODEL_PATH / DETECT_MODEL), delegate_path=args.delegate, img_size=(128, 128))
recognizer = Facenet(str(MODEL_PATH / RECOG_MODEL), args.delegate)
database = FaceDatabase(db_file=DB_FILE, threshold=RECOGNITION_THRESHOLD)

if args.register is None:
    face_mesher = FaceMesher(model_path=str(MODEL_PATH / LANDMARK_MODEL), delegate_path=args.delegate)
    eye_mesher = EyeMesher(model_path=str(MODEL_PATH / EYE_MODEL), delegate_path=args.delegate)
    object_detector = ObjectDetector(model_path=str(MODEL_PATH / PHONE_MODEL), delegate_path=args.delegate)
print("Done.")

# --- CAMERA ---
cap_input = int(args.input) if args.input.isdigit() else args.input
cap = cv2.VideoCapture(cap_input)
if not cap.isOpened(): sys.exit(f"Error: Could not open camera {args.input}")

# --- REGISTRATION MODE ---
if args.register:
    print(f"[REGISTER] Capturing for {args.register}...")
    count = 0
    while count < SAMPLES_TO_TAKE:
        ret, frame = cap.read()
        if not ret: continue
        
        # Dynamic Padding for Registration
        h, w = frame.shape[:2]
        target_dim = max(h, w)
        pad_h = (target_dim - h) // 2
        pad_w = (target_dim - w) // 2
        padded = cv2.copyMakeBorder(frame, pad_h, pad_h + (0 if h%2==0 else 1), pad_w, pad_w + (0 if w%2==0 else 1), cv2.BORDER_CONSTANT)
        padded = cv2.flip(padded, 1)
        
        bboxes, _, _ = face_detector.inference(padded)
        
        if len(bboxes) > 0:
            b = bboxes[0]
            x,y,w_b,h_b = int(b[0]), int(b[1]), int(b[2]), int(b[3])
            
            # --- IMPROVEMENT 1: Add 20% margin for FaceNet Context ---
            margin_x, margin_y = int(w_b * 0.2), int(h_b * 0.2)
            y1, y2 = max(0, y - margin_y), min(padded.shape[0], y + h_b + margin_y)
            x1, x2 = max(0, x - margin_x), min(padded.shape[1], x + w_b + margin_x)
            face = padded[y1:y2, x1:x2]
            
            if face.size > 0:
                # --- IMPROVEMENT 2: Apply CLAHE to normalize shadows/lighting ---
                gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                face_enhanced = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
                
                emb = recognizer.get_embeddings(face_enhanced)
                database.add_name(f"{args.register}_{count}", emb)
                count += 1
                sys.stdout.write(f"\rCaptured {count}/{SAMPLES_TO_TAKE} (Keep moving head slightly)")
                sys.stdout.flush()
                time.sleep(0.1) # Brief pause for stability
    print("\n[SUCCESS] Registration Complete.")
    cap.release()
    sys.exit(0)

# ==========================================
# --- MAIN DMS LOOP ---
# ==========================================
print("\n[DMS RUNNING] Press Ctrl+C to stop.")

current_driver_name = None
vote_buffer = []

# [NEW] Industry Standard Variables
last_seen_time = time.time()
frame_count = 0
eye_closed_start_time = None 
last_eye_closed_time = 0

while True:
    ret, image = cap.read()
    if not ret: continue

    h, w, _ = image.shape
    target_dim = max(w, h)
    pad_h = (target_dim - h) // 2
    pad_w = (target_dim - w) // 2

    # 1. Phone Logic 
    phone_status = "No Phone"
    try:
        objs = object_detector.detect(image, threshold=0.5)
        for o in objs:
            if o['class_id'] == PHONE_CLASS_ID: phone_status = "PHONE FOUND"
    except: pass

    # 2. Face Processing
    padded = cv2.copyMakeBorder(image, pad_h, pad_h + (0 if h%2==0 else 1), pad_w, pad_w + (0 if w%2==0 else 1), cv2.BORDER_CONSTANT)
    padded = cv2.flip(padded, 1)
    
    bboxes, landmarks, _ = face_detector.inference(padded)

    # ==========================================
    # --- [NEW] HYSTERESIS & IDENTITY LOGIC ---
    # ==========================================
    if len(bboxes) == 0:
        eye_closed_start_time = None # Reset timer if face is lost
        
        if current_driver_name is None:
            # Not logged in, clear buffers
            if len(vote_buffer) > 0:
                vote_buffer = []
            sys.stdout.write(f"\r[SCANNING] Looking for face... {phone_status}    ")
            sys.stdout.flush()
        else:
            # Logged in, apply GRACE PERIOD
            time_absent = time.time() - last_seen_time
            if time_absent > GRACE_PERIOD_SECONDS:
                print(f"\n[SYSTEM] Driver absent for {time_absent:.1f}s. Logging out...")
                current_driver_name = None
                vote_buffer = []
            else:
                sys.stdout.write(f"\r[GRACE] {current_driver_name} lost ({GRACE_PERIOD_SECONDS - time_absent:.1f}s left) {phone_status}   ")
                sys.stdout.flush()
        
        continue # Skip rest of DMS logic (no face to process)

    else:
        # Face is found! Reset absent timer
        last_seen_time = time.time()
        bbox = bboxes[0]
        landmark = landmarks[0]

        if current_driver_name is None:
            # --- AUTHENTICATING STATE ---
            x,y,w_b,h_b = map(int, bbox[:4])
            
            # --- ADD MARGIN ---
            margin_x, margin_y = int(w_b * 0.2), int(h_b * 0.2)
            y1, y2 = max(0, y - margin_y), min(padded.shape[0], y + h_b + margin_y)
            x1, x2 = max(0, x - margin_x), min(padded.shape[1], x + w_b + margin_x)
            face = padded[y1:y2, x1:x2]
            
            if face.size > 0:
                # --- ADD CLAHE LIGHTING EQUALIZATION ---
                gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                face_enhanced = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
                
                emb = recognizer.get_embeddings(face_enhanced)
                name_raw = database.find_name(emb)
                
                if name_raw == "Unknown":
                    vote_buffer.append("Unknown")
                else:
                    vote_buffer.append(name_raw.split('_')[0])
                
                sys.stdout.write(f"\r[AUTH] Votes: {len(vote_buffer)}/{VOTE_FRAMES} ({vote_buffer[-1]})    ")
                sys.stdout.flush()

                if len(vote_buffer) >= VOTE_FRAMES:
                    c = Counter(vote_buffer)
                    if "Unknown" in c: del c["Unknown"]
                    
                    if c:
                        winner, count = c.most_common(1)[0]
                        if count >= VOTE_PASS_COUNT:
                            current_driver_name = winner
                            print(f"\n[LOGIN] Welcome {winner}")
                            trigger_iot_alert(padded, winner, ["LOGIN_SUCCESS"])
                            frame_count = 0 # Start tracking frames
                        else:
                            print(f"\n[DENIED] Unrecognized ({winner}: {count}/{VOTE_FRAMES})")
                    else:
                        print("\n[DENIED] Unknown User")
                        
                    vote_buffer = []

        else:
            # --- TRACKING STATE (DMS LOGIC) ---
            frame_count += 1
            
            # Periodically Re-Verify Identity
            if frame_count % RE_VERIFY_INTERVAL == 0:
                x,y,w_b,h_b = map(int, bbox[:4])
                
                # --- APPLY MARGIN & CLAHE FOR RE-VERIFICATION TOO ---
                margin_x, margin_y = int(w_b * 0.2), int(h_b * 0.2)
                y1, y2 = max(0, y - margin_y), min(padded.shape[0], y + h_b + margin_y)
                x1, x2 = max(0, x - margin_x), min(padded.shape[1], x + w_b + margin_x)
                face = padded[y1:y2, x1:x2]
                
                if face.size > 0:
                    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                    face_enhanced = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

                    emb = recognizer.get_embeddings(face_enhanced)
                    verify_name = database.find_name(emb).split('_')[0]
                    if verify_name != current_driver_name and verify_name != "Unknown":
                        print(f"\n[SWITCH] Driver changed: {current_driver_name} -> {verify_name}. Re-authenticating...")
                        current_driver_name = None
                        vote_buffer = []
                        continue

            # Run standard DMS Extraction
            aligned, M, _ = face_detector.align(padded, landmark)
            mesh_lm, _ = face_mesher.inference(aligned)
            mesh_inv = face_detector.inverse(mesh_lm, M)
            
            r_vec, t_vec = face_detector.decode_pose(landmark)
            pitch, roll, yaw = get_face_angle(r_vec, t_vec)

            mouth_r = get_mouth_ratio(mesh_inv, padded)
            l_box, r_box = get_eye_boxes(mesh_inv, padded.shape)
            
            l_eye = padded[l_box[0][1]:l_box[1][1], l_box[0][0]:l_box[1][0]]
            r_eye = padded[r_box[0][1]:r_box[1][1], r_box[0][0]:r_box[1][0]]

            direction = "Forward"
            yawn_status = "Normal"
            eye_status = "OPEN"
            alerts = []

            # Gaze Logic
            if yaw > 15: direction = "LEFT"
            elif yaw < -15: direction = "RIGHT"
            elif pitch > 30: direction = "UP"
            elif pitch < -13: direction = "DOWN"

            # Robust Eye Logic
            EYE_RESET_TOLERANCE = 0.5 
            
            if l_eye.size > 0 and r_eye.size > 0:
                l_l, _ = eye_mesher.inference(l_eye)
                r_l, _ = eye_mesher.inference(r_eye)
                
                try:
                    l_ratio = get_eye_ratio(l_l, padded, l_box[0])
                    r_ratio = get_eye_ratio(r_l, padded, r_box[0])
                    avg_ratio = (l_ratio + r_ratio) / 2
                    
                    if avg_ratio < EYE_CLOSED_THRESHOLD: 
                        last_eye_closed_time = time.time()
                        if eye_closed_start_time is None:
                            eye_closed_start_time = time.time()
                        
                        duration_closed = time.time() - eye_closed_start_time
                        
                        if duration_closed > 2.0: 
                            eye_status = "DROWSY"
                            alerts.append("drowsy")
                        else:
                            eye_status = f"CLOSING {duration_closed:.1f}s"
                    
                    else:
                        time_since_closed = time.time() - last_eye_closed_time

                        if time_since_closed < EYE_RESET_TOLERANCE:
                            if eye_closed_start_time is not None:
                                duration_closed = time.time() - eye_closed_start_time
                                eye_status = f"WAITING {duration_closed:.1f}s"
                        else:
                            eye_closed_start_time = None
                            eye_status = "OPEN"

                except Exception as e: 
                    print(f"Eye Error: {e}")
                    eye_closed_start_time = None
            else:
                eye_closed_start_time = None

            if mouth_r > 0.3: 
                yawn_status = "YAWNING"
                alerts.append("yawning")
            
            if phone_status == "PHONE FOUND": 
                alerts.append("phone_detected")
            
            if alerts:
                trigger_iot_alert(padded, current_driver_name, alerts)

            sys.stdout.write(f"\r[{current_driver_name}] Gaze:{direction:7} | Eyes:{eye_status:12} | {yawn_status:7} | {phone_status}   ")
            sys.stdout.flush()

cap.release()
mqtt_client.loop_stop()
