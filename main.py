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
VOTE_FRAMES = 30
VOTE_PASS_COUNT = 5
LOGOUT_THRESHOLD_FRAMES = 100
SAMPLES_TO_TAKE = 40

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
        print(f"Registered: {list(db.keys())}")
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
        
        # Simple crop logic for brevity (Use your full logic if needed)
        # Assuming you just want to grab faces:
        h, w = frame.shape[:2]
        dim = max(h, w)
        padded = cv2.copyMakeBorder(frame, (dim-h)//2, (dim-h+1)//2, (dim-w)//2, (dim-w+1)//2, cv2.BORDER_CONSTANT)
        padded = cv2.flip(padded, 1)
        bboxes, _, _ = face_detector.inference(padded)
        
        if len(bboxes) > 0:
            b = bboxes[0]
            x,y,w,h = int(b[0]), int(b[1]), int(b[2]), int(b[3])
            face = padded[max(0,y):y+h, max(0,x):x+w]
            if face.size > 0:
                emb = recognizer.get_embeddings(face)
                database.add_name(f"{args.register}_{count}", emb)
                count += 1
                print(f"Captured {count}/{SAMPLES_TO_TAKE}")
    cap.release()
    sys.exit(0)

# --- MAIN LOOP ---
print("\n[DMS RUNNING] Press Ctrl+C to stop.")

# Pre-calc padding
ret, image = cap.read()
h, w, _ = image.shape
target_dim = max(w, h)
pad_h, pad_w = (target_dim - h) // 2, (target_dim - w) // 2

current_driver_name = None
missing_face_counter = 0
vote_buffer = []

while True:
    ret, image = cap.read()
    if not ret: continue

    # 1. Phone
    phone_status = "No Phone"
    try:
        objs = object_detector.detect(image, threshold=0.5)
        for o in objs:
            if o['class_id'] == PHONE_CLASS_ID: phone_status = "PHONE FOUND"
    except: pass

    # 2. Face
    padded = cv2.copyMakeBorder(image, pad_h, pad_h + (0 if h%2==0 else 1), pad_w, pad_w + (0 if w%2==0 else 1), cv2.BORDER_CONSTANT)
    padded = cv2.flip(padded, 1)
    bboxes, landmarks, _ = face_detector.inference(padded)

    if len(bboxes) == 0:
        missing_face_counter += 1
        if current_driver_name and missing_face_counter > LOGOUT_THRESHOLD_FRAMES:
            print("\n[SYSTEM] Driver Left. Locking...")
            current_driver_name = None
            vote_buffer = []
        sys.stdout.write(f"\r[SCANNING] No Face... {phone_status}   ")
        sys.stdout.flush()
    else:
        missing_face_counter = 0
        bbox = bboxes[0]
        landmark = landmarks[0]

        if current_driver_name is None:
            # AUTH
            x,y,w_b,h_b = map(int, bbox[:4])
            face = padded[max(0,y):y+h_b, max(0,x):x+w_b]
            
            if face.size > 0:
                emb = recognizer.get_embeddings(face)
                name = database.find_name(emb).split('_')[0]
                vote_buffer.append(name if name != "Unknown" else "Unknown")
                
                sys.stdout.write(f"\r[AUTH] Votes: {len(vote_buffer)}/{VOTE_FRAMES} ({vote_buffer[-1]})")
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
                    vote_buffer = []
        else:
            # DMS
            aligned, M, _ = face_detector.align(padded, landmark)
            mesh_lm, _ = face_mesher.inference(aligned)
            mesh_inv = face_detector.inverse(mesh_lm, M)
            
            # Features
            mouth_r = get_mouth_ratio(mesh_inv, padded)
            l_box, r_box = get_eye_boxes(mesh_inv, padded.shape)
            l_eye = padded[l_box[0][1]:l_box[1][1], l_box[0][0]:l_box[1][0]]
            r_eye = padded[r_box[0][1]:r_box[1][1], r_box[0][0]:r_box[1][0]]

            alerts = []
            eye_status = "OPEN"
            
            if l_eye.size > 0 and r_eye.size > 0:
                l_l, _ = eye_mesher.inference(l_eye)
                r_l, _ = eye_mesher.inference(r_eye)
                avg_ratio = (get_eye_ratio(l_l, padded, l_box[0]) + get_eye_ratio(r_l, padded, r_box[0])) / 2
                
                if avg_ratio < EYE_CLOSED_THRESHOLD: 
                    eye_status = "DROWSY"
                    alerts.append("drowsy")
            
            if mouth_r > 0.3: alerts.append("yawning")
            if phone_status == "PHONE FOUND": alerts.append("phone_detected")
            
            if alerts:
                trigger_iot_alert(padded, current_driver_name, alerts)

            sys.stdout.write(f"\r[{current_driver_name}] Eyes:{eye_status} Alerts:{alerts if alerts else 'None'}")
            sys.stdout.flush()

cap.release()
mqtt_client.loop_stop()
