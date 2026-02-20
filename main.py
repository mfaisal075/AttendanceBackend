from fastapi import FastAPI, File, UploadFile, Form, HTTPException
import face_recognition
import mysql.connector
import json
import numpy as np
import io
import cv2
import logging
from datetime import datetime
import os
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# --- 1. DYNAMIC DATABASE CONNECTION ---
# Har school ki alag DB hai, isliye hum db_name parameter lenge
def get_db_connection(db_name, db_username, db_password):
    load_dotenv()
    config = {
        "host": os.getenv("DB_HOST"),        # <-- Remote PC IP
        "user": db_username,        # <-- Remote User
        "password": db_password,        # <-- Remote Password
        "database": db_name,          # <-- DYNAMIC NAME
        "port": int(os.getenv("DB_PORT", 3306))
    }
    return mysql.connector.connect(**config)

# --- FAST IMAGE RESIZING ---
def process_image(image_data):
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    height, width = rgb_img.shape[:2]
    if width > 800:
        scaling_factor = 800 / float(width)
        new_height = int(height * scaling_factor)
        rgb_img = cv2.resize(rgb_img, (800, new_height))
    
    return rgb_img

@app.get("/")
def home():
    return {"message": "Multi-Tenant System Online"}

# --- 2. REGISTER API (Dynamic) ---
@app.post("/register_face")
async def register_face(
    name: str = Form(...), 
    db_name: str = Form(...),  # <--- Mobile se School DB ka naam aayega
    db_username: str = Form(...),
    db_password: str = Form(...),
    user_id: str = Form(...),
    file: UploadFile = File(...)
):
    conn = None
    try:
        # A. Process Image
        image_data = await file.read()
        image = process_image(image_data)
        
        face_locations = face_recognition.face_locations(image, model="hog")
        if not face_locations:
            return {"status": "error", "message": "No face detected."}
        
        encodings = face_recognition.face_encodings(image, known_face_locations=face_locations)
        if not encodings:
            return {"status": "error", "message": "Could not encode face."}
        
        encoding_str = json.dumps(encodings[0].tolist())
        
        # B. Connect to SPECIFIC School DB
        conn = get_db_connection(db_name, db_username, db_password)
        cursor = conn.cursor()
        
        # C. Insert into 'tbl_candidates' (Aapke provided structure ke mutabiq)
        # Note: 'cand_name' column name confirm kar lein, agar 'name' hai to change karein
        sql = "UPDATE tbl_candidates SET face_encoding = %s WHERE id = %s"
        
        cursor.execute(sql, (encoding_str, user_id))
        conn.commit()
        
        return {"status": "success", "message": "Face registered successfully!"}

    except mysql.connector.Error as err:
        return {"status": "error", "message": f"DB Error: {err}"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
    finally:
        if conn: conn.close()

# --- 3. MARK ATTENDANCE API (Dynamic) ---
@app.post("/mark_attendance")
async def mark_attendance(
    db_name: str = Form(...), # <--- Mobile batayega kis school ki attendance hai
    db_username: str = Form(...),
    db_password: str = Form(...),
    file: UploadFile = File(...)
):
    conn = None
    try:
        # A. Process Image
        image_data = await file.read()
        unknown_image = process_image(image_data)
        
        face_locations = face_recognition.face_locations(unknown_image, model="hog")
        if not face_locations:
            return {"status": "error", "message": "No face detected"}
            
        unknown_encodings = face_recognition.face_encodings(unknown_image, known_face_locations=face_locations)
        if not unknown_encodings:
            return {"status": "error", "message": "Cannot recognize face"}

        unknown_encoding = unknown_encodings[0]

        # B. Connect to SPECIFIC School DB
        conn = get_db_connection(db_name, db_username, db_password)
        cursor = conn.cursor(dictionary=True)
        
        # C. Fetch Students from THIS School only
        # Hum 'tbl_candidates' se data uthayenge
        cursor.execute("SELECT id, cand_user_id, cand_bra_id, cand_school_id, cand_class_id, cand_section_id, cand_name, face_encoding FROM tbl_candidates WHERE face_encoding IS NOT NULL")
        students = cursor.fetchall()
        
        best_match = None
        min_distance = 0.55 # Threshold
        
        # D. Match Logic
        for student in students:
            try:
                # DB se encoding load karein
                known_encoding = np.array(json.loads(student['face_encoding']))
                
                # Compare
                distance = face_recognition.face_distance([known_encoding], unknown_encoding)[0]
                
                if distance < min_distance:
                    min_distance = distance
                    best_match = student
            except:
                continue
        
        if best_match:
            # E. Mark Attendance in 'tbl_student_attendance' table
            # Check for existing attendance for today
            cursor.execute("""
                SELECT id FROM tbl_student_attendances 
                WHERE std_cand_id = %s AND std_date = CURDATE()
            """, (best_match['id'],))
            
            existing = cursor.fetchone()

            if not existing:
                cursor.execute("""
                    INSERT INTO tbl_student_attendances (
                        std_user_id, std_cand_id, std_bra_id, std_school_id, 
                        std_class_id, std_section_id, std_attendance_status, 
                        std_status, std_date, created_at, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, CURDATE(), NOW(), NOW())
                """, (
                    best_match['cand_user_id'], 
                    best_match['id'], 
                    best_match['cand_bra_id'], 
                    best_match['cand_school_id'], 
                    best_match['cand_class_id'], 
                    best_match['cand_section_id'], 
                    'Present', 
                    'Y'
                ))
                conn.commit()
                return {
                    "status": "success",
                    "student": best_match['cand_name'],
                    "message": f"Attendance Marked for {best_match['cand_name']}"
                }
            else:
                # 2. CHECK: Do not mark attendance twice
                return {
                    "status": "failed",
                    "student": best_match['cand_name'],
                    "message": f"Attendance Already Marked for {best_match['cand_name']} Today"
                }
        else:
            # 1. CHECK: Do not mark attendance for unknown student
            return {"status": "failed", "message": "Student Not Recognized"}

    except mysql.connector.Error as err:
        return {"status": "error", "message": f"Could not connect to {db_name}: {err}"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
    finally:
        if conn: conn.close()