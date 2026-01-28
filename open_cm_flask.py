from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import os
from deepface import DeepFace
from matplotlib import pyplot as plt
import numpy as np
from deepface import DeepFace
from datetime import datetime
import csv
import random
from datetime import datetime
import uuid

# # app = Flask(__name__)

# def load_images_from_folder(folder):
#     images = []
#     image_paths = []
#     valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")
#     for filename in os.listdir(folder):
#         if filename.lower().endswith(valid_extensions):
#             img_path = os.path.join(folder, filename)
#             img = cv2.imread(img_path)
#             if img is not None:
#                 images.append(img)
#                 image_paths.append(img_path)
#     return images, image_paths

# database_folder = "database"
# images, sample_images = load_images_from_folder(database_folder)
# print("Sample Images:", sample_images)

# embeddings = []
# for img in sample_images:
#     rep = DeepFace.represent(img, model_name="ArcFace")
#     embeddings.append(rep[0]["embedding"])
# person_embedding = np.mean(embeddings, axis=0)
# print(person_embedding)
# np.save("embeddings/atif~1.npy", person_embedding)
# print("task done", len(sample_images))

from flask import Flask, render_template, Response, jsonify, send_from_directory
import cv2
import numpy as np
import os
from deepface import DeepFace
from datetime import datetime
import uuid
import csv

app = Flask(__name__)

embedding_folder = "embeddings/"
embeddings_dict = {}

if os.path.exists(embedding_folder):
    for file in os.listdir(embedding_folder):
        if file.endswith(".npy"):
            name = file.replace(".npy", "")
            embeddings_dict[name] = np.load(os.path.join(embedding_folder, file))

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
camera = None

def initialize_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)

def release_camera():
    global camera
    if camera is not None and camera.isOpened():
        camera.release()
        cv2.destroyAllWindows()
        camera = None
# embeddings_dict = {}

unknown_faces = {}      
unknown_timeout = 100

def generate_frames():
    global camera, unknown_faces
    frame_count = 0
    
    while True:
        if camera is None or not camera.isOpened():
            break
        
        success, frame = camera.read()
        if not success:
            break
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(50, 50))
            pad = 20

            for (x, y, w, h) in faces:
                x1 = max(x - pad, 0)
                y1 = max(y - pad, 0)
                x2 = min(x + w + pad, frame.shape[1])
                y2 = min(y + h + pad, frame.shape[0])
                face_roi = frame[y1:y2, x1:x2]

                # face_roi = frame[y:y+h, x:x+w]
                label = "Unknown"
                image_path = ""
                
                try:
                    rep = DeepFace.represent(face_roi, model_name="ArcFace", enforce_detection=False)
                    if rep and 'embedding' in rep[0]:
                        new_embedding = np.array(rep[0]["embedding"])
                        best_match = None
                        highest_similarity = 0.0
                        
                        for name, stored_embedding in embeddings_dict.items():
                            similarity = np.dot(stored_embedding, new_embedding) / (np.linalg.norm(stored_embedding) * np.linalg.norm(new_embedding))
                            if similarity > highest_similarity:
                                highest_similarity = similarity
                                best_match = name
                        
                        recognized_faces_dir = "recognized_faces"
                        unknown_faces_dir = "unknown_faces"
                        csv_file = "face_recognition_log.csv"
                        
                        os.makedirs(recognized_faces_dir, exist_ok=True)
                        os.makedirs(unknown_faces_dir, exist_ok=True)
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
                        
                        if highest_similarity > 0.3:
                            label = f"{best_match}"
                            color = (0, 255, 0)
                            image_path = os.path.join(recognized_faces_dir, f"{label}.jpg")
                        else:
                            found = False
                            for unknown_id, (prev_embedding, last_seen) in unknown_faces.items():
                                similarity = np.dot(prev_embedding, new_embedding) / (np.linalg.norm(prev_embedding) * np.linalg.norm(new_embedding))
                                
                                if similarity >= 0.9:
                                    label = f"Unknown~{unknown_id}"
                                    unknown_faces[unknown_id] = (new_embedding, frame_count)  # Update last seen
                                    found = True
                                    break
                            
                            if not found:
                                unique_id = random.randint(100, 9999)
                                while unique_id in unknown_faces:
                                    unique_id = random.randint(100, 9999)
                                    
                                label = f"Unknown~{unique_id}"
                                unknown_faces[unique_id] = (new_embedding, frame_count)

                            color = (0, 0, 255)
                            image_path = os.path.join(unknown_faces_dir, f"{label}.jpg")
                        
                        if face_roi is not None and face_roi.size > 0:
                            cv2.imwrite(image_path, face_roi)
                        
                        with open(csv_file, mode="a", newline="") as file:
                            writer = csv.writer(file)
                            writer.writerow([timestamp, label, image_path])
                        
                        # cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
                except Exception as e:
                    print("Face processing error:", str(e))
            
            to_remove = [uid for uid, (_, last_seen) in unknown_faces.items() if frame_count - last_seen > unknown_timeout]
            for uid in to_remove:
                del unknown_faces[uid]
            
            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            frame_count += 1

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_camera():
    initialize_camera()
    return jsonify({"status": "Camera started"})

@app.route('/stop_camera')
def stop_camera():
    release_camera()
    return jsonify({"status": "Camera stopped"})

RECOGNIZED_FOLDER = "recognized_faces"
UNKNOWN_FOLDER = "unknown_faces"

@app.route('/recognized_faces/<path:filename>')
def serve_recognized_faces(filename):
    return send_from_directory(RECOGNIZED_FOLDER, filename)

@app.route('/unknown_faces/<path:filename>')
def serve_unknown_faces(filename):
    return send_from_directory(UNKNOWN_FOLDER, filename)

@app.route('/get_latest_faces')
def get_latest_faces():
    def get_all_images(folder):
        """Returns all image file paths sorted by creation time (oldest to newest)."""
        if os.path.exists(folder) and os.listdir(folder):
            files = [f for f in os.listdir(folder) if f.endswith((".jpg", ".png", ".jpeg"))]
            files.sort(key=lambda f: os.path.getctime(os.path.join(folder, f)))  # Sort by creation time
            return [f"/{folder}/{file}" for file in files], [file.split(".")[0] for file in files]
        return [], []

    recognized_faces, recognized_labels = get_all_images(RECOGNIZED_FOLDER)
    unknown_faces, unknown_labels = get_all_images(UNKNOWN_FOLDER)

    return jsonify({
        "recognized": recognized_faces,  
        "recognized_labels": recognized_labels,
        "unknown": unknown_faces,  
        "unknown_labels": unknown_labels
    })

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)

# @app.route('/recognized_faces/<path:filename>')
# def serve_recognized_faces(filename):
#     return send_from_directory("recognized_faces", filename)

# @app.route('/unknown_faces/<path:filename>')
# def serve_unknown_faces(filename):
#     return send_from_directory("unknown_faces", filename)

# @app.route('/get_latest_faces')
# def get_latest_faces():
#     recognized_faces_dir = "recognized_faces"
#     unknown_faces_dir = "unknown_faces"
    
#     def get_latest_image(folder):
#         if os.path.exists(folder) and os.listdir(folder):
#             files = [f for f in os.listdir(folder) if f.endswith((".jpg", ".png"))]
#             if files:
#                 latest_file = max(files, key=lambda f: os.path.getctime(os.path.join(folder, f)))
#                 return f"/{folder}/{latest_file}", latest_file.split(".")[0]
#         return None, None
    
#     recognized_face, recognized_label = get_latest_image(recognized_faces_dir)
#     unknown_face, unknown_label = get_latest_image(unknown_faces_dir)
    
#     return jsonify({
#         "recognized": recognized_face if recognized_face else "",
#         "recognized_label": recognized_label if recognized_label else "Unknown",
#         "unknown": unknown_face if unknown_face else "",
#         "unknown_label": unknown_label if unknown_label else "Unknown"
#     })

# if __name__ == "__main__":
#     app.run(debug=True, use_reloader=False)