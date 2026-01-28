import cv2
from matplotlib import pyplot as plt
import numpy as np
import cv2
from deepface import DeepFace
import os
import cv2
from datetime import datetime

def load_images_from_folder(folder):
    images = []
    image_paths = []
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")
    for filename in os.listdir(folder):
        if filename.lower().endswith(valid_extensions):
            img_path = os.path.join(folder, filename)
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
                image_paths.append(img_path)
    return images, image_paths

database_folder = "database"
images, sample_images = load_images_from_folder(database_folder)
print("Sample Images:", sample_images)

# embeddings = []
# for img in sample_images:
#     rep = DeepFace.represent(img, model_name="ArcFace")
#     embeddings.append(rep[0]["embedding"])
# person_embedding = np.mean(embeddings, axis=0)
# print(person_embedding)
# np.save("embeddings/atif_2.npy", person_embedding)
# print("task done", len(sample_images))

# import cv2
# import numpy as np
# import os
# from deepface import DeepFace

# embedding_folder = "embeddings/"

# embeddings_dict = {}

# for file in os.listdir(embedding_folder):
#     if file.endswith(".npy"):
#         name = file.replace(".npy", "")
#         embeddings_dict[name] = np.load(os.path.join(embedding_folder, file))

# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# # rtsp_url = "rtsp://admin:123456@192.168.1.189/stream1"

# # cap = cv2.VideoCapture(rtsp_url)
# cap = cv2.VideoCapture(0)

# # cap.set(cv2.CAP_PROP_FPS, 60)  # Try setting to higher FPS
# # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Reduce resolution for speed
# # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# if not cap.isOpened():
#     print("Error: Could not open camera.")
#     exit()

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Error: Failed to capture frame")
#         break
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(50, 50))

#     for (x, y, w, h) in faces:
#         face_roi = frame[y:y+h, x:x+w]
#         try:
#             rep = DeepFace.represent(face_roi, model_name="ArcFace", enforce_detection=False)
#             if rep:
#                 new_embedding = np.array(rep[0]["embedding"])

#                 best_match = None
#                 highest_similarity = 0.0

#                 for name, stored_embedding in embeddings_dict.items():
#                     similarity = np.dot(stored_embedding, new_embedding) / (np.linalg.norm(stored_embedding) * np.linalg.norm(new_embedding))

#                     if similarity > highest_similarity:  
#                         highest_similarity = similarity
#                         best_match = name
                
#                 id_counter = 1
#                 if highest_similarity > 0.6:  
#                     unique_id = id_counter
#                     timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
#                     print(timestamp) 
#                     label = f"{best_match}_{unique_id}"
#                     print(label)
#                     color = (0, 255, 0)
#                     id_counter += 1
                
#                 else:
#                     id_counter = random.randint(1000, 9999)
#                     unique_id = id_counter
#                     label = f"Unknown~{unique_id}"
#                     color = (0, 0, 255)

#                 cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
#                 cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

#         except Exception as e:
#             print("Face processing error:", str(e))

#     cv2.imshow("Real-Time Face Verification (Press ESC to Exit)", frame)

#     key = cv2.waitKey(1) & 0xFF
#     if key == 27:
#         break

# cap.release()
# cv2.destroyAllWindows()


# import cv2
# import numpy as np
# import os
# from deepface import DeepFace

# # Function to Load Images from a Folder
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

# # Load images and compute embeddings
# database_folder = "database"
# images, sample_images = load_images_from_folder(database_folder)
# print(f"Loaded {len(sample_images)} sample images from database.")

# embeddings = []
# for img_path in sample_images:
#     try:
#         rep = DeepFace.represent(img_path, model_name="ArcFace", enforce_detection=False)
#         embeddings.append(rep[0]["embedding"])
#     except Exception as e:
#         print(f"Error processing {img_path}: {e}")

# if embeddings:
#     person_embedding = np.mean(embeddings, axis=0)
#     os.makedirs("embeddings", exist_ok=True)  # Ensure directory exists
#     np.save("embeddings/atif_1.npy", person_embedding)
#     print(f"Saved embedding for 'atif_1.npy' with {len(sample_images)} images.")
# else:
#     print("No valid embeddings were generated.")

# embedding_folder = "embeddings/"
# embeddings_dict = {}

# for file in os.listdir(embedding_folder):
#     if file.endswith(".npy"):
#         name = file.replace(".npy", "")
#         embeddings_dict[name] = np.load(os.path.join(embedding_folder, file))

# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# rtsp_url = "rtsp://admin:123456@192.168.1.189/stream1"  # Replace with your RTSP URL or use 0 for webcam
# cap = cv2.VideoCapture(rtsp_url)

# cap.set(cv2.CAP_PROP_FPS, 60)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# if not cap.isOpened():
#     print("Error: Could not open camera.")
#     exit()

# print("Starting real-time face verification... Press ESC to exit.")

# # Real-time Face Detection & Recognition
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Error: Failed to capture frame.")
#         break

#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(50, 50))

#     for (x, y, w, h) in faces:
#         face_roi = frame[y:y+h, x:x+w]

#         try:
#             rep = DeepFace.represent(face_roi, model_name="ArcFace", enforce_detection=False)
#             if rep:
#                 new_embedding = np.array(rep[0]["embedding"])
#                 best_match, highest_similarity = None, 0.0

#                 for name, stored_embedding in embeddings_dict.items():
#                     similarity = np.dot(stored_embedding, new_embedding) / (
#                         np.linalg.norm(stored_embedding) * np.linalg.norm(new_embedding)
#                     )
#                     if similarity > highest_similarity:
#                         highest_similarity, best_match = similarity, name
                
#                 if highest_similarity > 0.6:
#                     label, color = f"✅ {best_match} ({highest_similarity:.2f})", (0, 255, 0)
#                 else:
#                     label, color = "❌ Not Match", (0, 0, 255)

#                 cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
#                 cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

#         except Exception as e:
#             print(f"Face processing error: {e}")

#     cv2.imshow("Real-Time Face Verification (Press ESC to Exit)", frame)

#     if cv2.waitKey(1) & 0xFF == 27:
#         break

# cap.release()
# cv2.destroyAllWindows()
# print("Camera feed closed.")