# import cv2
# rtsp_url = "rtsp://admin:123456@192.168.1.189/stream1"

# # Open the IP camera stream
# cap = cv2.VideoCapture(rtsp_url)
# # cap = cv2.VideoCapture(1)  # Change 1 to the correct index for your external camera

# if not cap.isOpened():
#     print("Error: Could not open external camera.")
#     exit()

# while True:
#     ret, frame = cap.read()  # Read a frame from the camera
#     if not ret:
#         print("Error: Failed to capture image.")
#         break

#     cv2.imshow("External Camera", frame)  # Display the frame

#     # Press 'q' to exit the loop
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # Release the camera and close the window
# cap.release()
# cv2.destroyAllWindows()

#***************************************************************************
# import numpy as np
# from deepface import DeepFace

# person_embedding = np.load("person2_embedding.npy")

# new_face = r"captured_image.jpg"
# rep = DeepFace.represent(new_face, model_name="ArcFace")  
# new_embedding = np.array(rep[0]["embedding"])

# similarity = np.dot(person_embedding, new_embedding) / (np.linalg.norm(person_embedding) * np.linalg.norm(new_embedding))

# if similarity > 0.6:  
#     print("Match Found!")
# else:
#     print("No Match")

# ************************************************** for data based

                       # csv_file = "face_recognition_log.csv"

                        # with open(csv_file, mode="a", newline="") as file:
                        #     writer = csv.writer(file)
                        #     file.seek(0, 2)  
                        #     if file.tell() == 0: 
                        #         writer.writerow(["Timestamp", "Label", "Unique_ID"])
import random

generated_ids = set()

def generate_unique_id():
    while True:
        unique_id = random.randint(100, 999)
        if unique_id not in generated_ids:
            generated_ids.add(unique_id)
            return unique_id

# print(generate_unique_id())
print(generate_unique_id())