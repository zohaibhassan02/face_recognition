from flask import Flask, request, jsonify
import cv2
import os
import numpy as np
from deepface import DeepFace
from datetime import datetime

app = Flask(__name__)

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
                print(len(img_path))
                print(len(images))
    return images, image_paths

@app.route('/generate_embedding', methods=['GET', 'POST'])
def generate_embedding():
    # Get the name_id from the request
    data = request.get_json() or request.form
    name_id = data.get("name_id")

    if not name_id:
        return jsonify({"status": "error", "message": "Missing 'name_id'"}), 400

    database_folder = "database"
    embeddings_folder = "embeddings"
    os.makedirs(embeddings_folder, exist_ok=True)

    images, sample_images = load_images_from_folder(database_folder)

    if not sample_images:
        return jsonify({"status": "error", "message": "No images found in the database folder."}), 400

    embeddings = []
    for img_path in sample_images:
        try:
            rep = DeepFace.represent(img_path, model_name="ArcFace")
            embeddings.append(rep[0]["embedding"])
        except Exception as e:
            return jsonify({"status": "error", "message": f"DeepFace failed on image {img_path}: {str(e)}"}), 500

    person_embedding = np.mean(embeddings, axis=0)
    save_path = os.path.join(embeddings_folder, f"{name_id}.npy")
    np.save(save_path, person_embedding)

    return jsonify({
        "status": "success",
        "message": f"Embedding generated and saved for {name_id}.",
        "num_images": len(sample_images),
        "save_path": save_path
    })

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)