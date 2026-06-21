from flask import Flask, render_template, request
import cv2
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

def calculate_portrait_score(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return 0, "Image not readable"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    if len(faces) == 0:
        return 0, "No face detected"

    x, y, w, h = faces[0]

    height, width = gray.shape

    # Face Center Score
    face_center_x = x + w/2
    face_center_y = y + h/2

    image_center_x = width/2
    image_center_y = height/2

    center_distance = np.sqrt(
        (face_center_x - image_center_x)**2 +
        (face_center_y - image_center_y)**2
    )

    max_distance = np.sqrt(
        image_center_x**2 +
        image_center_y**2
    )

    center_score = 10 * (1 - center_distance/max_distance)

    # Face Size Score
    face_area = w * h
    image_area = width * height

    ratio = face_area / image_area

    size_score = min(10, ratio * 60)

    # Sharpness Score
    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    sharpness_score = min(10, sharpness / 100)

    final_score = (
        center_score +
        size_score +
        sharpness_score
    ) / 3

    return round(final_score, 1), "Face detected"

@app.route("/", methods=["GET", "POST"])
def home():
    score = None
    message = ""

    if request.method == "POST":
        file = request.files["image"]

        if file:
            path = os.path.join(
                UPLOAD_FOLDER,
                file.filename
            )

            file.save(path)

            score, message = calculate_portrait_score(path)

    return render_template(
        "index.html",
        score=score,
        message=message
    )

if __name__ == "__main__":
    app.run(debug=True)
