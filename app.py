from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

# Load pretrained model
model = load_model("google_cnn_defect_model.h5")

# Class labels (MUST match training folders)
class_labels = {
    0: "Fluid_Pound",
    1: "Gas_Interference",
    2: "Normal",
    3: "Traveling_Valve_Leak"
}

IMG_SIZE = 224

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            img = image.load_img(filepath, target_size=(IMG_SIZE, IMG_SIZE))
            img = image.img_to_array(img)
            img = np.expand_dims(img, axis=0)
            img = preprocess_input(img)

            preds = model.predict(img)
            class_index = np.argmax(preds)
            prediction = class_labels[class_index]
            confidence = round(np.max(preds) * 100, 2)
            image_path = filepath

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path
    )

if __name__ == "__main__":
    os.makedirs("static/uploads", exist_ok=True)
    app.run(debug=True)
