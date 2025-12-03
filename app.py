import os
import torch
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from PIL import Image
import torchvision.transforms as transforms

# ------------------------------
# IMPORT YOUR MODEL
# ------------------------------
from model import DRModel

# ------------------------------
# FLASK SETUP
# ------------------------------
app = Flask(__name__)
app.secret_key = "super-secret-key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXT = {"png", "jpg", "jpeg"}

CLASS_LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
EDEMA_LABELS = {0: "No Risk", 1: "No Risk", 2: "Mild Risk", 3: "High Risk", 4: "High Risk"}

# ------------------------------
# IMAGE TRANSFORM
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ------------------------------
# LOAD MODEL
# ------------------------------
def load_model():
    model_path = os.path.join(BASE_DIR, "models", "dr_resnet50.pth")

    model = DRModel(num_classes=5)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ------------------------------
# HEATMAP NORMALIZATION FIX
# ------------------------------
def generate_heatmap(heatmap_raw, orig_path):
    heatmap = np.array(heatmap_raw)

    # If heatmap is HxWx1 → convert to HxW
    if len(heatmap.shape) == 3 and heatmap.shape[2] == 1:
        heatmap = heatmap[:, :, 0]

    # Normalize 0–255
    heatmap -= heatmap.min()
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()
    heatmap = (heatmap * 255).astype("uint8")

    # Apply color map
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Load original retina image
    orig = cv2.imread(orig_path)
    orig = cv2.resize(orig, (224, 224))

    # Overlay
    overlay = cv2.addWeighted(orig, 0.6, heatmap_color, 0.4, 0)

    # Save
    fname = "heatmap_" + os.path.basename(orig_path)
    save_path = os.path.join("static", "uploads", fname)
    cv2.imwrite(save_path, overlay)

    return save_path

# ------------------------------
# PREDICT FUNCTION
# ------------------------------
def predict_image(model, image_path):
    img = Image.open(image_path).convert("RGB")
    tensor_img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor_img)
        probs = torch.softmax(outputs, dim=1)
        confidence, cls = torch.max(probs, dim=1)

    dr_class = cls.item()
    dr_label = CLASS_LABELS[dr_class]
    edema_label = EDEMA_LABELS[dr_class]
    dr_confidence = float(confidence.item())

    # ------------------------
    # ⚠ YOUR HEATMAP LOGIC (Replace this later)
    # ------------------------
    heatmap_raw = np.random.rand(224, 224)   # TEMP placeholder
    # ------------------------

    heatmap_path = generate_heatmap(heatmap_raw, image_path)

    return dr_label, dr_confidence, edema_label, heatmap_path

# ------------------------------
# ROUTES
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html", prediction=None)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        flash("No file uploaded")
        return redirect(url_for("index"))

    file = request.files["image"]
    if file.filename == "":
        flash("Please select an image")
        return redirect(url_for("index"))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(save_path)

        dr_label, dr_conf, edema_label, heatmap_path = predict_image(model, save_path)

        return render_template(
            "index.html",
            prediction={
                "label": dr_label,
                "confidence": round(dr_conf * 100, 2),
                "edema": edema_label,
                "image_path": f"static/uploads/{filename}",
                "heatmap": heatmap_path
            }
        )

    flash("Allowed file types: png, jpg, jpeg")
    return redirect(url_for("index"))

# ------------------------------
# CHATBOT API
# ------------------------------
@app.route("/chat", methods=["POST"])
def chat():
    import json
    user_msg = json.loads(request.data)["message"]

    # Simple logic (can upgrade to LLM)
    if "dr" in user_msg.lower():
        reply = "Diabetic Retinopathy has 5 stages: No DR, Mild, Moderate, Severe, and Proliferative DR."
    elif "edema" in user_msg.lower():
        reply = "Macular Edema refers to swelling caused by leakage in retinal blood vessels."
    elif "hi" in user_msg.lower() or "hello" in user_msg.lower():
        reply = "Hello! Ask me anything about DR, retina images, or AI prediction."
    else:
        reply = "I'm a simple chatbot. I can answer questions about DR, edema, and AI screening."

    return {"reply": reply}

# ------------------------------
# RUN SERVER
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True)
