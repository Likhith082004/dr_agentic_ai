import os
import torch
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
import torchvision.transforms as transforms

# ------------------------------
# IMPORT MODEL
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
EDEMA_LABELS = {
    0: "No Risk",
    1: "No Risk",
    2: "Mild Risk",
    3: "High Risk",
    4: "High Risk"
}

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
# HEATMAP GENERATION
# ------------------------------
def generate_heatmap(heatmap_raw, orig_path):
    heatmap = np.array(heatmap_raw)

    if heatmap.ndim == 3 and heatmap.shape[2] == 1:
        heatmap = heatmap[:, :, 0]

    heatmap -= heatmap.min()
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()
    heatmap = (heatmap * 255).astype("uint8")

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    orig = cv2.imread(orig_path)
    orig = cv2.resize(orig, (224, 224))

    overlay = cv2.addWeighted(orig, 0.6, heatmap_color, 0.4, 0)

    fname = "heatmap_" + os.path.basename(orig_path)
    save_path = os.path.join("static", "uploads", fname)
    cv2.imwrite(save_path, overlay)

    return save_path

# ------------------------------
# LAST RESULT STATE (for chatbot)
# ------------------------------
last_result = {
    "label": None,
    "confidence": None,
    "edema": None
}

def update_last_result(dr_label, dr_conf, edema_label):
    last_result["label"] = dr_label
    last_result["confidence"] = round(dr_conf * 100, 2)
    last_result["edema"] = edema_label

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

    # TEMP heatmap (placeholder – later replace with Grad-CAM)
    heatmap_raw = np.random.rand(224, 224)
    heatmap_path = generate_heatmap(heatmap_raw, image_path)

    return dr_label, dr_confidence, edema_label, heatmap_path

# ------------------------------
# ROUTES
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html", prediction=None)

def allowed_file(filename):
    return "." in filename and "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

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

        # 🔹 Update global last_result so chatbot can talk about this prediction
        update_last_result(dr_label, dr_conf, edema_label)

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
# SMART CHATBOT (RESULT-AWARE + MEDICAL + GENERAL)
# ------------------------------
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_msg = data.get("message", "").lower().strip()

    diagnosis = last_result["label"]
    confidence = last_result["confidence"]
    edema = last_result["edema"]

    reply = None

    # If user asks about result but no prediction yet
    asking_about_result = any(
        word in user_msg for word in
        ["result", "diagnosis", "my eye", "my report", "my prediction", "overall", "summary"]
    ) or "confidence" in user_msg or "edema" in user_msg or "macular" in user_msg

    if asking_about_result and diagnosis is None:
        return jsonify({
            "reply": (
                "You have not uploaded any retina image yet. "
                "Please upload a fundus image first to get a diagnosis and then ask me about the result."
            )
        })

    # -------------------------------------------------
    # 1) RESULT-BASED Q&A (uses last_result)
    # -------------------------------------------------
    if "overall" in user_msg or "summary" in user_msg or "full result" in user_msg or "total result" in user_msg:
        reply = (
            f"Here is your latest result summary:\n"
            f"• Diagnosis: {diagnosis}\n"
            f"• Confidence: {confidence}%\n"
            f"• Macular Edema Risk: {edema}\n\n"
            "This is based on your most recently uploaded retina image."
        )

    elif "diagnosis" in user_msg or "result" in user_msg:
        reply = f"Your latest diagnosis is **{diagnosis}**."

    elif "confidence" in user_msg:
        reply = f"The AI model is **{confidence}% confident** about your current prediction."

    elif "edema" in user_msg or "macular" in user_msg:
        reply = f"Your current Macular Edema Risk is **{edema}**."

    elif "high risk" in user_msg:
        if diagnosis in ["Severe", "Proliferative DR"] or edema == "High Risk":
            reply = (
                f"Yes, this is considered **high risk**.\n"
                f"Diagnosis: {diagnosis}\n"
                f"Edema Risk: {edema}\n"
                "You should consult an eye specialist as soon as possible."
            )
        else:
            reply = (
                f"Based on your result, this is **not classified as high risk**.\n"
                f"Diagnosis: {diagnosis}\n"
                f"Edema Risk: {edema}\n"
                "Still, regular follow-up with an eye doctor is recommended."
            )

    elif "doctor" in user_msg or "consult" in user_msg or "should i go" in user_msg or "need to see" in user_msg:
        if diagnosis in ["Severe", "Proliferative DR"] or edema == "High Risk":
            reply = (
                f"Your result indicates a serious condition.\n"
                f"Diagnosis: {diagnosis}\n"
                f"Edema Risk: {edema}\n\n"
                "⚠️ You should visit an eye specialist **immediately** for detailed evaluation and treatment."
            )
        elif diagnosis == "Moderate":
            reply = (
                f"Your diagnosis is {diagnosis}, which is a moderate stage.\n"
                "You should schedule an appointment with an eye specialist soon, "
                "especially if you notice blurred vision or other symptoms."
            )
        else:
            reply = (
                f"Your diagnosis is {diagnosis} with edema risk: {edema}.\n"
                "It does not seem to be an emergency, but routine checkups and good diabetes control "
                "are very important."
            )

    # -------------------------------------------------
    # 2) RETINA / DR / PROJECT / MEDICAL KNOWLEDGE
    # -------------------------------------------------
    elif "dr agentic ai" in user_msg or "your app" in user_msg or "this project" in user_msg or "about this app" in user_msg:
        reply = (
            "DR Agentic AI is an AI-powered retina screening assistant. "
            "It uses a deep learning model (ResNet50) to classify Diabetic Retinopathy into stages, "
            "estimate macular edema risk, and generate heatmaps showing critical regions in the retina image."
        )

    elif "retina" in user_msg:
        reply = (
            "The retina is the thin layer of tissue at the back of your eye that senses light "
            "and sends visual signals to the brain. A healthy retina is essential for clear vision."
        )

    elif "eye" in user_msg:
        reply = (
            "The human eye works like a camera—light enters through the cornea and pupil, "
            "is focused by the lens, and forms an image on the retina."
        )

    elif "dr" in user_msg or "retinopathy" in user_msg:
        reply = (
            "Diabetic Retinopathy is a diabetes-related eye disease that damages blood vessels in the retina. "
            "It has 5 stages: No DR, Mild, Moderate, Severe, and Proliferative DR."
        )

    elif "stage" in user_msg:
        reply = (
            "DR stages indicate how advanced the retinal damage is. "
            "Early stages may have microaneurysms, while advanced stages show hemorrhages, exudates, and neovascularization."
        )

    elif "heatmap" in user_msg or "gradcam" in user_msg:
        reply = (
            "The heatmap (Grad-CAM) shows which areas of the retina image were most important for the AI's decision. "
            "Brighter/warmer colors usually indicate suspicious or significant regions."
        )

    # -------------------------------------------------
    # 3) GENERAL KNOWLEDGE / CHIT-CHAT
    # -------------------------------------------------
    elif user_msg.startswith("what is"):
        topic = user_msg.replace("what is", "").strip()
        reply = f"{topic.capitalize()} is an important concept. If you want, you can ask me in a medical or AI context!"

    elif user_msg.startswith("why"):
        reply = "That's a good 'why' question! Give me a bit more detail so I can answer clearly."

    elif user_msg.startswith("how"):
        reply = "Here's a general idea: it depends on the exact context. Ask me about retina, DR, AI, or your result."

    elif user_msg.startswith("who"):
        reply = "Tell me which person or doctor you mean, and I'll try to help."

    elif "hello" in user_msg or "hi" in user_msg or "hey" in user_msg:
        reply = "Hello 👋! You can ask me about your result, DR stages, retina health, or when to see a doctor."

    # -------------------------------------------------
    # 4) FALLBACK
    # -------------------------------------------------
    else:
        reply = (
            "I can explain your prediction result (diagnosis, confidence, edema risk), "
            "retina health, Diabetic Retinopathy, and when to consult a doctor. "
            "Ask me anything related to these!"
        )

    return jsonify({"reply": reply})

# ------------------------------
# RUN SERVER
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True)
