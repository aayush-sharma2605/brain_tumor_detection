"""
Phase 8: Flask Web Application
Serves the Brain Tumor Classification web interface.
"""
import os
import uuid
import traceback
from flask import Flask, render_template, request, jsonify, url_for

import predict as pred_module
from gradcam import save_gradcam_images

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)

BASE_DIR    = os.path.dirname(__file__)
UPLOAD_DIR  = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

os.makedirs(UPLOAD_DIR, exist_ok=True)

# Preload the model at startup so the first request isn't slow
try:
    _MODEL = pred_module.load_model()
    print("[app] Model loaded successfully.")
except FileNotFoundError as e:
    _MODEL = None
    print(f"[app] Error loading model: {e}")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename):
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXT


def url_for_static(path):
    """Return a URL path relative to /static/"""
    return "/" + path.replace("\\", "/").split("static/", 1)[-1]


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", model_ready=(_MODEL is not None))


@app.route("/predict", methods=["POST"])
def predict():
    # ── Validate input ──────────────────────────────────────────────────────
    if "mri_image" not in request.files:
        return render_template("index.html",
                               error="No file uploaded. Please select an MRI image.",
                               model_ready=(_MODEL is not None))

    file = request.files["mri_image"]

    if file.filename == "":
        return render_template("index.html",
                               error="No file selected.",
                               model_ready=(_MODEL is not None))

    if not allowed_file(file.filename):
        return render_template("index.html",
                               error="Invalid file type. Please upload a JPG, PNG, or BMP image.",
                               model_ready=(_MODEL is not None))

    if _MODEL is None:
        return render_template("index.html",
                               error="Model not loaded. Please run train.py first.",
                               model_ready=False)

    # ── Save uploaded file ──────────────────────────────────────────────────
    session_id = uuid.uuid4().hex[:8]
    _, ext     = os.path.splitext(file.filename.lower())
    img_path   = os.path.join(UPLOAD_DIR, f"{session_id}{ext}")
    file.save(img_path)

    try:
        # ── Run prediction ──────────────────────────────────────────────────
        class_name, confidence, all_probs, class_color = pred_module.predict(_MODEL, img_path)

        # ── Generate Grad-CAM ───────────────────────────────────────────────
        gradcam_save_dir = os.path.join(UPLOAD_DIR)
        gradcam_paths, _, _ = save_gradcam_images(
            img_path, _MODEL,
            save_dir=gradcam_save_dir,
            prefix=session_id
        )

        # Convert disk paths → web-accessible URLs
        def to_url(abs_path):
            rel = os.path.relpath(abs_path, BASE_DIR)
            return "/" + rel.replace("\\", "/")

        result = {
            "class_name":   class_name,
            "confidence":   round(confidence * 100, 2),
            "class_color":  class_color,
            "all_probs":    {k: round(v * 100, 2) for k, v in all_probs.items()},
            "img_url":      to_url(img_path),
            "original_url": to_url(gradcam_paths["original"]),
            "heatmap_url":  to_url(gradcam_paths["heatmap"]),
            "overlay_url":  to_url(gradcam_paths["overlay"]),
        }

        return render_template("result.html", **result)

    except Exception as e:
        traceback.print_exc()
        # Clean up uploaded file on error
        if os.path.exists(img_path):
            os.remove(img_path)
        return render_template("index.html",
                               error=f"Prediction failed: {str(e)}",
                               model_ready=True)


@app.route("/health")
def health():
    return jsonify({
        "status":      "ok",
        "model_ready": _MODEL is not None,
    })


def parse_report_metrics(report_text):
    """Parse accuracy, macro F1, and per-class metrics from sklearn classification report."""
    import re
    metrics = {
        "accuracy":   None,
        "macro_f1":   None,
        "macro_prec": None,
        "macro_rec":  None,
        "classes":    [],
    }
    if not report_text:
        return metrics

    # Per-class rows: "Glioma   0.xx  0.xx  0.xx  400"
    class_pattern = re.compile(
        r"^\s*(Glioma|Meningioma|No Tumor|Pituitary)\s+"
        r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", re.MULTILINE
    )
    for m in class_pattern.finditer(report_text):
        metrics["classes"].append({
            "name":      m.group(1),
            "precision": float(m.group(2)),
            "recall":    float(m.group(3)),
            "f1":        float(m.group(4)),
            "support":   int(m.group(5)),
        })

    # Accuracy row: "   accuracy   0.xx  1600"
    acc_m = re.search(r"accuracy\s+([\d.]+)\s+(\d+)", report_text)
    if acc_m:
        metrics["accuracy"] = float(acc_m.group(1))

    # Macro avg row
    macro_m = re.search(
        r"macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", report_text
    )
    if macro_m:
        metrics["macro_prec"] = float(macro_m.group(1))
        metrics["macro_rec"]  = float(macro_m.group(2))
        metrics["macro_f1"]   = float(macro_m.group(3))

    return metrics


@app.route("/dashboard")
def dashboard():
    import os
    static = os.path.join(BASE_DIR, "static")

    def exists(fname):
        return os.path.exists(os.path.join(static, fname))

    report_text = ""
    report_path = os.path.join(static, "EfficientNetB0_report.txt")
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            report_text = f.read()

    metrics = parse_report_metrics(report_text)

    return render_template(
        "dashboard.html",
        report_text=report_text,
        metrics=metrics,
        # Original charts
        history_exists=exists("EfficientNetB0_history.png"),
        cm_exists=exists("EfficientNetB0_confusion_matrix.png"),
        exploration_exists=exists("exploration_report.png"),
        # New dashboard charts
        roc_exists=exists("dashboard_roc_curve.png"),
        gradcam_grid_exists=exists("dashboard_gradcam_grid.png"),
        confidence_exists=exists("dashboard_confidence_chart.png"),
        gallery_exists=exists("dashboard_prediction_gallery.png"),
        pr_exists=exists("dashboard_pr_curves.png"),
        feature_maps_exists=exists("dashboard_feature_maps.png"),
        architecture_exists=exists("dashboard_architecture.png"),
        accuracy_cmp_exists=exists("dashboard_accuracy_comparison.png"),
    )


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # use_reloader=False  → prevents Werkzeug from killing the process mid-request
    #   (TF inference takes 5-20s; the reloader kills it when it detects file changes)
    # threaded=False      → avoids TensorFlow threading issues on Windows
    app.run(debug=True, host="0.0.0.0", port=5000,
            use_reloader=False, threaded=False)
