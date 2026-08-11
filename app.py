import os
import json
import uuid
from functools import wraps
import cv2
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.security import generate_password_hash, check_password_hash

import database
from inference import get_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "static", "outputs")

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-key-before-any-real-deployment")
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100MB upload limit

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}

# =====================================================
# Admin credentials — CHANGE THESE before showing this to anyone.
# Default login: admin / admin123
# =====================================================

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD_HASH = generate_password_hash(os.environ.get("ADMIN_PASSWORD", "admin123"))

database.init_db()

_engine = None


def get_loaded_engine():
    global _engine
    if _engine is None:
        _engine = get_engine()
    return _engine


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(view_func):
    """Requires a regular user to be logged in."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please log in to continue.")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)
    return wrapped


def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"):
            flash("Please log in to access the admin panel.")
            return redirect(url_for("admin_login"))
        return view_func(*args, **kwargs)
    return wrapped


# =====================================================
# Public routes
# =====================================================

@app.route("/")
def home():
    stats = database.get_summary_stats()
    return render_template("home.html", stats=stats)


# =====================================================
# User account routes
# =====================================================

SECURITY_QUESTIONS = [
    "What was the name of your first school?",
    "What is your mother's maiden name?",
    "What was the name of your first pet?",
    "What city were you born in?",
    "What is your favorite book?",
]


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if session.get("user_id"):
        return redirect(url_for("predict"))

    if request.method == "GET":
        return render_template("signup.html", security_questions=SECURITY_QUESTIONS)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    confirm = request.form.get("confirm_password", "")
    security_question = request.form.get("security_question", "")
    security_answer = request.form.get("security_answer", "").strip()

    if not username or not password:
        flash("Username and password are required.")
        return redirect(url_for("signup"))

    if len(password) < 6:
        flash("Password must be at least 6 characters.")
        return redirect(url_for("signup"))

    if password != confirm:
        flash("Passwords do not match.")
        return redirect(url_for("signup"))

    if security_question not in SECURITY_QUESTIONS or not security_answer:
        flash("Please select a security question and provide an answer — this is used to recover your password if you forget it.")
        return redirect(url_for("signup"))

    if database.get_user_by_username(username):
        flash("That username is already taken.")
        return redirect(url_for("signup"))

    # Security answers are normalized (lowercased, stripped) before hashing
    # so recovery isn't broken by capitalization differences later.
    answer_hash = generate_password_hash(security_answer.lower())
    database.create_user(username, generate_password_hash(password), security_question, answer_hash)
    flash("Account created. Please log in.")
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("predict"))

    if request.method == "GET":
        return render_template("login.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    user = database.get_user_by_username(username)

    if user and check_password_hash(user["password_hash"], password):
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        flash(f"Welcome back, {user['username']}.")
        next_url = request.args.get("next")
        return redirect(next_url or url_for("predict"))

    flash("Incorrect username or password.")
    return redirect(url_for("login"))


@app.route("/logout")
def logout():
    session.pop("user_id", None)
    session.pop("username", None)
    flash("Logged out.")
    return redirect(url_for("home"))


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    """Step 1: user enters their username, we look up their security question."""
    if request.method == "GET":
        return render_template("forgot_password.html")

    username = request.form.get("username", "").strip()
    user = database.get_user_by_username(username)

    if not user:
        # Deliberately vague message — do not reveal whether a username exists.
        flash("If that username exists, you'll be asked its security question next.")
        return redirect(url_for("forgot_password"))

    return render_template(
        "reset_password.html",
        username=username,
        security_question=user["security_question"]
    )


@app.route("/reset-password", methods=["POST"])
def reset_password():
    """Step 2: verify the security answer, then set a new password."""
    username = request.form.get("username", "").strip()
    answer = request.form.get("security_answer", "").strip()
    new_password = request.form.get("new_password", "")
    confirm = request.form.get("confirm_password", "")

    user = database.get_user_by_username(username)

    if not user:
        flash("Something went wrong. Please start again.")
        return redirect(url_for("forgot_password"))

    if not check_password_hash(user["security_answer_hash"], answer.lower()):
        flash("That answer doesn't match our records. Please try again.")
        return render_template(
            "reset_password.html",
            username=username,
            security_question=user["security_question"]
        )

    if len(new_password) < 6:
        flash("Password must be at least 6 characters.")
        return render_template(
            "reset_password.html",
            username=username,
            security_question=user["security_question"]
        )

    if new_password != confirm:
        flash("Passwords do not match.")
        return render_template(
            "reset_password.html",
            username=username,
            security_question=user["security_question"]
        )

    database.update_password(user["id"], generate_password_hash(new_password))
    flash("Password updated. Please log in with your new password.")
    return redirect(url_for("login"))


# =====================================================
# Prediction routes — require a logged-in user
# =====================================================

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    if "image" not in request.files:
        flash("No file selected.")
        return redirect(url_for("predict"))

    file = request.files["image"]

    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("predict"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a JPG, JPEG, PNG, or BMP image.")
        return redirect(url_for("predict"))

    ext = file.filename.rsplit(".", 1)[1].lower()
    unique_id = uuid.uuid4().hex[:12]
    saved_name = f"{unique_id}.{ext}"
    upload_path = os.path.join(UPLOAD_FOLDER, saved_name)
    file.save(upload_path)

    engine = get_loaded_engine()
    result = engine.predict(upload_path)

    output_name = f"{unique_id}_annotated.jpg"
    output_path = os.path.join(OUTPUT_FOLDER, output_name)
    cv2.imwrite(output_path, result["annotated_image"])

    regions_json = json.dumps(result["regions"])
    prediction_id = database.save_prediction(
        user_id=session["user_id"],
        original_filename=file.filename,
        uploaded_image_path=f"uploads/{saved_name}",
        annotated_image_path=f"outputs/{output_name}",
        result=result,
        regions_json=regions_json
    )

    return redirect(url_for("detail", prediction_id=prediction_id))


@app.route("/history")
@login_required
def history():
    predictions = database.get_predictions_for_user(session["user_id"])
    return render_template("history.html", predictions=predictions)


@app.route("/detail/<int:prediction_id>")
@login_required
def detail(prediction_id):
    prediction = database.get_prediction(prediction_id)
    if prediction is None:
        flash("Prediction not found.")
        return redirect(url_for("history"))

    # Only the owner (or an admin) can view a prediction's detail page
    if prediction["user_id"] != session["user_id"] and not session.get("is_admin"):
        flash("You do not have access to that record.")
        return redirect(url_for("history"))

    regions = json.loads(prediction["regions_json"])
    return render_template("detail.html", prediction=prediction, regions=regions)


# =====================================================
# Admin routes
# =====================================================

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "GET":
        return render_template("admin_login.html")

    username = request.form.get("username", "")
    password = request.form.get("password", "")

    if username == ADMIN_USERNAME and check_password_hash(ADMIN_PASSWORD_HASH, password):
        session["is_admin"] = True
        flash("Logged in.")
        return redirect(url_for("admin_panel"))

    flash("Incorrect username or password.")
    return redirect(url_for("admin_login"))


@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    flash("Logged out.")
    return redirect(url_for("home"))


@app.route("/admin")
@admin_required
def admin_panel():
    predictions = database.get_all_predictions()
    stats = database.get_summary_stats()
    return render_template("admin.html", predictions=predictions, stats=stats)


@app.route("/admin/delete/<int:prediction_id>", methods=["POST"])
@admin_required
def admin_delete(prediction_id):
    database.delete_prediction(prediction_id)
    flash("Prediction deleted.")
    return redirect(url_for("admin_panel"))


@app.errorhandler(413)
def file_too_large(e):
    flash("That image is too large (limit: 100MB). Please try a smaller photo or a lower resolution.")
    return redirect(url_for("predict"))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
