import base64
import csv
import io
import os
import uuid
from datetime import date, datetime

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, Response, flash, redirect, render_template, request, send_file, session, url_for
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

load_dotenv()
app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "change-this-before-production")
if os.getenv("DEMO_SQLITE", "false").lower() == "true":
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///smart_attendance.db"
else:
    app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL", "mysql+pymysql://root:password@localhost:3306/smart_attendance")
if app.config["SQLALCHEMY_DATABASE_URI"].startswith("mysql://"):
    app.config["SQLALCHEMY_DATABASE_URI"] = app.config["SQLALCHEMY_DATABASE_URI"].replace("mysql://", "mysql+pymysql://", 1)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
db = SQLAlchemy(app)

try:
    import mediapipe as mp
    MP_FACE = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
except Exception:
    MP_FACE = None

# Ultralytics YOLO is intentionally loaded only when a local model path is supplied.
# This avoids a surprise model download during a live classroom demo.
YOLO_MODEL = None
if os.getenv("YOLO_MODEL_PATH"):
    try:
        from ultralytics import YOLO
        YOLO_MODEL = YOLO(os.getenv("YOLO_MODEL_PATH"))
    except Exception:
        pass


@app.context_processor
def inject_current_user():
    return {"current_user": current_user()}


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="student")
    roll_no = db.Column(db.String(50), unique=True, nullable=True)
    branch = db.Column(db.String(80), default="AIML")
    face_encoding = db.Column(db.LargeBinary, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    marked_by_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    marked_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    method = db.Column(db.String(25), nullable=False)
    confidence = db.Column(db.Float, nullable=True)
    status = db.Column(db.String(20), default="Present")
    student = db.relationship("User", foreign_keys=[student_id])
    teacher = db.relationship("User", foreign_keys=[marked_by_id])


schema_ready = False


@app.before_request
def ensure_schema():
    """Lets a fresh hosted MySQL database initialise on its first safe request."""
    global schema_ready
    if not schema_ready:
        db.create_all()
        schema_ready = True


def current_user():
    return db.session.get(User, session.get("user_id")) if session.get("user_id") else None


def teacher_required():
    user = current_user()
    return user and user.role == "teacher"


def image_from_request():
    data = request.form.get("image_data", "")
    if data:
        raw = base64.b64decode(data.split(",")[-1])
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    else:
        file = request.files.get("photo")
        if not file or not file.filename:
            return None
        image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    return image


def analyse_face(image):
    """OpenCV face embedding. MediaPipe confirms a face; YOLO is optional deployment validation."""
    if image is None:
        return None, "No image received."
    # MediaPipe is used as a fast face-presence check before OpenCV recognition.
    if MP_FACE:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if not MP_FACE.process(rgb).detections:
            return None, "MediaPipe could not find a face. Use a clear front-facing photo."
    # Optional YOLO validation when yolov8n.pt (or a custom model) is placed locally.
    if YOLO_MODEL:
        results = YOLO_MODEL(image, verbose=False)
        if not any(int(box.cls[0]) == 0 for box in results[0].boxes):
            return None, "YOLO could not confirm a person in the image."
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) != 1:
        return None, "Show exactly one clear face to the camera."
    x, y, w, h = faces[0]
    face = cv2.resize(gray[y:y+h, x:x+w], (120, 120))
    # A normalized pixel descriptor is compact and dependable for a classroom demo.
    descriptor = cv2.normalize(face, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8).tobytes()
    return descriptor, None


def face_similarity(a, b):
    if not a or not b:
        return 0
    aa = np.frombuffer(a, dtype=np.uint8).astype(float)
    bb = np.frombuffer(b, dtype=np.uint8).astype(float)
    return max(0, 100 - (np.mean(np.abs(aa - bb)) / 255 * 100))


@app.route("/")
def home():
    return redirect(url_for("dashboard") if current_user() else url_for("login"))


@app.route("/health")
def health():
    """Deployment health check; does not expose personal data."""
    return {"status": "ok", "service": "LNCT Smart Attendence Portal"}


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(email=request.form["email"].strip().lower()).first()
        if user and check_password_hash(user.password_hash, request.form["password"]):
            session["user_id"] = user.id
            return redirect(url_for("dashboard"))
        flash("Incorrect email or password.", "danger")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        if User.query.filter_by(email=email).first():
            flash("This email is already registered.", "danger")
            return redirect(url_for("register"))
        role = request.form["role"]
        user = User(name=request.form["name"].strip(), email=email, role=role,
                    roll_no=request.form.get("roll_no") or None, branch=request.form.get("branch") or "AIML",
                    password_hash=generate_password_hash(request.form["password"]))
        db.session.add(user); db.session.commit()
        flash("Account created. Please sign in.", "success")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear(); return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    user = current_user()
    if not user: return redirect(url_for("login"))
    today = date.today()
    if user.role == "teacher":
        records = Attendance.query.filter(db.func.date(Attendance.marked_at) == today).all()
        return render_template("dashboard.html", user=user, present=len(records), students=User.query.filter_by(role="student").count(), records=records[-8:])
    records = Attendance.query.filter_by(student_id=user.id).order_by(Attendance.marked_at.desc()).all()
    return render_template("dashboard.html", user=user, present=sum(r.status == "Present" for r in records), students=0, records=records[:8])


@app.route("/students")
def students():
    if not teacher_required(): return redirect(url_for("dashboard"))
    return render_template("students.html", students=User.query.filter_by(role="student").order_by(User.name).all())


@app.route("/face/enroll/<int:student_id>", methods=["POST"])
def enroll_face(student_id):
    if not teacher_required(): return Response("Unauthorized", 403)
    student = db.session.get(User, student_id)
    face, error = analyse_face(image_from_request())
    if error: return {"ok": False, "message": error}, 400
    student.face_encoding = face; db.session.commit()
    return {"ok": True, "message": f"Face registered for {student.name}."}


@app.route("/attendance", methods=["GET", "POST"])
def attendance():
    if not teacher_required(): return redirect(url_for("dashboard"))
    if request.method == "POST":
        face, error = analyse_face(image_from_request())
        if error: return {"ok": False, "message": error}, 400
        candidates = [s for s in User.query.filter_by(role="student").all() if s.face_encoding]
        ranked = sorted(((face_similarity(face, s.face_encoding), s) for s in candidates), reverse=True, key=lambda x: x[0])
        if not ranked or ranked[0][0] < 72:
            return {"ok": False, "message": "Face not recognised. Register the student first."}, 404
        confidence, student = ranked[0]
        already = Attendance.query.filter_by(student_id=student.id).filter(db.func.date(Attendance.marked_at) == date.today()).first()
        if already: return {"ok": True, "message": f"{student.name} is already marked present today."}
        db.session.add(Attendance(student_id=student.id, marked_by_id=current_user().id, method="Webcam / Upload", confidence=round(confidence, 1)))
        db.session.commit()
        return {"ok": True, "message": f"Attendance marked: {student.name} ({confidence:.1f}% match)."}
    return render_template("attendance.html")


@app.route("/history")
def history():
    user = current_user()
    if not user: return redirect(url_for("login"))
    query = Attendance.query.order_by(Attendance.marked_at.desc())
    records = query.all() if user.role == "teacher" else query.filter_by(student_id=user.id).all()
    return render_template("history.html", records=records, user=user)


@app.route("/export")
def export():
    if not teacher_required(): return Response("Unauthorized", 403)
    stream = io.StringIO(); writer = csv.writer(stream)
    writer.writerow(["Student", "Roll Number", "Date & Time", "Method", "Confidence", "Status"])
    for r in Attendance.query.order_by(Attendance.marked_at.desc()).all():
        writer.writerow([r.student.name, r.student.roll_no, r.marked_at.strftime("%d-%m-%Y %H:%M"), r.method, r.confidence, r.status])
    return send_file(io.BytesIO(stream.getvalue().encode()), mimetype="text/csv", as_attachment=True, download_name="attendance.csv")


@app.cli.command("init-db")
def init_db():
    db.create_all()
    if not User.query.filter_by(email="teacher@lnct.ac.in").first():
        db.session.add(User(name="Demo Teacher", email="teacher@lnct.ac.in", role="teacher", branch="AIML", password_hash=generate_password_hash("Teacher@123")))
        db.session.commit()
    print("Database ready. Demo teacher: teacher@lnct.ac.in / Teacher@123")


if __name__ == "__main__":
    with app.app_context(): db.create_all()
    app.run(debug=True, host="0.0.0.0", port=5000)
