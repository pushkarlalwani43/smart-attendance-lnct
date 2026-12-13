# Smart Attendence Portal

Face-recognition attendance demo developed by **Pushkar Lalwani, Abhinay Kourav, Priyanshu Parihar and Ananya Gupta**, AIML, LNCT Bhopal.

## Features
- Teacher and student authentication
- MySQL-backed users and attendance records
- Webcam capture and image-upload attendance
- OpenCV face descriptor and recognition
- MediaPipe face validation and optional YOLO person detection integration
- Face enrollment, attendance history and CSV export

## Run locally
1. Install MySQL and create the database: `CREATE DATABASE smart_attendance;`
2. Copy `.env.example` to `.env` and put your MySQL password in `DATABASE_URL`.
3. Create a virtual environment, then run `pip install -r requirements.txt`.
4. Initialize tables and demo teacher: `flask --app app init-db`
5. Run: `flask --app app run --debug`
6. Visit `http://127.0.0.1:5000`.

For an immediate preview without MySQL, set `DEMO_SQLITE=true` in `.env`.

## Deployment
Deploy the repository to Render/Railway. Set `DATABASE_URL`, `SECRET_KEY`, and use a managed MySQL database. The included `Procfile` starts the app with Gunicorn.

### Make the live demo link
1. Push this folder to a new GitHub repository.
2. Create a MySQL database with Railway, Aiven, or another managed provider. Run [`database.sql`](database.sql) once, then copy its connection URL.
3. In Render, select **New → Blueprint**, choose the GitHub repository, and set `DATABASE_URL` to the MySQL URL. Render reads `render.yaml` and deploys the app.
4. Open the generated `https://...onrender.com` URL, then visit `/register` to create student accounts. Run the local `flask --app app init-db` once beforehand if you want the prebuilt demo teacher account, or register a teacher directly on the deployment.

For a no-database temporary demo, set `DEMO_SQLITE=true`. Do not use that option for a production deployment because Render's free filesystem is temporary.

## Tech stack
Flask, SQLAlchemy, MySQL, OpenCV, MediaPipe, YOLO (Ultralytics), HTML/CSS/JavaScript.

> **Cloud note:** The deployment uses OpenCV and MediaPipe. YOLO is deliberately optional in `app.py`: it activates when a local/custom model path is set with `YOLO_MODEL_PATH`. This keeps the live student demo small enough for an entry-level host, while preserving the YOLO integration point in the source code.
