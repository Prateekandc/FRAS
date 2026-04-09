# FRAS — Face Recognition Attendance System

A real-time, automated attendance system built with Flask, OpenCV, and the `face_recognition` library. It streams live video from a **Raspberry Pi Zero 2W** camera to a Python backend that performs on-the-fly face recognition, automatically marking students present in a **Google Sheets** spreadsheet.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 Live Stream Processing | Receives MJPEG stream from Raspberry Pi Zero 2W over the local network |
| 🧠 Real-Time Face Recognition | Asynchronous HOG-based face detection with multi-threaded inference |
| 📊 Google Sheets Integration | Auto-marks attendance (`P`/`A`) in a shared spreadsheet via the Sheets API |
| 🔐 Multi-Role Auth | Separate dashboards for Admin, Teacher, and Student |
| 📸 In-App Training | Admin can capture photos and train new face encodings without leaving the web UI |
| ✏️ Manual Override | Teachers and Admins can edit attendance records for any date |
| 📈 Student Portal | Each student can log in to view their own attendance percentage and history |

---

## 🏗️ System Architecture

```
Raspberry Pi Zero 2W
  └── Pi Camera → MJPEG HTTP Stream (port 5000)
                          │
                          ▼
              Windows / Linux Host (this repo)
                  └── Flask App (Main.py)
                        ├── CameraReader thread  ← grabs latest frame continuously
                        ├── ThreadPoolExecutor   ← runs HOG face detection
                        └── Google Sheets API    ← writes P/A to spreadsheet
```

---

## 📁 Project Structure

```
fras/
├── Main.py                  # Flask application — all routes & face recognition logic
├── train_fr.py              # Fast parallel face encoding manager (offline training tool)
├── data_fr/                 # Training image dataset (see Dataset Setup below)
│   ├── .gitkeep
│   └── <Student_Name>/      # One folder per student, populated locally — NOT committed
│       ├── photo_1.jpg
│       └── ...
├── encodings.pkl            # Serialised face encodings — generated locally, NOT committed
├── fras-XXXXXX-XXXX.json    # Google Service Account key — SECRET, NOT committed
├── requirements.txt
└── .gitignore
```

> **Why are some files missing from the repo?**
> `encodings.pkl` contains biometric data. `data_fr/*/` contains student photos. The service account JSON contains private credentials. All three are excluded to protect student privacy and system security.

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/fras.git
cd fras
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> `face_recognition` requires `dlib`. On Windows you may need to install CMake and a C++ build toolchain first, or install a pre-built `dlib` wheel.

### 3. Add your Google Service Account key

Place your downloaded service account JSON file in the project root and update `Main.py`:

```python
SERVICE_ACCOUNT_FILE = "your-service-account-file.json"
SPREADSHEET_ID      = "your-google-sheet-id"
```

Share your Google Sheet with the service account's email address (Editor access).

### 4. Configure the Raspberry Pi stream URL

In `Main.py`, set the IP address of your Raspberry Pi:

```python
PI_STREAM_URL = "http://<raspberry-pi-ip>:5000"
```

### 5. Populate the dataset

Create a subdirectory inside `data_fr/` for each student and add their photos:

```
data_fr/
├── Rahul_Sharma/
│   ├── photo_1.jpg
│   └── photo_2.jpg
└── Priya_Patel/
    └── photo_1.jpg
```

### 6. Generate face encodings

Run the training tool to create `encodings.pkl`:

```bash
python train_fr.py
```

Select option **2** (Add all people) and follow the prompts.

### 7. Set the target date

In `Main.py`, update the date that auto-detection will mark attendance for:

```python
TARGET_DATE = "06-Sep"   # Must match a column header in your Google Sheet
```

### 8. Run the server

```bash
python Main.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## 🔑 Default Credentials

> Change these before any production or shared deployment.

| Role | Username | Password |
|---|---|---|
| Admin | `admin` | `admin123` |
| Teacher | `Anjumam` | `123456` |
| Student | `<Student Name>` | `<Roll Number>` |

---

## 🖥️ Dashboard Overview

### Admin
- **Live Detection** — Watch the Pi camera feed with bounding boxes; attendance is written to Google Sheets automatically.
- **Train Student** — Capture photos via the Pi camera and encode a new student's face, all from the browser.
- **Add Student** — Register a new student (roll number + name) directly into the spreadsheet.
- **Edit Attendance** — Manually override attendance for any date.
- **Monitor Sheet** — Full read-only view of the attendance spreadsheet.

### Teacher
- View and manually edit attendance for any available date.

### Student
- View personal attendance history and overall percentage.

---

## 🧠 How Face Recognition Works

1. A background `CameraReader` thread continuously drains the MJPEG buffer from the Pi, ensuring the display frame is always the **latest** (eliminates streaming lag).
2. A `ThreadPoolExecutor` runs `face_recognition` (HOG model, 0.5× scale) asynchronously so the video never freezes during inference.
3. Recognised names are compared against the Google Sheet roster. On first detection, a `P` is written to the correct cell for `TARGET_DATE`.
4. A `marked_present_in_sheet` set prevents duplicate API calls for the same student in the same session.

---

## 🔒 Security Notes

- The `.gitignore` excludes all `*.json`, `*.pkl`, and `data_fr/` image files.
- Never commit your service account key or student photos to any repository (public or private).
- Rotate the service account key and update hardcoded credentials before sharing access with others.

---

## 🛠️ Tech Stack

- **Backend** — Python 3, Flask
- **Computer Vision** — OpenCV, `face_recognition` (dlib HOG)
- **Hardware** — Raspberry Pi Zero 2W + Pi Camera Module
- **Cloud** — Google Sheets API v4 (via service account)
- **Frontend** — Tailwind CSS, Jinja2 templates (inline)

---

## 📜 License

This project is shared for portfolio and academic review purposes. Not licensed for redistribution or commercial use.
