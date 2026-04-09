import string
import json
import os
from flask import Flask, request, redirect, url_for, session, render_template_string, Response, jsonify
from googleapiclient.discovery import build
from google.oauth2 import service_account
import cv2
import face_recognition
import pickle
import numpy as np
from pathlib import Path
from datetime import datetime
import threading
import time
import concurrent.futures


TARGET_DATE = "06-Sep" 
marked_present_in_sheet = set()  # Prevents spamming the Google Sheets API
# --- Configuration ---
SERVICE_ACCOUNT_FILE = "fras-450600-ecbee6202c6f.json"
SCOPES = ['https://www.googleapis.com/auth/spreadsheets']
SPREADSHEET_ID = '1It3FX5VhAkIyy0Qz11TYsCGSH_vLtaD6PdE153e-kDg'

# Face Recognition Config
ENCODINGS_FILE = "encodings.pkl"
DATASET_DIR = "data_fr"
PI_STREAM_URL = "http://10.93.54.169:5000"

# Credentials
TEACHER_USERNAME = 'Anjumam'
TEACHER_PASSWORD = '123456'
ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = 'admin123'

# --- API Initialization ---
try:
    credentials = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE, scopes=SCOPES
    )
    sheet_service = build('sheets', 'v4', credentials=credentials).spreadsheets()
    print("✅ Google Sheets API initialized successfully.")
except Exception as e:
    print(f"❌ Error initializing Google Sheets API: {e}")
    sheet_service = None

app = Flask(__name__)
app.secret_key = 'your_very_secure_secret_key_12345'

# Global variables for face recognition
known_face_encodings = []
known_face_names = []
detected_students = {}  # Store detected students with timestamps

# Load face encodings
def load_encodings():
    global known_face_encodings, known_face_names
    try:
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.load(f)
        
        known_face_encodings = []
        known_face_names = []
        
        for name, encoding in data.items():
            arr = np.array(encoding)
            if arr.ndim == 1 and len(arr) == 128:
                known_face_encodings.append(arr)
                known_face_names.append(name)
        
        print(f"✅ Loaded {len(known_face_names)} face encodings")
        return True
    except Exception as e:
        print(f"❌ Error loading encodings: {e}")
        return False

# Initialize encodings on startup
load_encodings()

# --- Utility Functions ---
def get_sheet_data(range_name):
    if not sheet_service:
        return []
    try:
        result = sheet_service.values().get(spreadsheetId=SPREADSHEET_ID, range=range_name).execute()
        return result.get('values', [])
    except Exception as e:
        print(f"Error fetching sheet data for range {range_name}: {e}")
        return []

def get_students_data():
    data = get_sheet_data("B10:C59")
    return [(row[0].strip(), row[1].strip()) for row in data if len(row) >= 2 and row[0].strip() and row[1].strip()]

def get_date_column_letter(date_input):
    dates_row = get_sheet_data("G9:L9")
    if not dates_row:
        return None
    dates = [d.strip() for d in dates_row[0] if d.strip()]
    date_input_clean = date_input.strip()
    if date_input_clean in dates:
        col_index = dates.index(date_input_clean) + 6
        return string.ascii_uppercase[col_index]
    return None

def update_sheet_cell(cell, value):
    if not sheet_service:
        return False
    try:
        sheet_service.values().update(
            spreadsheetId=SPREADSHEET_ID,
            range=cell,
            valueInputOption="RAW",
            body={"values": [[value]]}
        ).execute()
        return True
    except Exception as e:
        print(f"Error updating cell {cell}: {e}")
        return False

def append_student_to_sheet(roll_number, student_name):
    """Appends a new student to the next available row"""
    try:
        students = get_students_data()
        next_row = len(students) + 10
        
        update_sheet_cell(f"B{next_row}", roll_number)
        update_sheet_cell(f"C{next_row}", student_name)
        return True
    except Exception as e:
        print(f"Error adding student: {e}")
        return False

# --- HTML Templates (Enhanced Modern Design) ---
BASE_LAYOUT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ title }} | FRAS</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        * {
            font-family: 'Inter', sans-serif;
        }
        
        body {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        
        .glass-card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 24px;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);
        }
        
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            transition: all 0.3s ease;
        }
        
        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }
        
        .nav-link {
            transition: all 0.2s ease;
        }
        
        .nav-link:hover {
            background: rgba(102, 126, 234, 0.1);
        }
    </style>
</head>
<body>
    <div class="min-h-screen py-8 px-4">
        <div class="max-w-7xl mx-auto">
            {{ content }}
        </div>
        
        {% if session.get('logged_in') %}
        <div class="fixed bottom-8 right-8">
            <a href="{{ logout_url }}" class="bg-white text-gray-700 px-6 py-3 rounded-full shadow-lg hover:shadow-xl transition-all font-medium">
                Logout →
            </a>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

def render_html(title, content):
    logout_url_value = url_for('logout')
    html = BASE_LAYOUT.replace("{{ title }}", title)
    html = html.replace("{{ content }}", content)
    html = html.replace("{{ logout_url }}", logout_url_value)
    html = html.replace("{% if session.get('logged_in') %}", "")
    html = html.replace("{% endif %}", "")
    return html
class VideoStream:
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src)
        self.grabbed, self.frame = self.stream.read()
        self.stopped = False
        # Create a thread to constantly read the stream
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True

    def start(self):
        self.thread.start()
        return self

    def update(self):
        # This thread runs in the background and keeps self.frame completely up-to-date
        while not self.stopped:
            if not self.grabbed:
                self.stop()
            else:
                self.grabbed, self.frame = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()
# --- Routes ---
@app.route('/', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session.update({'logged_in': True, 'username': username, 'user_type': 'admin'})
            return redirect(url_for('admin_dashboard'))
        elif username == TEACHER_USERNAME and password == TEACHER_PASSWORD:
            session.update({'logged_in': True, 'username': username, 'user_type': 'teacher'})
            return redirect(url_for('teacher_dashboard'))
        else:
            students_data = get_students_data()
            try:
                student_names = [name for roll, name in students_data]
                student_index = student_names.index(username)
                roll_number, student_name = students_data[student_index]
                
                if password == roll_number:
                    session.update({
                        'logged_in': True,
                        'username': student_name,
                        'user_type': 'student',
                        'row_index': student_index + 10
                    })
                    return redirect(url_for('student_dashboard'))
                else:
                    error = "Invalid credentials"
            except ValueError:
                error = "Student not found"
            except Exception:
                error = "An error occurred"

    content = f"""
    <div class="flex items-center justify-center min-h-[80vh]">
        <div class="glass-card p-12 w-full max-w-md">
            <div class="text-center mb-8">
                <div class="w-20 h-20 bg-gradient-to-r from-purple-500 to-indigo-600 rounded-2xl flex items-center justify-center mx-auto mb-6">
                    <span class="text-4xl">🎓</span>
                </div>
                <h1 class="text-4xl font-bold text-gray-800 mb-2">FRAS</h1>
                <p class="text-gray-600">Face Recognition Attendance System</p>
            </div>
            
            {'<div class="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-xl mb-6">' + error + '</div>' if error else ''}
            
            <form method="POST" action="/" class="space-y-6">
                <div>
                    <label class="block text-sm font-medium text-gray-700 mb-2">Username</label>
                    <input type="text" name="username" required 
                           class="w-full px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500 focus:border-transparent">
                </div>
                
                <div>
                    <label class="block text-sm font-medium text-gray-700 mb-2">Password</label>
                    <input type="password" name="password" required 
                           class="w-full px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500 focus:border-transparent">
                </div>
                
                <button type="submit" class="btn-primary w-full text-white font-semibold py-4 rounded-xl">
                    Login
                </button>
            </form>
        </div>
    </div>
    """
    return render_html("Login", content)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/student')
def student_dashboard():
    if session.get('user_type') != 'student':
        return redirect(url_for('login'))

    student_name = session['username']
    row = session['row_index']
    
    header = get_sheet_data("G9:L9")
    attendance_data = get_sheet_data(f"G{row}:L{row}")
    
    dates = [d.strip() for d in header[0] if d.strip()] if header and header[0] else []
    attendance = [d.strip() for d in attendance_data[0] if d.strip()] if attendance_data and attendance_data[0] else ['N/A'] * len(dates)
    attendance += ['N/A'] * (len(dates) - len(attendance))
    
    attendance_records = list(zip(dates, attendance))
    
    present_count = sum(1 for _, status in attendance_records if status == 'P')
    total_count = len([d for d in dates if d])
    percentage = (present_count / total_count * 100) if total_count > 0 else 0

    rows_html = ""
    for date, status in attendance_records:
        if status == 'P':
            badge_class = "bg-green-100 text-green-700"
            icon = "✓"
        elif status == 'A':
            badge_class = "bg-red-100 text-red-700"
            icon = "✗"
        else:
            badge_class = "bg-gray-100 text-gray-700"
            icon = "—"
            
        rows_html += f"""
        <tr class="border-b border-gray-100 hover:bg-gray-50">
            <td class="px-6 py-4 text-gray-700">{date}</td>
            <td class="px-6 py-4">
                <span class="{badge_class} px-4 py-2 rounded-lg font-medium inline-flex items-center">
                    <span class="mr-2">{icon}</span> {status}
                </span>
            </td>
        </tr>
        """

    content = f"""
    <div class="glass-card p-8">
        <div class="mb-8">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">Welcome back, {student_name}!</h1>
            <p class="text-gray-600">Embedded System Course</p>
        </div>
        
        <div class="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
            <div class="bg-gradient-to-br from-blue-50 to-blue-100 p-6 rounded-2xl">
                <p class="text-blue-600 text-sm font-medium mb-1">Total Classes</p>
                <p class="text-4xl font-bold text-blue-700">{total_count}</p>
            </div>
            <div class="bg-gradient-to-br from-green-50 to-green-100 p-6 rounded-2xl">
                <p class="text-green-600 text-sm font-medium mb-1">Present</p>
                <p class="text-4xl font-bold text-green-700">{present_count}</p>
            </div>
            <div class="bg-gradient-to-br from-purple-50 to-purple-100 p-6 rounded-2xl">
                <p class="text-purple-600 text-sm font-medium mb-1">Attendance</p>
                <p class="text-4xl font-bold text-purple-700">{percentage:.1f}%</p>
            </div>
        </div>
        
        <div class="bg-white rounded-2xl border border-gray-200 overflow-hidden">
            <table class="w-full">
                <thead class="bg-gray-50">
                    <tr>
                        <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Date</th>
                        <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Status</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
    </div>
    """
    return render_html("Student Dashboard", content)

@app.route('/teacher', methods=['GET', 'POST'])
def teacher_dashboard():
    if session.get('user_type') != 'teacher':
        return redirect(url_for('login'))

    message = ""
    message_type = "success"
    students_data = get_students_data()
    
    dates_header = get_sheet_data("G9:L9")
    available_dates = [d.strip() for d in dates_header[0] if d.strip()] if dates_header and dates_header[0] else []

    display_date = request.form.get('date_select') or (available_dates[-1] if available_dates else None)
    attendance_info = []

    if request.method == 'POST':
        if 'update_attendance' in request.form:
            date_to_update = request.form.get('date_update')
            column = get_date_column_letter(date_to_update)
            
            if column:
                success_count = 0
                for i, (roll, name) in enumerate(students_data):
                    attendance_status = request.form.get(f'status_{i}')
                    if attendance_status in ['P', 'A']:
                        row_index = i + 10
                        cell = f"{column}{row_index}"
                        if update_sheet_cell(cell, attendance_status):
                            success_count += 1
                
                message = f"Successfully updated attendance for {success_count} students"
                display_date = date_to_update
            else:
                message = "Date not found"
                message_type = "error"

    if display_date:
        column = get_date_column_letter(display_date)
        if column:
            attendance_values = get_sheet_data(f"{column}10:{column}{9 + len(students_data)}")
            for i, (roll, name) in enumerate(students_data):
                status = attendance_values[i][0].strip() if i < len(attendance_values) and attendance_values[i] and attendance_values[i][0].strip() else 'A'
                attendance_info.append({'name': name, 'roll': roll, 'status': status})

    date_options = "".join(f'<option value="{date}" {"selected" if date == display_date else ""}>{date}</option>' for date in available_dates)

    rows_html = ""
    for i, info in enumerate(attendance_info):
        is_present = info['status'] == 'P'
        rows_html += f"""
        <tr class="border-b border-gray-100">
            <td class="px-6 py-4 text-gray-700">{info['roll']}</td>
            <td class="px-6 py-4 text-gray-700">{info['name']}</td>
            <td class="px-6 py-4">
                <div class="flex space-x-4">
                    <label class="flex items-center cursor-pointer">
                        <input type="radio" name="status_{i}" value="P" {"checked" if is_present else ""} 
                               class="w-4 h-4 text-green-600">
                        <span class="ml-2 text-gray-700">Present</span>
                    </label>
                    <label class="flex items-center cursor-pointer">
                        <input type="radio" name="status_{i}" value="A" {"checked" if not is_present else ""} 
                               class="w-4 h-4 text-red-600">
                        <span class="ml-2 text-gray-700">Absent</span>
                    </label>
                </div>
            </td>
        </tr>
        """
    
    message_html = ""
    if message:
        bg_color = "bg-green-50 border-green-200 text-green-700" if message_type == "success" else "bg-red-50 border-red-200 text-red-700"
        message_html = f'<div class="{bg_color} border px-6 py-4 rounded-xl mb-6">{message}</div>'

    content = f"""
    <div class="glass-card p-8">
        <div class="mb-8">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">Teacher Dashboard</h1>
            <p class="text-gray-600">Manage Attendance - Embedded System</p>
        </div>

        {message_html}

        <form method="POST" class="mb-8">
            <div class="bg-gray-50 p-6 rounded-2xl">
                <label class="block text-gray-700 font-medium mb-3">Select Date</label>
                <div class="flex space-x-4">
                    <select name="date_select" class="flex-1 px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500">
                        {date_options}
                    </select>
                    <button type="submit" class="btn-primary text-white px-8 py-3 rounded-xl font-medium">
                        View
                    </button>
                </div>
            </div>
        </form>

        <form method="POST">
            <input type="hidden" name="date_update" value="{display_date or ''}">
            <input type="hidden" name="update_attendance" value="1">
            
            <div class="bg-white rounded-2xl border border-gray-200 overflow-hidden mb-6 max-h-96 overflow-y-auto">
                <table class="w-full">
                    <thead class="bg-gray-50 sticky top-0">
                        <tr>
                            <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Roll No</th>
                            <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Name</th>
                            <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Attendance</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_html}
                    </tbody>
                </table>
            </div>

            <button type="submit" class="btn-primary w-full text-white font-semibold py-4 rounded-xl" {"disabled" if not display_date else ""}>
                Save Attendance for {display_date or 'Selected Date'}
            </button>
        </form>
    </div>
    """
    return render_html("Teacher Dashboard", content)

@app.route('/admin')
def admin_dashboard():
    if session.get('user_type') != 'admin':
        return redirect(url_for('login'))

    content = f"""
    <div class="glass-card p-8">
        <div class="mb-8">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">Admin Control Panel</h1>
            <p class="text-gray-600">System Management & Configuration</p>
        </div>
        
        <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            <a href="{url_for('admin_camera_feed')}" class="nav-link bg-gradient-to-br from-purple-50 to-purple-100 p-6 rounded-2xl hover:shadow-lg transition-all">
                <div class="text-4xl mb-4">📹</div>
                <h3 class="text-xl font-bold text-gray-800 mb-2">Live Detection</h3>
                <p class="text-gray-600 text-sm">Real-time face recognition</p>
            </a>
            
            <a href="{url_for('admin_train_student')}" class="nav-link bg-gradient-to-br from-blue-50 to-blue-100 p-6 rounded-2xl hover:shadow-lg transition-all">
                <div class="text-4xl mb-4">🎓</div>
                <h3 class="text-xl font-bold text-gray-800 mb-2">Train Student</h3>
                <p class="text-gray-600 text-sm">Capture & train new faces</p>
            </a>
            
            <a href="{url_for('admin_add_student')}" class="nav-link bg-gradient-to-br from-green-50 to-green-100 p-6 rounded-2xl hover:shadow-lg transition-all">
                <div class="text-4xl mb-4">➕</div>
                <h3 class="text-xl font-bold text-gray-800 mb-2">Add Student</h3>
                <p class="text-gray-600 text-sm">Register to system</p>
            </a>
            
            <a href="{url_for('admin_edit_attendance')}" class="nav-link bg-gradient-to-br from-yellow-50 to-yellow-100 p-6 rounded-2xl hover:shadow-lg transition-all">
                <div class="text-4xl mb-4">✏️</div>
                <h3 class="text-xl font-bold text-gray-800 mb-2">Edit Attendance</h3>
                <p class="text-gray-600 text-sm">Modify records</p>
            </a>
            
            <a href="{url_for('admin_monitor')}" class="nav-link bg-gradient-to-br from-pink-50 to-pink-100 p-6 rounded-2xl hover:shadow-lg transition-all">
                <div class="text-4xl mb-4">📊</div>
                <h3 class="text-xl font-bold text-gray-800 mb-2">Monitor Sheet</h3>
                <p class="text-gray-600 text-sm">View all data</p>
            </a>
        </div>
    </div>
    """
    return render_html("Admin Dashboard", content)

# NEW: Train Student Interface
@app.route('/admin/train-student', methods=['GET', 'POST'])
def admin_train_student():
    if session.get('user_type') != 'admin':
        return redirect(url_for('login'))
    
    message = ""
    message_type = ""
    
    if request.method == 'POST':
        action = request.form.get('action')
        
        if action == 'start_capture':
            student_name = request.form.get('student_name', '').strip()
            num_photos = int(request.form.get('num_photos', 10))
            
            if student_name:
                # Create directory for student
                student_dir = Path(DATASET_DIR) / student_name
                student_dir.mkdir(parents=True, exist_ok=True)
                
                session['training_student'] = student_name
                session['training_photos_needed'] = num_photos
                session['training_photos_captured'] = 0
                
                message = f"Ready to capture {num_photos} photos for {student_name}"
                message_type = "success"
    
    training_active = 'training_student' in session
    student_name = session.get('training_student', '')
    photos_needed = session.get('training_photos_needed', 0)
    photos_captured = session.get('training_photos_captured', 0)
    
    content = f"""
    <div class="glass-card p-8">
        <div class="mb-8">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">Train Student</h1>
            <p class="text-gray-600">Capture photos and train face encodings</p>
        </div>
        
        <a href="{url_for('admin_dashboard')}" class="inline-block mb-6 text-purple-600 hover:text-purple-700 font-medium">
            ← Back to Dashboard
        </a>
        
        {'<div class="bg-green-50 border border-green-200 text-green-700 px-6 py-4 rounded-xl mb-6">' + message + '</div>' if message and message_type == "success" else ''}
        {'<div class="bg-red-50 border border-red-200 text-red-700 px-6 py-4 rounded-xl mb-6">' + message + '</div>' if message and message_type == "error" else ''}
        
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
            <!-- Camera Feed -->
            <div>
                <div class="bg-gray-900 rounded-2xl overflow-hidden aspect-video mb-4">
                    <img src="{url_for('training_camera_feed')}" class="w-full h-full object-cover" id="trainingFeed">
                </div>
                
                {f'''
                <div class="bg-blue-50 border border-blue-200 p-4 rounded-xl mb-4">
                    <div class="flex justify-between items-center mb-2">
                        <span class="text-blue-700 font-medium">Training: {student_name}</span>
                        <span class="text-blue-600">{photos_captured}/{photos_needed}</span>
                    </div>
                    <div class="w-full bg-blue-200 rounded-full h-2">
                        <div class="bg-blue-600 h-2 rounded-full" style="width: {(photos_captured/photos_needed)*100 if photos_needed > 0 else 0}%"></div>
                    </div>
                </div>
                ''' if training_active else ''}
                
                <div class="flex space-x-4">
                    <button onclick="capturePhoto()" class="btn-primary flex-1 text-white py-3 rounded-xl font-medium" {'disabled' if not training_active else ''}>
                        📸 Capture Photo
                    </button>
                    <button onclick="finishTraining()" class="bg-green-600 hover:bg-green-700 flex-1 text-white py-3 rounded-xl font-medium" {'disabled' if not training_active else ''}>
                        ✓ Finish Training
                    </button>
                </div>
            </div>
            
            <!-- Setup Form -->
            <div>
                <div class="bg-gray-50 p-6 rounded-2xl">
                    <h3 class="text-lg font-bold text-gray-800 mb-4">Training Setup</h3>
                    
                    <form method="POST" class="space-y-4">
                        <input type="hidden" name="action" value="start_capture">
                        
                        <div>
                            <label class="block text-gray-700 font-medium mb-2">Student Name</label>
                            <input type="text" name="student_name" required 
                                   class="w-full px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500"
                                   placeholder="Enter student name">
                        </div>
                        
                        <div>
                            <label class="block text-gray-700 font-medium mb-2">Number of Photos</label>
                            <select name="num_photos" class="w-full px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500">
                                <option value="10">10 photos</option>
                                <option value="15">15 photos</option>
                                <option value="20">20 photos</option>
                                <option value="100">100 photos</option>
                            </select>
                        </div>
                        
                        <button type="submit" class="btn-primary w-full text-white py-3 rounded-xl font-medium">
                            Start Capture Session
                        </button>
                    </form>
                </div>
                
                <div class="mt-6 bg-yellow-50 border border-yellow-200 p-4 rounded-xl">
                    <p class="text-yellow-800 text-sm font-medium mb-2">Instructions:</p>
                    <ul class="text-yellow-700 text-sm space-y-1 list-disc list-inside">
                        <li>Position student in front of Pi camera</li>
                        <li>Ensure good lighting</li>
                        <li>Capture from different angles</li>
                        <li>Click "Finish Training" when done</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>
    
    <script>
    function capturePhoto() {{
        fetch('/api/capture-training-photo', {{
            method: 'POST'
        }})
        .then(response => response.json())
        .then(data => {{
            if (data.success) {{
                location.reload();
            }} else {{
                alert('Failed to capture photo: ' + data.error);
            }}
        }});
    }}
    
    function finishTraining() {{
        if (confirm('Finish training and encode faces?')) {{
            fetch('/api/finish-training', {{
                method: 'POST'
            }})
            .then(response => response.json())
            .then(data => {{
                if (data.success) {{
                    alert('Training completed successfully!');
                    location.href = '/admin';
                }} else {{
                    alert('Training failed: ' + data.error);
                }}
            }});
        }}
    }}
    </script>
    """
    return render_html("Train Student", content)

# NEW: Training Camera Feed
@app.route('/training_feed')
def training_camera_feed():
    """Video stream for training"""
    def generate():
        cap = cv2.VideoCapture(PI_STREAM_URL)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Show frame with guidelines
            height, width = frame.shape[:2]
            cv2.rectangle(frame, (int(width*0.2), int(height*0.1)), 
                         (int(width*0.8), int(height*0.9)), (0, 255, 0), 2)
            cv2.putText(frame, "Position face in box", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        
        cap.release()
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

# API endpoint to capture training photo
@app.route('/api/capture-training-photo', methods=['POST'])
def capture_training_photo():
    if session.get('user_type') != 'admin':
        return jsonify({'success': False, 'error': 'Unauthorized'})
    
    student_name = session.get('training_student')
    if not student_name:
        return jsonify({'success': False, 'error': 'No training session active'})
    
    try:
        # Capture from Pi camera
        cap = cv2.VideoCapture(PI_STREAM_URL)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return jsonify({'success': False, 'error': 'Failed to capture frame'})
        
        # Save photo
        student_dir = Path(DATASET_DIR) / student_name
        photo_num = session.get('training_photos_captured', 0) + 1
        photo_path = student_dir / f"photo_{photo_num}.jpg"
        
        cv2.imwrite(str(photo_path), frame)
        
        # Update session
        session['training_photos_captured'] = photo_num
        
        return jsonify({'success': True, 'photo_num': photo_num})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# API endpoint to finish training and encode faces
@app.route('/api/finish-training', methods=['POST'])
def finish_training():
    if session.get('user_type') != 'admin':
        return jsonify({'success': False, 'error': 'Unauthorized'})
    
    student_name = session.get('training_student')
    if not student_name:
        return jsonify({'success': False, 'error': 'No training session active'})
    
    try:
        # Run encoding on captured photos
        student_dir = Path(DATASET_DIR) / student_name
        image_files = list(student_dir.glob("*.jpg"))
        
        if not image_files:
            return jsonify({'success': False, 'error': 'No photos found'})
        
        # Load existing encodings
        encodings = {}
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, 'rb') as f:
                encodings = pickle.load(f)
        
        # Process images and create encodings
        successful_encodings = []
        for img_path in image_files:
            image = face_recognition.load_image_file(str(img_path))
            face_encodings = face_recognition.face_encodings(image)
            
            if face_encodings:
                successful_encodings.append(face_encodings[0])
        
        if successful_encodings:
            # Save first encoding (or average multiple)
            encodings[student_name] = successful_encodings[0]
            
            # Save updated encodings
            with open(ENCODINGS_FILE, 'wb') as f:
                pickle.dump(encodings, f)
            
            # Reload encodings in memory
            load_encodings()
            
            # Clear training session
            session.pop('training_student', None)
            session.pop('training_photos_needed', None)
            session.pop('training_photos_captured', None)
            
            return jsonify({'success': True, 'encodings_count': len(successful_encodings)})
        else:
            return jsonify({'success': False, 'error': 'No faces detected in photos'})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# Enhanced Camera Feed with Live Detection
@app.route('/admin/camera-feed')
def admin_camera_feed():
    if session.get('user_type') != 'admin':
        return redirect(url_for('login'))
    
    content = f"""
    <div class="glass-card p-8">
        <div class="mb-8">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">Live Face Detection</h1>
            <p class="text-gray-600">Real-time attendance monitoring from Raspberry Pi</p>
        </div>
        
        <a href="{url_for('admin_dashboard')}" class="inline-block mb-6 text-purple-600 hover:text-purple-700 font-medium">
            ← Back to Dashboard
        </a>
        
        <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <!-- Camera Feed -->
            <div class="lg:col-span-2">
                <div class="bg-gray-900 rounded-2xl overflow-hidden">
                    <img src="{url_for('video_feed')}" class="w-full h-auto" id="cameraFeed">
                </div>
                
                <div class="mt-4 flex space-x-4">
                    <button onclick="startDetection()" id="startBtn" class="btn-primary flex-1 text-white py-3 rounded-xl font-medium">
                        Start Detection
                    </button>
                    <button onclick="stopDetection()" id="stopBtn" class="bg-red-600 hover:bg-red-700 flex-1 text-white py-3 rounded-xl font-medium" disabled>
                        Stop Detection
                    </button>
                </div>
            </div>
            
            <!-- Detection Panel -->
            <div>
                <div class="bg-gradient-to-br from-purple-50 to-purple-100 p-6 rounded-2xl mb-4">
                    <h3 class="text-lg font-bold text-gray-800 mb-4">Live Detections</h3>
                    <div id="detectionList" class="space-y-3 max-h-96 overflow-y-auto">
                        <div class="text-center py-8 text-gray-500">
                            <div class="text-4xl mb-2">👤</div>
                            <p class="text-sm">No detections yet</p>
                        </div>
                    </div>
                </div>
                
                <div class="bg-white p-6 rounded-2xl border border-gray-200">
                    <p class="text-gray-700 font-medium mb-3">Session Stats</p>
                    <div class="space-y-2">
                        <div class="flex justify-between">
                            <span class="text-gray-600 text-sm">Detected:</span>
                            <span class="font-bold text-gray-800" id="totalDetected">0</span>
                        </div>
                        <div class="flex justify-between">
                            <span class="text-gray-600 text-sm">Unique Students:</span>
                            <span class="font-bold text-green-600" id="uniqueStudents">0</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
    let detectionInterval = null;
    
    function startDetection() {{
        document.getElementById('startBtn').disabled = true;
        document.getElementById('stopBtn').disabled = false;
        
        // Poll for detections every 2 seconds
        detectionInterval = setInterval(updateDetections, 2000);
    }}
    
    function stopDetection() {{
        document.getElementById('startBtn').disabled = false;
        document.getElementById('stopBtn').disabled = true;
        
        if (detectionInterval) {{
            clearInterval(detectionInterval);
        }}
    }}
    
    function updateDetections() {{
        fetch('/api/get-detections')
            .then(response => response.json())
            .then(data => {{
                const detectionList = document.getElementById('detectionList');
                
                if (data.detections && data.detections.length > 0) {{
                    let html = '';
                    data.detections.forEach(detection => {{
                        const timeAgo = Math.floor((Date.now() - detection.timestamp) / 1000);
                        html += `
                            <div class="bg-white p-4 rounded-xl border border-gray-200">
                                <div class="flex items-center justify-between">
                                    <div>
                                        <p class="font-bold text-gray-800">${{detection.name}}</p>
                                        <p class="text-xs text-gray-500">${{timeAgo}}s ago</p>
                                    </div>
                                    <div class="w-2 h-2 bg-green-500 rounded-full"></div>
                                </div>
                            </div>
                        `;
                    }});
                    detectionList.innerHTML = html;
                    
                    document.getElementById('totalDetected').textContent = data.total_detections;
                    document.getElementById('uniqueStudents').textContent = data.unique_students;
                }}
            }});
    }}
</script>
    """
    return render_html("Camera Feed", content)

# Video feed route
@app.route('/video_feed')
def video_feed():
    """Video streaming route with Asynchronous Face Recognition"""
    def generate():
        # 1. Start a background thread JUST to grab the latest camera frame
        # This completely empties the buffer and stops the 50s lag.
        class CameraReader(threading.Thread):
            def __init__(self):
                super().__init__()
                self.cap = cv2.VideoCapture(PI_STREAM_URL)
                # Keep buffer size low to prevent OpenCV queuing
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
                self.frame = None
                self.running = True
                self.daemon = True
                
            def run(self):
                while self.running:
                    ret, img = self.cap.read()
                    if ret:
                        self.frame = img
                    else:
                        time.sleep(0.01) # Breathe if the stream stutters
                        
            def stop(self):
                self.running = False
                self.cap.release()

        reader = CameraReader()
        reader.start()
        
        # Wait until the camera successfully grabs the first frame
        while reader.frame is None:
            time.sleep(0.1)

        # 2. Use a ThreadPool to run the heavy AI math utilizing your Ryzen CPU
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        processing_task = None
        
        # We store the latest known faces here to draw them instantly
        latest_locations = []
        latest_names = []
        
        def process_face(img_copy):
            # IMPORTANT: We reverted back to "hog".
            small_rgb = cv2.cvtColor(cv2.resize(img_copy, (0, 0), fx=0.5, fy=0.5), cv2.COLOR_BGR2RGB)
            locations = face_recognition.face_locations(small_rgb, model="hog")
            names = []
            
            if locations:
                encodings = face_recognition.face_encodings(small_rgb, locations)
                for encoding in encodings:
                    matches = face_recognition.compare_faces(known_face_encodings, encoding, tolerance=0.45)
                    name = "Unknown"
                    if True in matches:
                        distances = face_recognition.face_distance(known_face_encodings, encoding)
                        best_match = np.argmin(distances)
                        if matches[best_match]:
                            name = known_face_names[best_match]
                            
                            # --- NEW: AUTO-UPDATE GOOGLE SHEET ---
                            if name not in marked_present_in_sheet:
                                col_letter = get_date_column_letter(TARGET_DATE)
                                students_data = get_students_data()
                                
                                # Find the student's row
                                for i, (roll, sheet_name) in enumerate(students_data):
                                    if sheet_name == name:
                                        row_index = i + 10
                                        if col_letter:
                                            # Write 'P' to the Google Sheet
                                            update_sheet_cell(f"{col_letter}{row_index}", "P")
                                            marked_present_in_sheet.add(name)
                                            print(f"✅ Auto-marked {name} Present for {TARGET_DATE}")
                                        break
                            # -------------------------------------
                            
                            # Update local session stats 
                            if name not in detected_students or \
                               (datetime.now().timestamp() - detected_students.get(name, 0)) > 5:
                                detected_students[name] = datetime.now().timestamp()
                    names.append(name)
            return locations, names

        try:
            while True:
                # Grab the absolutely newest frame from the fast reader thread
                frame = reader.frame.copy()
                
                # If we aren't currently analyzing a face, send this frame to the background thread
                if processing_task is None or processing_task.done():
                    if processing_task is not None:
                        # Grab the results from the last finished task
                        latest_locations, latest_names = processing_task.result()
                    
                    # Submit the new frame to the background thread
                    processing_task = executor.submit(process_face, frame.copy())
                
                # Draw the LATEST KNOWN faces. 
                # The video never stops moving, even if the math takes a second!
                for (top, right, bottom, left), name in zip(latest_locations, latest_names):
                    top *= 2; right *= 2; bottom *= 2; left *= 2
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.rectangle(frame, (left, bottom-35), (right, bottom), color, cv2.FILLED)
                    cv2.putText(frame, name, (left+6, bottom-6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                ret, buffer = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                # A tiny sleep to prevent the display loop from starving the AI thread
                time.sleep(0.01) 
                
        finally:
            # Clean up when the user navigates away from the page
            reader.stop()
            executor.shutdown(wait=False)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')
# API endpoint to get current detections
@app.route('/api/get-detections')
def get_detections():
    """Return current detections as JSON"""
    current_time = datetime.now().timestamp()
    
    # Filter recent detections (last 30 seconds)
    recent_detections = []
    for name, timestamp in detected_students.items():
        if (current_time - timestamp) < 30:
            recent_detections.append({
                'name': name,
                'timestamp': int(timestamp * 1000)  # Convert to milliseconds
            })
    
    return jsonify({
        'detections': recent_detections,
        'total_detections': len(recent_detections),
        'unique_students': len(set(d['name'] for d in recent_detections))
    })

# Keep other admin routes (monitor, add_student, edit_attendance) as they were...
@app.route('/admin/monitor')
def admin_monitor():
    if session.get('user_type') != 'admin':
        return redirect(url_for('login'))
    
    full_data = get_sheet_data("A1:L59")
    
    if not full_data:
        rows_html = '<tr><td colspan="12" class="py-8 text-center text-red-600">Could not load sheet data</td></tr>'
    else:
        rows_html = ""
        for i, row in enumerate(full_data):
            row += [''] * (12 - len(row))
            cells_html = "".join(f'<td class="px-4 py-3 text-sm {"font-semibold text-gray-800" if i==0 else "text-gray-700"}">{cell}</td>' for cell in row)
            bg_class = "bg-gray-50" if i == 0 else ("bg-white" if i % 2 == 0 else "bg-gray-50")
            rows_html += f'<tr class="{bg_class} border-b border-gray-100">{cells_html}</tr>'

    content = f"""
    <div class="glass-card p-8">
        <div class="mb-6">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">Sheet Monitor</h1>
            <p class="text-gray-600">Live view of attendance data</p>
        </div>
        
        <a href="{url_for('admin_dashboard')}" class="inline-block mb-6 text-purple-600 hover:text-purple-700 font-medium">
            ← Back to Dashboard
        </a>

        <div class="bg-white rounded-2xl border border-gray-200 overflow-hidden">
            <div class="overflow-x-auto max-h-[70vh] overflow-y-auto">
                <table class="w-full">
                    <tbody>
                        {rows_html}
                    </tbody>
                </table>
            </div>
        </div>
    </div>
    """
    return render_html("Monitor Sheet", content)

@app.route('/admin/add-student', methods=['GET', 'POST'])
def admin_add_student():
    if session.get('user_type') != 'admin':
        return redirect(url_for('login'))
    
    message = ""
    message_type = ""
    
    if request.method == 'POST':
        roll_number = request.form.get('roll_number', '').strip()
        student_name = request.form.get('student_name', '').strip()
        
        if roll_number and student_name:
            if append_student_to_sheet(roll_number, student_name):
                message = f"Successfully added {student_name}"
                message_type = "success"
            else:
                message = "Failed to add student"
                message_type = "error"
        else:
            message = "Please fill in all fields"
            message_type = "error"
    
    message_html = ""
    if message:
        bg_color = "bg-green-50 border-green-200 text-green-700" if message_type == "success" else "bg-red-50 border-red-200 text-red-700"
        message_html = f'<div class="{bg_color} border px-6 py-4 rounded-xl mb-6">{message}</div>'
    
    content = f"""
    <div class="max-w-2xl mx-auto">
        <div class="glass-card p-8">
            <div class="mb-8">
                <h1 class="text-3xl font-bold text-gray-800 mb-2">Add Student</h1>
                <p class="text-gray-600">Register new student to system</p>
            </div>
            
            <a href="{url_for('admin_dashboard')}" class="inline-block mb-6 text-purple-600 hover:text-purple-700 font-medium">
                ← Back to Dashboard
            </a>
            
            {message_html}
            
            <form method="POST" class="space-y-6">
                <div>
                    <label class="block text-gray-700 font-medium mb-2">Roll Number</label>
                    <input type="text" name="roll_number" required 
                           class="w-full px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500">
                </div>
                
                <div>
                    <label class="block text-gray-700 font-medium mb-2">Student Name</label>
                    <input type="text" name="student_name" required 
                           class="w-full px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500">
                </div>
                
                <button type="submit" class="btn-primary w-full text-white font-semibold py-4 rounded-xl">
                    Add Student
                </button>
            </form>
        </div>
    </div>
    """
    return render_html("Add Student", content)

@app.route('/admin/edit-attendance', methods=['GET', 'POST'])
def admin_edit_attendance():
    if session.get('user_type') != 'admin':
        return redirect(url_for('login'))
    
    # Same logic as teacher dashboard but for admin
    message = ""
    message_type = "success"
    students_data = get_students_data()
    
    dates_header = get_sheet_data("G9:L9")
    available_dates = [d.strip() for d in dates_header[0] if d.strip()] if dates_header and dates_header[0] else []
    
    display_date = request.form.get('date_select') or (available_dates[-1] if available_dates else None)
    attendance_info = []
    
    if request.method == 'POST':
        if 'update_attendance' in request.form:
            date_to_update = request.form.get('date_update')
            column = get_date_column_letter(date_to_update)
            
            if column:
                success_count = 0
                for i, (roll, name) in enumerate(students_data):
                    attendance_status = request.form.get(f'status_{i}')
                    if attendance_status in ['P', 'A']:
                        row_index = i + 10
                        cell = f"{column}{row_index}"
                        if update_sheet_cell(cell, attendance_status):
                            success_count += 1
                
                message = f"Updated attendance for {success_count} students"
                display_date = date_to_update
            else:
                message = "Date not found"
                message_type = "error"
    
    if display_date:
        column = get_date_column_letter(display_date)
        if column:
            attendance_values = get_sheet_data(f"{column}10:{column}{9 + len(students_data)}")
            for i, (roll, name) in enumerate(students_data):
                status = attendance_values[i][0].strip() if i < len(attendance_values) and attendance_values[i] and attendance_values[i][0].strip() else 'A'
                attendance_info.append({'name': name, 'roll': roll, 'status': status})
    
    date_options = "".join(f'<option value="{date}" {"selected" if date == display_date else ""}>{date}</option>' for date in available_dates)
    
    rows_html = ""
    for i, info in enumerate(attendance_info):
        is_present = info['status'] == 'P'
        rows_html += f"""
        <tr class="border-b border-gray-100">
            <td class="px-6 py-4 text-gray-700">{info['roll']}</td>
            <td class="px-6 py-4 text-gray-700">{info['name']}</td>
            <td class="px-6 py-4">
                <div class="flex space-x-4">
                    <label class="flex items-center cursor-pointer">
                        <input type="radio" name="status_{i}" value="P" {"checked" if is_present else ""} 
                               class="w-4 h-4 text-green-600">
                        <span class="ml-2 text-gray-700">Present</span>
                    </label>
                    <label class="flex items-center cursor-pointer">
                        <input type="radio" name="status_{i}" value="A" {"checked" if not is_present else ""} 
                               class="w-4 h-4 text-red-600">
                        <span class="ml-2 text-gray-700">Absent</span>
                    </label>
                </div>
            </td>
        </tr>
        """
    
    message_html = ""
    if message:
        bg_color = "bg-green-50 border-green-200 text-green-700" if message_type == "success" else "bg-red-50 border-red-200 text-red-700"
        message_html = f'<div class="{bg_color} border px-6 py-4 rounded-xl mb-6">{message}</div>'
    
    content = f"""
    <div class="glass-card p-8">
        <div class="mb-8">
            <h1 class="text-3xl font-bold text-gray-800 mb-2">Edit Attendance</h1>
            <p class="text-gray-600">Modify attendance records</p>
        </div>
        
        <a href="{url_for('admin_dashboard')}" class="inline-block mb-6 text-purple-600 hover:text-purple-700 font-medium">
            ← Back to Dashboard
        </a>
        
        {message_html}
        
        <form method="POST" class="mb-8">
            <div class="bg-gray-50 p-6 rounded-2xl">
                <label class="block text-gray-700 font-medium mb-3">Select Date</label>
                <div class="flex space-x-4">
                    <select name="date_select" class="flex-1 px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-purple-500">
                        {date_options}
                    </select>
                    <button type="submit" class="btn-primary text-white px-8 py-3 rounded-xl font-medium">
                        View
                    </button>
                </div>
            </div>
        </form>
        
        <form method="POST">
            <input type="hidden" name="date_update" value="{display_date or ''}">
            <input type="hidden" name="update_attendance" value="1">
            
            <div class="bg-white rounded-2xl border border-gray-200 overflow-hidden mb-6 max-h-96 overflow-y-auto">
                <table class="w-full">
                    <thead class="bg-gray-50 sticky top-0">
                        <tr>
                            <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Roll No</th>
                            <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Name</th>
                            <th class="px-6 py-4 text-left text-sm font-semibold text-gray-700">Status</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_html}
                    </tbody>
                </table>
            </div>
            
            <button type="submit" class="btn-primary w-full text-white font-semibold py-4 rounded-xl">
                Save Changes
            </button>
        </form>
    </div>
    """
    return render_html("Edit Attendance", content)

if __name__ == '__main__':
    print("\n" + "="*60)
    print("FRAS - Face Recognition Attendance System")
    print("="*60)
    print("Server starting...")
    print(f"Access: http://127.0.0.1:5000/")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)