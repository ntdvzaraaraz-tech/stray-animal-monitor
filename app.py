import os
import json
import datetime
import uuid
from flask import Flask, render_template, request, redirect, url_for, send_file, send_from_directory, jsonify
import cv2
import numpy as np
from ultralytics import YOLO
import pandas as pd
from reportlab.lib.pagesizes import landscape, A2
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

app = Flask(__name__)

# ----- Абсолютные пути к папкам -----
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'static/uploads')
app.config['RESULT_FOLDER'] = os.path.join(app.root_path, 'static/results')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# ----- Загрузка моделей -----
model = YOLO('yolov8n.pt')
seg_model = None

ANIMAL_CLASSES = [15, 16]
CONF_THRESHOLD = 0.35

HISTORY_FILE = os.path.join(app.root_path, 'history.json')

# ----- Шрифт для PDF -----
FONT_NAME = 'Helvetica'
try:
    font_path = os.path.join(app.root_path, 'DejaVuSans.ttf')
    if os.path.exists(font_path):
        pdfmetrics.registerFont(TTFont('DejaVu', font_path))
        FONT_NAME = 'DejaVu'
except:
    pass

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

def get_seg_model():
    global seg_model
    if seg_model is None:
        seg_model = YOLO('yolov8n-seg.pt')
    return seg_model

# ------------------- Обработка изображений и видео -------------------
def process_image(filepath, mode):
    img = cv2.imread(filepath)
    current_model = get_seg_model() if mode == 'segmentation' else model
    results = current_model(img, classes=ANIMAL_CLASSES, conf=CONF_THRESHOLD)
    result_img = results[0].plot()
    result_filename = f"{uuid.uuid4().hex}.jpg"
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
    cv2.imwrite(result_path, result_img)
    
    boxes = results[0].boxes
    if boxes is not None:
        confs = boxes.conf.cpu().tolist()
        animal_count = len(confs)
        avg_conf = round(float(np.mean(confs)), 3) if confs else 0.0
    else:
        animal_count = 0
        avg_conf = 0.0
    return result_filename, animal_count, avg_conf

def process_video(filepath, mode):
    cap = cv2.VideoCapture(filepath)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    result_filename = f"{uuid.uuid4().hex}.mp4"
    out_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    
    current_model = get_seg_model() if mode == 'segmentation' else model
    max_animals = 0
    all_confidences = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = current_model(frame, classes=ANIMAL_CLASSES, conf=CONF_THRESHOLD)
        annotated_frame = results[0].plot()
        out.write(annotated_frame)
        boxes = results[0].boxes
        if boxes is not None:
            confs = boxes.conf.cpu().tolist()
            count = len(confs)
            all_confidences.extend(confs)
            if count > max_animals:
                max_animals = count
    cap.release()
    out.release()
    
    avg_conf = round(float(np.mean(all_confidences)), 3) if all_confidences else 0.0
    return result_filename, max_animals, avg_conf

# ------------------- Маршруты -------------------
@app.route('/')
def index():
    history = load_history()
    total_files = len(history)
    total_animals = sum(item.get('animal_count', 0) for item in history)
    return render_template('index.html', total_files=total_files, total_animals=total_animals)

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    mode = request.form['mode']
    if file.filename == '':
        return redirect(url_for('index'))
    
    ext = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    if ext in ['jpg', 'jpeg', 'png']:
        file_type = 'image'
        result_filename, animal_count, avg_conf = process_image(filepath, mode)
    elif ext in ['mp4', 'avi', 'mov']:
        file_type = 'video'
        result_filename, animal_count, avg_conf = process_video(filepath, mode)
    else:
        return "Неподдерживаемый тип файла", 400
    
    history = load_history()
    record = {
        'id': len(history) + 1,
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'filename': filename,
        'type': file_type,
        'mode': mode,
        'animal_count': animal_count,
        'avg_conf': avg_conf,
        'result_file': result_filename
    }
    history.append(record)
    save_history(history)
    
    return render_template('result.html', result_filename=result_filename, animal_count=animal_count, avg_conf=avg_conf)

@app.route('/results/<filename>')
def download_result(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename)

@app.route('/history')
def history():
    records = load_history()
    return render_template('history.html', records=records)

@app.route('/report/pdf')
def report_pdf():
    records = load_history()
    pdf_path = os.path.join(app.config['RESULT_FOLDER'], 'report.pdf')
    doc = SimpleDocTemplate(pdf_path, pagesize=landscape(A2))
    styles = getSampleStyleSheet()
    styles['Title'].fontName = FONT_NAME
    styles['Normal'].fontName = FONT_NAME
    
    elements = []
    elements.append(Paragraph("Отчёт по мониторингу бездомных животных", styles['Title']))
    
    # Добавляем колонку "Ср. уверенность"
    data = [['ID', 'Время', 'Файл', 'Тип', 'Режим', 'Животных', 'Ср. уверенность', 'Результат']]
    for rec in records:
        data.append([
            str(rec.get('id', '')),
            rec.get('timestamp', ''),
            rec.get('filename', ''),
            rec.get('type', ''),
            rec.get('mode', ''),
            str(rec.get('animal_count', 0)),
            str(rec.get('avg_conf', 0.0)),
            rec.get('result_file', '')
        ])
    
    total_width = landscape(A2)[0] - 100
    col_ratios = [0.05, 0.18, 0.18, 0.07, 0.09, 0.07, 0.08, 0.28]
    col_widths = [total_width * r for r in col_ratios]
    
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,-1), FONT_NAME),
        ('FONTSIZE', (0,0), (-1,0), 10),
        ('FONTSIZE', (0,1), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,0), 12),
        ('BACKGROUND', (0,1), (-1,-1), colors.beige),
        ('GRID', (0,0), (-1,-1), 0.5, colors.black),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    elements.append(table)
    doc.build(elements)
    return send_file(pdf_path, as_attachment=True)

@app.route('/report/excel')
def report_excel():
    try:
        import openpyxl
    except ImportError:
        return "Библиотека openpyxl не установлена", 500
    records = load_history()
    df = pd.DataFrame(records)
    excel_path = os.path.join(app.config['RESULT_FOLDER'], 'report.xlsx')
    df.to_excel(excel_path, index=False)
    return send_file(excel_path, as_attachment=True)

@app.route('/camera')
def camera():
    return render_template('camera.html')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    import base64
    data = request.json['image']
    image_data = data.split(',')[1]
    img_bytes = base64.b64decode(image_data)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    results = model(img, classes=ANIMAL_CLASSES, conf=CONF_THRESHOLD)
    annotated = results[0].plot()
    result_filename = f"{uuid.uuid4().hex}.jpg"
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
    cv2.imwrite(result_path, annotated)
    
    boxes = results[0].boxes
    if boxes is not None:
        confs = boxes.conf.cpu().tolist()
        animal_count = len(confs)
        avg_conf = round(float(np.mean(confs)), 3)
    else:
        animal_count = 0
        avg_conf = 0.0
    return jsonify({'count': animal_count, 'avg_conf': avg_conf, 'result_url': f'/results/{result_filename}'})

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)