from flask import render_template, redirect, url_for, request, session, jsonify
from app import app, db
from app.models import User, Attendance
from app.ml_utils import predict_face, MODEL_PATH, LABELS_PATH
import numpy as np
import base64
from io import BytesIO
from PIL import Image, ImageOps 
import os
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from datetime import datetime, timedelta, time
from sqlalchemy import func
import traceback

# --- Rutas Públicas ---

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/login')
def login():
    if 'user_id' in session: return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# --- Dashboard Principal ---

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session: return redirect(url_for('login'))
    
    current_user = User.query.get(session['user_id'])
    if not current_user or not current_user.is_admin:
        session.clear()
        return redirect(url_for('login'))

    all_users = User.query.all()
    
    # --- LOGICA DE FILTROS Y PESTAÑAS ---
    active_tab = request.args.get('tab', 'asistencia')
    start_date_str = request.args.get('start_date')
    end_date_str = request.args.get('end_date')
    
    query = db.session.query(Attendance).join(User).order_by(Attendance.timestamp.desc())
    
    if start_date_str and end_date_str:
        try:
            start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
            end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
            end_date = end_date + timedelta(days=1)
            query = query.filter(Attendance.timestamp >= start_date, Attendance.timestamp < end_date)
        except: pass
    else:
        if active_tab == 'asistencia':
            query = query.limit(500)
        
    raw_attendance = query.all()
    
    # --- Procesamiento de Datos ---
    attendance_report = {} 
    stats_ontime = 0
    stats_late = 0
    stats_chart_data = {u.username: 0 for u in all_users}

    for record in raw_attendance:
        date_str = record.timestamp.strftime('%Y-%m-%d')
        key = (record.user_id, date_str)
        
        if key not in attendance_report:
            attendance_report[key] = {
                'user': record.user,
                'date': record.timestamp.strftime('%d/%m/%Y'),
                'entry': None, 'entry_id': None, 'status_entry': '-',
                'exit': None,  'exit_id': None,  'status_exit': '-'
            }
        
        display_fmt = record.timestamp.strftime('%I:%M %p')
        
        if record.type == 'ENTRADA':
            attendance_report[key]['entry'] = display_fmt
            attendance_report[key]['entry_id'] = record.id
            
            user_start = record.user.start_time 
            if user_start:
                check_time = record.timestamp
                limit_time = datetime.combine(check_time.date(), user_start) + timedelta(minutes=10)
                
                if check_time <= limit_time:
                    attendance_report[key]['status_entry'] = 'PUNTUAL'
                    stats_ontime += 1
                else:
                    attendance_report[key]['status_entry'] = 'TARDANZA'
                    stats_late += 1
            
            if record.user.username in stats_chart_data:
                stats_chart_data[record.user.username] += 1

        elif record.type == 'SALIDA':
            attendance_report[key]['exit'] = display_fmt
            attendance_report[key]['exit_id'] = record.id
            
            user_end = record.user.end_time
            if user_end:
                exit_dt = record.timestamp
                target_dt = datetime.combine(exit_dt.date(), user_end)
                diff = exit_dt - target_dt
                total_seconds = diff.total_seconds()
                
                hours = int(abs(total_seconds) // 3600)
                minutes = int((abs(total_seconds) % 3600) // 60)
                
                if total_seconds > 60:
                    signo = "+" if hours > 0 or minutes > 0 else ""
                    if hours > 0: attendance_report[key]['status_exit'] = f"EXTRA: {signo}{hours}h {minutes}m"
                    else: attendance_report[key]['status_exit'] = f"EXTRA: {signo}{minutes}m"
                        
                elif total_seconds < -60:
                    if hours > 0: attendance_report[key]['status_exit'] = f"ANTES: -{hours}h {minutes}m"
                    else: attendance_report[key]['status_exit'] = f"ANTES: -{minutes}m"
                else:
                    attendance_report[key]['status_exit'] = 'CUMPLIÓ'

    final_report = list(attendance_report.values())
    chart_names = list(stats_chart_data.keys())
    chart_values = list(stats_chart_data.values())
    
    return render_template('dashboard.html', 
                           user=current_user, 
                           users=all_users, 
                           report=final_report,
                           chart_names=chart_names,
                           chart_values=chart_values,
                           stats_ontime=stats_ontime,
                           stats_late=stats_late,
                           start_date=start_date_str,
                           end_date=end_date_str,
                           active_tab=active_tab)

# --- API: Borrar Fila Completa ---
@app.route('/api/attendance/delete/<int:id>', methods=['DELETE'])
def delete_attendance(id):
    if 'user_id' not in session: return jsonify({'success': False}), 401
    try:
        record = Attendance.query.get(id)
        if record:
            db.session.delete(record)
            db.session.commit()
            return jsonify({'success': True})
    except Exception as e: return jsonify({'success': False, 'message': str(e)})
    return jsonify({'success': False, 'message': 'No encontrado'})

# --- API: CRUD Usuarios ---
@app.route('/api/user/update', methods=['POST'])
def update_user():
    if 'user_id' not in session: return jsonify({'success': False}), 401
    try:
        data = request.json
        user = User.query.get(data['id'])
        if user:
            user.username = data['username']
            user.phone = data['phone']
            user.country = data['country']
            user.start_time = datetime.strptime(data['start_time'], '%H:%M').time()
            user.end_time = datetime.strptime(data['end_time'], '%H:%M').time()
            db.session.commit()
            return jsonify({'success': True, 'message': 'Datos actualizados'})
    except Exception as e: return jsonify({'success': False, 'message': str(e)})
    return jsonify({'success': False, 'message': 'Error'})

@app.route('/api/user/delete/<int:id>', methods=['DELETE'])
def delete_user(id):
    if 'user_id' not in session: return jsonify({'success': False}), 401
    try:
        user = User.query.get(id)
        if user:
            import shutil
            shutil.rmtree(f'app/static/uploads/{user.username}', ignore_errors=True)
            db.session.delete(user)
            db.session.commit()
            return jsonify({'success': True, 'message': 'Usuario eliminado'})
    except Exception as e: return jsonify({'success': False, 'message': str(e)})

# --- API: Escaneo Facial ---
@app.route('/api/scan', methods=['POST'])
def scan_face():
    if 'image_base64' not in request.json: return jsonify({'error': 'No image'}), 400
    try:
        # 1. Decodificar
        img_data = base64.b64decode(request.json['image_base64'].split(',')[1])
        image = Image.open(BytesIO(img_data)).convert('RGB')
        
        # 2. REDIMENSIONAR A 224x224 (CRÍTICO)
        image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
        
        # 3. Convertir a Array
        image_array = np.array(image)
        # Nota: La normalización se suele hacer en predict_face si usa Teachable Machine
        # pero redimensionar es obligatorio aqui.
        
    except Exception as e: 
        print(traceback.format_exc())
        return jsonify({'success': False, 'message': 'Error procesando imagen'}), 400

    # 4. Predecir
    class_name, confidence = predict_face(image_array)

    if confidence > 0.60:
        user = User.query.filter_by(username=class_name).first()
        if not user: 
            return jsonify({'success': False, 'message': f'Rostro "{class_name}" no en BD.'})

        if user.is_admin:
            session['user_id'] = user.id
            return jsonify({'success': True, 'role': 'admin', 'message': f'Bienvenido {user.username}', 'redirect': url_for('dashboard')})
        else:
            last = Attendance.query.filter_by(user_id=user.id).order_by(Attendance.timestamp.desc()).first()
            new_type = 'ENTRADA'
            if last and last.type == 'ENTRADA' and last.timestamp.date() == datetime.now().date():
                new_type = 'SALIDA'
            elif last and last.type == 'ENTRADA' and last.timestamp.date() != datetime.now().date():
                new_type = 'ENTRADA'
            
            new_rec = Attendance(user_id=user.id, type=new_type, timestamp=datetime.now())
            db.session.add(new_rec)
            db.session.commit()
            
            msg = ""
            if new_type == 'ENTRADA':
                limit = datetime.combine(datetime.now().date(), user.start_time) + timedelta(minutes=10)
                msg = " (TARDANZA)" if datetime.now() > limit else " (PUNTUAL)"
            else:
                msg = " (SALIDA)"

            return jsonify({
                'success': True, 'role': 'worker', 'username': user.username,
                'message': f'¡Hola {user.username}!',
                'sub_message': f'Marcaste {new_type}{msg}',
                'timestamp': new_rec.timestamp.strftime("%I:%M %p")
            })
    
    return jsonify({'success': False, 'message': f'Rostro no reconocido ({confidence:.2f})'})

# --- API: Registro ---
@app.route('/api/register', methods=['POST'])
def register_user():
    if 'user_id' not in session: return jsonify({'success': False}), 401
    data = request.json
    username = data.get('username')
    if User.query.filter_by(username=username).first(): return jsonify({'success': False, 'message': 'Existe'})
    
    path = f'app/static/uploads/{username}'
    os.makedirs(path, exist_ok=True)
    for i, p in enumerate(data.get('photos')):
        try:
            with open(f'{path}/{i}.jpg', 'wb') as f: f.write(base64.b64decode(p.split(',')[1]))
        except: pass
            
    u = User(username=username, phone=data.get('phone'), country=data.get('country'), is_admin=bool(data.get('is_admin', False)), start_time=time(8,0), end_time=time(17,0))
    db.session.add(u)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Registrado. ¡Reentrena la IA!'})

# --- API: Reentrenamiento (Versión Compatible) ---
@app.route('/api/retrain', methods=['POST'])
def retrain_model():
    if 'user_id' not in session: return jsonify({'success': False}), 401
    try:
        # Cargar modelo base
        base_model = load_model(MODEL_PATH)
        
        upload_dir = 'app/static/uploads/'
        folders = [d for d in os.listdir(upload_dir) if os.path.isdir(os.path.join(upload_dir, d))]
        if not folders: return jsonify({'success': False, 'message': 'Sin datos'})

        # Etiquetas
        with open(LABELS_PATH, 'r') as f: old_labels = [l.strip().split()[-1] for l in f.readlines()]
        all_classes = set(old_labels + folders)
        total_classes = len(all_classes)

        # Usar modelo base como extractor (Simple)
        # Esto asume que el modelo base es Keras estándar o Teachable Machine
        base_model.trainable = False 
        
        # Crear modelo nuevo sobre el base (Fine Tuning simple)
        # Si el modelo ya tiene capa densa final, la quitamos y ponemos una nueva
        x = base_model.layers[-2].output 
        predictions = Dense(total_classes, activation='softmax')(x)
        new_model = Model(inputs=base_model.input, outputs=predictions)
        
        new_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        # Datos
        datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, width_shift_range=0.2, horizontal_flip=True)
        gen = datagen.flow_from_directory(upload_dir, target_size=(224, 224), batch_size=16, class_mode='categorical')

        # Entrenar
        new_model.fit(gen, epochs=20, verbose=1)
        new_model.save(MODEL_PATH)
        
        # Guardar etiquetas
        sorted_cls = sorted(gen.class_indices.items(), key=lambda x: x[1])
        with open(LABELS_PATH, 'w') as f:
            for i, (name, _) in enumerate(sorted_cls): f.write(f"{i} {name}\n")
        
        import app.ml_utils as ml
        ml.model = load_model(MODEL_PATH)
        ml.labels = [n for n, _ in sorted_cls]

        return jsonify({'success': True, 'message': '✅ IA Reentrenada OK'})
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'success': False, 'message': str(e)})