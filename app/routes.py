from flask import render_template, redirect, url_for, request, session, jsonify
from app import app, db
from app.models import User, Attendance
from app.ml_utils import predict_face, MODEL_PATH, LABELS_PATH

# Imports de Procesamiento de Imagen e IA
import numpy as np
import base64
from io import BytesIO
from PIL import Image, ImageOps 
import os
import shutil
import traceback
import cv2 # Necesario para procesar arrays de imagen con MTCNN

# TensorFlow y Keras
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from datetime import datetime, timedelta, time
from sqlalchemy import func

# --- NUEVO: MTCNN PARA DETECCIÓN FACIAL PRECISA ---
from mtcnn.mtcnn import MTCNN
detector = MTCNN() # Inicializamos el detector una sola vez (es pesado)

# ==========================================
# FUNCIÓN HELPER: RECORTAR CARA CON MTCNN
# ==========================================
def extract_face_mtcnn(image_pil):
    """
    Recibe una imagen PIL, busca la cara con MTCNN, 
    la recorta y la devuelve redimensionada a 224x224.
    Si no encuentra cara, devuelve la imagen original redimensionada (fallback).
    """
    try:
        # 1. Convertir PIL a Numpy Array (RGB)
        img_array = np.array(image_pil)
        
        # 2. Detectar caras
        faces = detector.detect_faces(img_array)
        
        if len(faces) > 0:
            # Tomamos la primera cara encontrada (la más confiable)
            x, y, width, height = faces[0]['box']
            
            # Asegurar que las coordenadas no sean negativas
            x, y = abs(x), abs(y)
            
            # Darle un pequeño margen (padding) para que no corte la barbilla/frente
            x1, y1 = x, y
            x2, y2 = x + width, y + height
            
            face_array = img_array[y1:y2, x1:x2]
            
            # Convertir de nuevo a PIL para redimensionar fácil
            face_img = Image.fromarray(face_array)
            face_img = face_img.resize((224, 224))
            return face_img
        else:
            # Fallback: Si MTCNN no ve cara, usamos el método antiguo (centro)
            return ImageOps.fit(image_pil, (224, 224), Image.Resampling.LANCZOS)
            
    except Exception as e:
        print(f"Error MTCNN: {e}")
        # En caso de error extremo, devolvemos resize simple
        return image_pil.resize((224, 224))


# ==========================================
# RUTAS PÚBLICAS
# ==========================================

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

# ==========================================
# DASHBOARD
# ==========================================

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session: return redirect(url_for('login'))
    
    current_user = User.query.get(session['user_id'])
    # Verificación estricta de admin
    if not current_user or not current_user.is_admin:
        session.clear()
        return redirect(url_for('login'))

    all_users = User.query.all()
    
    # Filtros
    active_tab = request.args.get('tab', 'asistencia')
    start_date_str = request.args.get('start_date')
    end_date_str = request.args.get('end_date')
    
    query = db.session.query(Attendance).join(User).order_by(Attendance.timestamp.desc())
    
    if start_date_str and end_date_str:
        try:
            start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
            end_date = datetime.strptime(end_date_str, '%Y-%m-%d') + timedelta(days=1)
            query = query.filter(Attendance.timestamp >= start_date, Attendance.timestamp < end_date)
        except: pass
    else:
        if active_tab == 'asistencia':
            query = query.limit(500)
        
    raw_attendance = query.all()
    
    # Reporte y Estadísticas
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

    return render_template('dashboard.html', 
                           user=current_user, 
                           users=all_users, 
                           report=list(attendance_report.values()),
                           chart_names=list(stats_chart_data.keys()),
                           chart_values=list(stats_chart_data.values()),
                           stats_ontime=stats_ontime,
                           stats_late=stats_late,
                           start_date=start_date_str,
                           end_date=end_date_str,
                           active_tab=active_tab)

# ==========================================
# API: GESTIÓN DE DATOS
# ==========================================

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

# --- CORREGIDO PARA EVITAR ERROR SQL INTEGRITY ---
@app.route('/api/user/delete/<int:id>', methods=['DELETE'])
def delete_user(id):
    if 'user_id' not in session: return jsonify({'success': False}), 401
    try:
        user = User.query.get(id)
        if user:
            # 1. Borrar fotos
            shutil.rmtree(f'app/static/uploads/{user.username}', ignore_errors=True)
            
            # 2. Borrar historial de asistencia (IMPORTANTE)
            Attendance.query.filter_by(user_id=id).delete()
            
            # 3. Borrar usuario
            db.session.delete(user)
            db.session.commit()
            return jsonify({'success': True, 'message': 'Usuario eliminado'})
    except Exception as e: 
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)})

# ==========================================
# API: ESCANEO FACIAL (LOGIN CON MTCNN)
# ==========================================

@app.route('/api/scan', methods=['POST'])
def scan_face():
    if 'image_base64' not in request.json: return jsonify({'error': 'No image'}), 400
    try:
        # 1. Decodificar Imagen
        img_data = base64.b64decode(request.json['image_base64'].split(',')[1])
        image_pil = Image.open(BytesIO(img_data)).convert('RGB')
        
        # 2. USAR MTCNN PARA RECORTAR LA CARA (Nuevo y Mejorado)
        # Esto reemplaza al ImageOps.fit básico
        final_image = extract_face_mtcnn(image_pil)
        
        # 3. Convertir a Array para la IA
        image_array = np.array(final_image)
        
    except Exception as e: 
        print(traceback.format_exc())
        return jsonify({'success': False, 'message': 'Error procesando imagen'}), 400

    # 4. Predecir
    class_name, confidence = predict_face(image_array)

    # Nota: MTCNN mejora la calidad, así que podemos ser un poco más estrictos (0.80)
    if confidence > 0.80:
        user = User.query.filter_by(username=class_name).first()
        if not user: 
            return jsonify({'success': False, 'message': f'Rostro "{class_name}" no en BD.'})

        if user.is_admin:
            session['user_id'] = user.id
            return jsonify({'success': True, 'role': 'admin', 'message': f'Bienvenido {user.username}', 'redirect': url_for('dashboard')})
        else:
            # Lógica de Asistencia (Entrada/Salida)
            last = Attendance.query.filter_by(user_id=user.id).order_by(Attendance.timestamp.desc()).first()
            new_type = 'ENTRADA'
            
            # Evitar doble marcación rápida (opcional, 1 min de espera)
            if last and (datetime.now() - last.timestamp).total_seconds() < 60:
                 return jsonify({'success': False, 'message': 'Ya marcaste hace un momento.'})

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
                'success': True, 
                'role': 'worker', 
                'username': user.username,
                'message': f'¡Hola {user.username}!',
                'sub_message': f'Marcaste {new_type}{msg}',
                'timestamp': new_rec.timestamp.strftime("%I:%M %p")
            })
    
    return jsonify({'success': False, 'message': f'Rostro no reconocido ({confidence:.2f})'})


# ==========================================
# API: REGISTRO (CON MTCNN)
# ==========================================

@app.route('/api/register', methods=['POST'])
def register_user():
    if 'user_id' not in session: return jsonify({'success': False}), 401
    data = request.json
    username = data.get('username')
    
    # Validaciones básicas
    if not username: return jsonify({'success': False, 'message': 'Falta nombre'})
    if User.query.filter_by(username=username).first(): return jsonify({'success': False, 'message': 'Usuario ya existe'})
    
    path = f'app/static/uploads/{username}'
    os.makedirs(path, exist_ok=True)
    
    photos_saved = 0
    for i, p in enumerate(data.get('photos', [])):
        try:
            # 1. Decodificar
            img_data = base64.b64decode(p.split(',')[1])
            image_pil = Image.open(BytesIO(img_data)).convert('RGB')
            
            # 2. PROCESAR CON MTCNN (Importante para un buen entrenamiento)
            # Esto guarda SOLO la cara en la carpeta, no el fondo.
            face_img = extract_face_mtcnn(image_pil)
            
            # 3. Guardar
            face_img.save(f'{path}/{i}.jpg')
            photos_saved += 1
        except Exception as e:
            print(f"Error guardando foto {i}: {e}")
            pass
            
    if photos_saved == 0:
        shutil.rmtree(path, ignore_errors=True)
        return jsonify({'success': False, 'message': 'No se pudieron procesar rostros válidos.'})

    # Crear Usuario en BD
    u = User(
        username=username, 
        phone=data.get('phone'), 
        country=data.get('country'), 
        is_admin=bool(data.get('is_admin', False)), 
        start_time=time(8,0), 
        end_time=time(17,0)
    )
    db.session.add(u)
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'Usuario registrado. ¡Reentrena la IA ahora!'})


# ==========================================
# API: REENTRENAMIENTO (LÓGICA CORREGIDA)
# ==========================================

@app.route('/api/retrain', methods=['POST'])
def retrain_model():
    if 'user_id' not in session: return jsonify({'success': False}), 401
    try:
        upload_dir = 'app/static/uploads/'
        
        # 1. Configurar Generador (Data Augmentation)
        datagen = ImageDataGenerator(
            rescale=1./255, 
            rotation_range=20, 
            width_shift_range=0.2, 
            height_shift_range=0.2,
            brightness_range=[0.4, 1.5], # Simular diferentes luces
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # 2. Cargar Datos (Fuente de verdad sobre número de clases)
        gen = datagen.flow_from_directory(
            upload_dir, 
            target_size=(224, 224), 
            batch_size=32, 
            class_mode='categorical'
        )

        if gen.num_classes == 0:
            return jsonify({'success': False, 'message': 'No hay imágenes válidas.'})

        # 3. Cargar Modelo Base
        base_model = load_model(MODEL_PATH)
        base_model.trainable = True 
        
        # 4. Ajustar Capa de Salida Dinámicamente
        x = base_model.layers[-2].output 
        predictions = Dense(gen.num_classes, activation='softmax')(x)
        
        new_model = Model(inputs=base_model.input, outputs=predictions)
        new_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        # 5. Entrenar
        new_model.fit(gen, epochs=25, verbose=1)
        
        # 6. Guardar Modelo y Etiquetas
        new_model.save(MODEL_PATH)
        
        sorted_cls = sorted(gen.class_indices.items(), key=lambda x: x[1])
        with open(LABELS_PATH, 'w') as f:
            for name, index in sorted_cls:
                f.write(f"{index} {name}\n")
        
        # 7. Actualizar Modelo en Memoria
        import app.ml_utils as ml
        ml.model = load_model(MODEL_PATH)
        ml.labels = [name for name, index in sorted_cls]

        return jsonify({'success': True, 'message': f'✅ IA Reentrenada con {gen.num_classes} usuarios.'})

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'success': False, 'message': 'Error técnico: ' + str(e)})


# ==========================================
# API: LOGIN MANUAL (PIN)
# ==========================================

@app.route('/api/manual_login', methods=['POST'])
def manual_login():
    data = request.json
    username = data.get('username')
    pin = data.get('pin')

    user = User.query.filter_by(username=username).first()

    if not user:
        return jsonify({'success': False, 'message': 'Usuario no encontrado'})

    if not user.is_admin:
        return jsonify({'success': False, 'message': 'No tienes permisos de Administrador'})

    if user.pin == pin:
        session['user_id'] = user.id
        return jsonify({'success': True, 'redirect': url_for('dashboard')})
    else:
        return jsonify({'success': False, 'message': 'PIN incorrecto'})