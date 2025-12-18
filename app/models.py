from app import db
from datetime import datetime, time  # <--- IMPORTANTE: Importamos 'time'

class User(db.Model):
    __tablename__ = 'user'  # Apunta a tu tabla 'user' del SQL
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    phone = db.Column(db.String(20), nullable=False)
    country = db.Column(db.String(50), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_admin = db.Column(db.Boolean, default=False) 

    # --- NUEVOS CAMPOS DE HORARIO (Necesarios para que funcione el error) ---
    start_time = db.Column(db.Time, default=time(8, 0, 0))  # Hora entrada default 8:00 AM
    end_time = db.Column(db.Time, default=time(17, 0, 0))   # Hora salida default 5:00 PM
    pin = db.Column(db.String(4), default=None)
    
    # Relación para acceder a las asistencias de este usuario
    attendances = db.relationship('Attendance', backref='user', lazy=True)

    def __repr__(self):
        return f'<User {self.username}>'

class Attendance(db.Model):
    __tablename__ = 'attendance' # Apunta a tu tabla 'attendance'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    type = db.Column(db.Enum('ENTRADA', 'SALIDA'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)