from app import app, db
from config import Config

app.config.from_object(Config)

# Crea las tablas de la DB al inicio
with app.app_context():
    db.create_all()

if __name__ == '__main__':
    # host='0.0.0.0' abre la puerta a cualquier dispositivo en tu red
    app.run(host='0.0.0.0', port=5000, debug=True)