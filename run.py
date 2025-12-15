from app import app, db
from config import Config

app.config.from_object(Config)

# Crea las tablas de la DB al inicio (solo una vez, o cada run en dev)
with app.app_context():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=True)