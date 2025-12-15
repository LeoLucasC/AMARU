import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-key-cambia-esto'
    SQLALCHEMY_DATABASE_URI = 'mysql+mysqlconnector://root:@localhost/facial_login_db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False