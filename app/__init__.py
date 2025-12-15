from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from config import Config
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)
app.config.from_object(Config)
db = SQLAlchemy(app)


# Importa rutas DESPUÉS de crear la app
from app import routes

from app import models

