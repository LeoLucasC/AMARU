import tensorflow as tf
import numpy as np
import os

# Define paths como variables globales
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'keras_model.h5')
LABELS_PATH = os.path.join(os.path.dirname(__file__), 'models', 'labels.txt')

# Carga el modelo (se ejecuta al importar este módulo)
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error cargando el modelo: {e}")
    model = None

# Carga de etiquetas CORREGIDA
labels = []
try:
    with open(LABELS_PATH, 'r') as f:
        # Iteramos sobre las líneas y filtramos las que están vacías
        for line in f.readlines():
            if line.strip():  # Solo procesa si la línea tiene texto
                # Toma la última parte de la línea (el nombre)
                labels.append(line.strip().split()[-1]) 
except FileNotFoundError:
    print(f"No se encontró el archivo de etiquetas en: {LABELS_PATH}")
    labels = []

# Función para predecir
def predict_face(image_array):
    if model is None:
        return "Error: Modelo no cargado", 0.0
        
    img = tf.image.resize(image_array, [224, 224]) / 255.0
    img = np.expand_dims(img, axis=0)  # Batch de 1
    predictions = model.predict(img)[0]
    predicted_class = np.argmax(predictions)
    confidence = predictions[predicted_class]
    
    # Verificación extra por seguridad
    if predicted_class < len(labels):
        return labels[predicted_class], confidence
    else:
        return "Desconocido", confidence

# Exponer variables globales
__all__ = ['model', 'labels', 'MODEL_PATH', 'LABELS_PATH']