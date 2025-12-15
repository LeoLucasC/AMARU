"""
Script para copiar las fotos originales de Teachable Machine a uploads/
Ejecutar UNA VEZ antes del primer re-entrenamiento
"""
import os
import shutil

def setup_original_classes():
    """
    Crea carpetas para las clases originales de Teachable Machine
    y copia las fotos (debes tenerlas guardadas)
    """
    
    upload_dir = 'app/static/uploads/'
    os.makedirs(upload_dir, exist_ok=True)
    
    # 1. Crear carpeta para "leo" (tu rostro)
    leo_dir = os.path.join(upload_dir, 'leo')
    os.makedirs(leo_dir, exist_ok=True)
    print(f"✅ Carpeta creada: {leo_dir}")
    print(f"⚠️  IMPORTANTE: Copia aquí las fotos originales de tu rostro que usaste en Teachable Machine")
    
    # 2. Crear carpeta para "VACIO" (fondos sin rostro)
    vacio_dir = os.path.join(upload_dir, 'VACIO')
    os.makedirs(vacio_dir, exist_ok=True)
    print(f"✅ Carpeta creada: {vacio_dir}")
    print(f"⚠️  IMPORTANTE: Copia aquí las fotos de fondos vacíos que usaste en Teachable Machine")
    
    print("\n" + "="*60)
    print("INSTRUCCIONES:")
    print("="*60)
    print("1. Ve a la carpeta: app/static/uploads/")
    print("2. En 'leo/', copia ~20-50 fotos de tu rostro")
    print("3. En 'VACIO/', copia ~20-50 fotos de fondos sin rostro")
    print("4. Después de copiar las fotos, ejecuta el re-entrenamiento desde el dashboard")
    print("="*60)

if __name__ == '__main__':
    setup_original_classes()