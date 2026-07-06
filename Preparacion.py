import cv2
import os
from datetime import datetime
from flask import Flask, render_template, Response

app = Flask(__name__)

# 1. Cargar el detector de rostros de OpenCV (Haar Cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Inicializar la cámara (0 es la webcam integrada de tu laptop)
camera = cv2.VideoCapture(0)

def registrar_asistencia(id_persona):
    """Función para registrar la asistencia en el archivo CSV"""
    archivo_csv = 'asistencia.csv'
    fecha_hora_actual = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Si el archivo no existe, lo crea con la cabecera
    if not os.path.exists(archivo_csv):
        with open(archivo_csv, 'w') as f:
            f.write("ID,Fecha_Hora\n")
            
    # Guarda el registro añadiendo una nueva línea
    with open(archivo_csv, 'a') as f:
        f.write(f"{id_persona},{fecha_hora_actual}\n")

def generar_frames():
    while True:
        # Leer el fotograma actual de la webcam
        success, frame = camera.read()
        if not success:
            break
        
        # Convertir a escala de grises para que el detector funcione más rápido
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detectar rostros
        rostros = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # Procesar cada rostro detectado
        for id_deteccion, (x, y, w, h) in enumerate(rostros):
            # Dibuja el rectángulo verde alrededor del rostro
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Añade el texto con el ID de la persona
            cv2.putText(frame, f"Persona {id_deteccion + 1}", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Registrar asistencia en el CSV
            registrar_asistencia(id_deteccion + 1)

        # Convertir el fotograma procesado a formato JPG (.jpg)
        ret, buffer = cv2.imencode('.jpg', frame)
        
        # Si hay un fallo al codificar el frame, salta al siguiente (aquí el continue ya no da error)
        if not ret:
            continue
            
        # Transformar el buffer a bytes para transmitirlo
        frame_bytes = buffer.tobytes()

        # Retornar los bytes en formato de streaming continuo
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Ruta principal: Muestra la interfaz web index.html
@app.route('/')
def index():
    # Recuerda que ya tienes la carpeta renombrada como "templates"
    return render_template('index.html')

# Ruta del video: Envía la señal en vivo de la cámara al tag <img> del HTML
@app.route('/video_feed')
def video_feed():
    return Response(generar_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Corre el servidor local en el puerto 5000 con el modo de depuración activo
    app.run(debug=True)