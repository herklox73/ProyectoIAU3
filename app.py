from flask import Flask, render_template, request, jsonify, Response, send_from_directory, make_response, send_file
import cv2
import numpy as np
from tensorflow import keras
import sqlite3
from datetime import datetime
import os
import base64
from io import BytesIO
from PIL import Image
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)

# Configuración de seguridad
app.config['SECRET_KEY'] = 'smartattend-secret-key-change-in-production-2024'
serializer = URLSafeTimedSerializer(app.config['SECRET_KEY'])

# Configuración
from deepface import DeepFace
import logging

# Configuración tf/keras para reducir ruido
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

# Configuración
MODEL_PATH = "models/cnn_model.h5"
LABELS_PATH = "models/label_encoder.npy"
DB_PATH = "database.db"
ATT_DATASET_PATH = "att_dataset"
IMG_SIZE = (64, 64)

# ⚠️ UMBRAL DE CONFIANZA - ESTO ES CLAVE
CONFIDENCE_THRESHOLD = 0.75  # 75% mínimo (permite reconocimiento con accesorios)

# Cargar modelo
model = None
label_classes = None

def load_model():
    """Validación del entorno para DeepFace"""
    if not os.path.exists(ATT_DATASET_PATH):
        print(f"[ERROR] No existe la carpeta {ATT_DATASET_PATH}")
        return False
    print("[OK] Sistema DeepFace listo (usará att_dataset)")
    return True

load_model()

# Base de datos
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Tabla de estudiantes con validaciones únicas
    c.execute('''CREATE TABLE IF NOT EXISTS estudiantes
                 (id TEXT PRIMARY KEY,
                  nombre TEXT NOT NULL UNIQUE,
                  carrera TEXT NOT NULL,
                  semestre TEXT NOT NULL DEFAULT '6to Semestre',
                  fecha_registro TEXT NOT NULL,
                  CONSTRAINT unique_nombre UNIQUE(nombre))''')
    c.execute('''CREATE TABLE IF NOT EXISTS asistencias
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  estudiante_id TEXT NOT NULL,
                  fecha TEXT NOT NULL,
                  hora TEXT NOT NULL,
                  confianza REAL NOT NULL,
                  FOREIGN KEY(estudiante_id) REFERENCES estudiantes(id))''')
    # Crear índices para mejorar rendimiento
    c.execute('''CREATE INDEX IF NOT EXISTS idx_asistencias_fecha 
                 ON asistencias(fecha)''')
    c.execute('''CREATE INDEX IF NOT EXISTS idx_asistencias_estudiante 
                 ON asistencias(estudiante_id)''')
    conn.commit()
    conn.close()

init_db()

# Detector de rostros
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ============================================================
# FUNCIÓN DE RECONOCIMIENTO
# ============================================================
# FUNCIÓN DE RECONOCIMIENTO (DEEPFACE)
# ============================================================
def recognize_face(face_img):
    """
    Reconoce un rostro usando DeepFace
    Retorna: (id_estudiante, confianza, es_conocido)
    """
    try:
        # Guardar imagen temporal para DeepFace
        temp_img_path = "temp_face_rec.jpg"
        cv2.imwrite(temp_img_path, face_img)
        
        # Buscar en la base de datos de imágenes (att_dataset)
        # Usamos VGG-Face que es preciso y equilibrado
        # distance_metric="cosine" es el estándar para VGG-Face
        results = DeepFace.find(
            img_path=temp_img_path, 
            db_path=ATT_DATASET_PATH, 
            model_name="VGG-Face", 
            enforce_detection=False,
            distance_metric="cosine",
            silent=True
        )
        
        # Eliminar imagen temporal
        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)
            
        if len(results) > 0 and not results[0].empty:
            # Obtener el mejor resultado
            best_match = results[0].iloc[0]
            identity_path = best_match['identity']
            distance = best_match['distance']
            
            # Normalizar path para extraer el ID del estudiante (nombre de la carpeta)
            norm_path = identity_path.replace('\\', '/')
            student_id = norm_path.split('/')[-2]
            
            # El umbral para VGG-Face con coseno (Documentación oficial: 0.40 mejor, 0.60 aceptable)
            # Ajustado a 0.60 para máxima tolerancia en móviles (acepta ~40% confianza)
            threshold = 0.60
            
            # Calcular confianza (invertida de distancia)
            confidence = max(0, 1 - distance)
            
            if distance <= threshold:
                print(f"[OK] Reconocido por DeepFace: {student_id} (confianza: {confidence*100:.1f}%)")
                return student_id, confidence, True
            else:
                print(f"[INFO] Candidato {student_id} rechazado por baja confianza ({confidence*100:.1f}%)")
                return None, confidence, False
                
        return None, 0.0, False
        
    except Exception as e:
        print(f"[ERROR] Error en reconocimiento DeepFace: {e}")
        return None, 0.0, False

# Sistema de reconocimiento configurado

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
def get_client_ip():
    """Obtener la dirección IP real del cliente (considerando proxies)"""
    if request.headers.getlist("X-Forwarded-For"):
        ip = request.headers.getlist("X-Forwarded-For")[0].split(',')[0].strip()
    elif request.headers.get("X-Real-IP"):
        ip = request.headers.get("X-Real-IP")
    else:
        ip = request.remote_addr
    return ip if ip else "unknown"


# ============================================================
# RUTAS DE LA WEB
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/registro')
def registro():
    return render_template('registro.html')

@app.route('/registrar_estudiante')
def registrar_estudiante_page():
    return render_template('registrar_estudiante.html')

@app.route('/reportes')
def reportes():
    return render_template('reportes.html')

@app.route('/seleccionar_materia')
def seleccionar_materia():
    """Página para seleccionar la materia antes de registrar asistencia"""
    return render_template('seleccionar_materia.html')

@app.route('/seleccionar_materia_profesor')
def seleccionar_materia_profesor():
    """Página para seleccionar materia (modo profesor)"""
    return render_template('seleccionar_materia.html', modo='profesor')

# ============================================================
# API DE MATERIAS
# ============================================================
@app.route('/api/materias')
def api_materias():
    """Listar todas las materias activas"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, nombre FROM materias WHERE activa=1 ORDER BY nombre")
    materias = [{'id': row[0], 'nombre': row[1]} for row in c.fetchall()]
    conn.close()
    return jsonify(materias)

@app.route('/api/verify_profesor', methods=['POST'])
def api_verify_profesor():
    """Verificar clave del profesor"""
    try:
        data = request.get_json()
        clave = data.get('clave', '')
        # Clave simple para el profesor
        CLAVE_PROFESOR = '1234'
        if clave == CLAVE_PROFESOR:
            return jsonify({'success': True}), 200
        else:
            return jsonify({'error': 'Clave incorrecta'}), 403
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate_subject_token', methods=['POST'])
def api_generate_subject_token():
    """Generar token firmado para selección segura de materia"""
    try:
        data = request.get_json()
        materia_id = data.get('materia_id')
        modo = data.get('modo', 'estudiante')
        
        if not materia_id:
            return jsonify({'error': 'materia_id es requerido'}), 400
        
        # Generar token con validez de 30 minutos
        token_data = {
            'materia_id': materia_id,
            'modo': modo,
            'timestamp': datetime.now().isoformat()
        }
        token = serializer.dumps(token_data, salt='subject-selection')
        
        return jsonify({
            'success': True,
            'token': token
        }), 200
    except Exception as e:
        print(f"[ERROR] Error generando token: {e}")
        return jsonify({'error': str(e)}), 500


# ============================================================
# API DE HORARIOS Y VALIDACIÓN DE TARDANZA
# ============================================================
DIAS_SEMANA = ['LUNES', 'MARTES', 'MIERCOLES', 'JUEVES', 'VIERNES', 'SABADO', 'DOMINGO']

def get_dia_actual():
    """Obtener día de la semana en español"""
    dia_num = datetime.now().weekday()  # 0=Lunes, 6=Domingo
    return DIAS_SEMANA[dia_num]

def calcular_estado_asistencia(hora_inicio_str, hora_registro):
    """
    Calcular estado basado en la hora de llegada
    Returns: ('A_TIEMPO' | 'TARDE' | 'MUY_TARDE', minutos_diferencia)
    """
    hora_inicio = datetime.strptime(hora_inicio_str, "%H:%M")
    hora_reg = datetime.strptime(hora_registro.strftime("%H:%M"), "%H:%M")
    
    diferencia = (hora_reg - hora_inicio).total_seconds() / 60  # minutos
    
    if diferencia <= 10:
        return 'A_TIEMPO', int(diferencia) if diferencia > 0 else 0
    elif diferencia <= 20:
        return 'TARDE', int(diferencia)
    elif diferencia <= 30:
        return 'MUY_TARDE', int(diferencia)
    else:
        return 'BLOQUEADO', int(diferencia)

@app.route('/api/horario/<int:materia_id>')
def api_get_horario(materia_id):
    """Obtener horario de la materia para el día actual"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        dia_actual = get_dia_actual()
        hora_actual = datetime.now().strftime("%H:%M")
        
        # Buscar horario de hoy
        c.execute("""
            SELECT h.hora_inicio, h.hora_fin, h.aula, m.nombre
            FROM horarios h
            JOIN materias m ON h.materia_id = m.id
            WHERE h.materia_id = ? AND h.dia = ?
        """, (materia_id, dia_actual))
        
        horario = c.fetchone()
        conn.close()
        
        if not horario:
            return jsonify({
                'tiene_clase_hoy': False,
                'dia_actual': dia_actual,
                'mensaje': f'No hay clase de esta materia hoy ({dia_actual})'
            }), 200
        
        hora_inicio, hora_fin, aula, nombre_materia = horario
        
        # Calcular estado
        hora_inicio_dt = datetime.strptime(hora_inicio, "%H:%M")
        hora_actual_dt = datetime.strptime(hora_actual, "%H:%M")
        hora_fin_dt = datetime.strptime(hora_fin, "%H:%M")
        
        diferencia_inicio = (hora_inicio_dt - hora_actual_dt).total_seconds() / 60
        diferencia_fin = (hora_fin_dt - hora_actual_dt).total_seconds() / 60
        
        if diferencia_inicio > 0:
            # Aún no empieza
            estado = 'ESPERANDO'
            mensaje = f'Faltan {int(diferencia_inicio)} minutos para la clase'
        elif diferencia_fin < 0:
            # Ya terminó
            estado = 'FINALIZADA'
            mensaje = 'La clase ya terminó'
        else:
            # En horario
            estado = 'EN_CURSO'
            mensaje = 'La clase está en curso'
        
        return jsonify({
            'tiene_clase_hoy': True,
            'dia_actual': dia_actual,
            'materia': nombre_materia,
            'hora_inicio': hora_inicio,
            'hora_fin': hora_fin,
            'aula': aula,
            'hora_actual': hora_actual,
            'estado': estado,
            'mensaje': mensaje,
            'minutos_para_inicio': int(diferencia_inicio) if diferencia_inicio > 0 else 0
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Error obteniendo horario: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/horarios/materia/<int:materia_id>')
def api_get_horarios_materia(materia_id):
    """Obtener todos los horarios de una materia específica"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute("""
            SELECT dia, hora_inicio, hora_fin, aula
            FROM horarios
            WHERE materia_id = ?
            ORDER BY 
                CASE dia
                    WHEN 'LUNES' THEN 1
                    WHEN 'MARTES' THEN 2
                    WHEN 'MIERCOLES' THEN 3
                    WHEN 'JUEVES' THEN 4
                    WHEN 'VIERNES' THEN 5
                END,
                hora_inicio
        """, (materia_id,))
        
        horarios = []
        for row in c.fetchall():
            horarios.append({
                'dia': row[0],
                'hora_inicio': row[1],
                'hora_fin': row[2],
                'aula': row[3]
            })
        
        conn.close()
        return jsonify(horarios), 200
        
    except Exception as e:
        print(f"[ERROR] Error obteniendo horarios de materia: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================
# API DE RECONOCIMIENTO
# ============================================================
@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    """Endpoint principal para reconocimiento facial desde la web"""
    try:
        # No necesitamos verificar model con DeepFace ya que carga bajo demanda
        
        # Obtener imagen del request
        if 'image' not in request.files:
            return jsonify({'error': 'No se recibió imagen'}), 400
        
        file = request.files['image']
        
        # Convertir a OpenCV
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Imagen inválida'}), 400
        
        # Convertir a escala de grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # MEJORA: Ecualización de histograma para mejorar iluminación
        gray = cv2.equalizeHist(gray)
        
        # Detectar rostros
        # Ajuste de parámetros: scaleFactor 1.1 (más lento pero más preciso que 1.3)
        # minNeighbors 4 (balanceado)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        
        if len(faces) == 0:
            return jsonify({
                'error': 'No se detectó ningún rostro en la imagen. Intenta acercarte o mejorar la iluminación.'
            }), 400
        
        if len(faces) > 1:
            return jsonify({
                'error': 'Se detectaron múltiples rostros. Solo debe haber una persona en la imagen.'
            }), 400
        
        # Reconocer el rostro
        x, y, w, h = faces[0]
        # Para DeepFace es mejor pasar la imagen a color recortada (BGR)
        face_roi = img[y:y+h, x:x+w]
        student_id, confidence, is_known = recognize_face(face_roi)
        
        # Verificar si es desconocido
        if not is_known:
            return jsonify({
                'error': f'Persona no reconocida o confianza muy baja ({confidence*100:.1f}%). Asegúrate de estar registrado y de tener buena iluminación.',
                'confianza': float(confidence * 100),
                'umbral_requerido': CONFIDENCE_THRESHOLD * 100
            }), 403
        
        # Obtener datos del estudiante
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT nombre, carrera, semestre FROM estudiantes WHERE id=?", (student_id,))
        result = c.fetchone()
        
        if not result:
            conn.close()
            return jsonify({
                'error': 'Estudiante no encontrado en la base de datos'
            }), 404
        
        nombre, carrera, semestre = result
        
        # Validar token de materia y obtener materia_id de forma segura
        materia_id = None
        subject_token = request.form.get('subject_token', None)
        
        if subject_token:
            try:
                # Validar token (max 30 minutos de validez)
                token_data = serializer.loads(subject_token, salt='subject-selection', max_age=1800)
                materia_id = token_data.get('materia_id')
                print(f"[OK] Token validado: materia_id={materia_id}")
            except SignatureExpired:
                conn.close()
                return jsonify({'error': 'El token ha expirado. Por favor selecciona la materia nuevamente.'}), 403
            except BadSignature:
                conn.close()
                return jsonify({'error': 'Token inválido. Intento de falsificación detectado.'}), 403
            except Exception as e:
                print(f"[ERROR] Error validando token: {e}")
                conn.close()
                return jsonify({'error': 'Error validando token de materia'}), 400
        
        # Capturar IP del cliente
        client_ip = get_client_ip()
        print(f"[INFO] Asistencia desde IP: {client_ip}")

        # Variables de horario
        estado_asistencia = 'A_TIEMPO'
        info_horario = None
        
        # Validar horario si hay materia seleccionada
        if materia_id:
            dia_actual = get_dia_actual()
            c.execute("""
                SELECT hora_inicio, hora_fin, aula
                FROM horarios
                WHERE materia_id = ? AND dia = ?
            """, (materia_id, dia_actual))
            horario = c.fetchone()
            
            if horario:
                hora_inicio, hora_fin, aula = horario
                info_horario = {
                    'hora_inicio': hora_inicio,
                    'hora_fin': hora_fin,
                    'aula': aula
                }
                
                # Calcular estado de tardanza
                now = datetime.now()
                estado_asistencia, minutos_tarde = calcular_estado_asistencia(hora_inicio, now)
                print(f"[INFO] Estado asistencia: {estado_asistencia} ({minutos_tarde} min)")
        
        # Verificar si ya registró hoy EN ESTA MATERIA
        now = datetime.now()
        fecha_hoy = now.strftime("%Y-%m-%d")
        
        if materia_id:
            c.execute("""SELECT COUNT(*) FROM asistencias 
                         WHERE estudiante_id=? AND fecha=? AND materia_id=?""", 
                      (student_id, fecha_hoy, materia_id))
        else:
            c.execute("""SELECT COUNT(*) FROM asistencias 
                         WHERE estudiante_id=? AND fecha=? AND materia_id IS NULL""", 
                      (student_id, fecha_hoy))
        
        ya_registro = c.fetchone()[0] > 0
        
        # Registrar asistencia si es nuevo
        if not ya_registro:
            # Calcular porcentaje según estado
            porcentaje = 0
            if estado_asistencia == 'A_TIEMPO':
                porcentaje = 100
            elif estado_asistencia == 'TARDE':
                porcentaje = 80
            elif estado_asistencia == 'MUY_TARDE':
                porcentaje = 50
            else:
                # Bloquear si es demasiado tarde
                conn.close()
                return jsonify({
                    'error': 'Ya no se permite el registro (clase finalizada o demasiado tarde)',
                    'estado': estado_asistencia
                }), 403

            hora = now.strftime("%H:%M:%S")
            c.execute("""INSERT INTO asistencias (estudiante_id, fecha, hora, confianza, materia_id, ip_address, estado, porcentaje)
                         VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", 
                      (student_id, fecha_hoy, hora, confidence, materia_id, client_ip, estado_asistencia, porcentaje))
            conn.commit()
        
        # Obtener nombre de la materia si existe
        nombre_materia = None
        if materia_id:
            c.execute("SELECT nombre FROM materias WHERE id=?", (materia_id,))
            mat_result = c.fetchone()
            if mat_result:
                nombre_materia = mat_result[0]
        
        conn.close()
        
        return jsonify({
            'success': True,
            'codigo': student_id,
            'nombre': nombre,
            'carrera': carrera,
            'semestre': semestre,
            'confianza': float(confidence * 100),
            'nuevo_registro': not ya_registro,
            'fecha': fecha_hoy,
            'hora': now.strftime("%H:%M:%S"),
            'materia': nombre_materia,
            'estado': estado_asistencia,
            'horario': info_horario
        }), 200
        
    except Exception as e:
        print(f"Error en api_recognize: {e}")
        return jsonify({
            'error': f'Error del servidor: {str(e)}'
        }), 500

# ============================================================
# API DE ESTADÍSTICAS
# ============================================================
@app.route('/api/students')
def api_students():
    """Listar estudiantes registrados"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, nombre, carrera, semestre FROM estudiantes ORDER BY nombre")
    students = [{'id': row[0], 'nombre': row[1], 'carrera': row[2], 'semestre': row[3]} 
                for row in c.fetchall()]
    conn.close()
    return jsonify(students)


@app.route('/api/attendance/today')
def api_attendance_today():
    """Obtener asistencias con filtros opcionales"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Obtener parámetros de filtro
    estudiante_id = request.args.get('estudiante_id')
    materia_id = request.args.get('materia_id')
    mes = request.args.get('mes')  # 1-12
    anio = request.args.get('anio')  # 2024
    fecha_inicio = request.args.get('fecha_inicio')
    fecha_fin = request.args.get('fecha_fin')
    
    # Construir query dinámicamente
    query = """SELECT e.nombre, e.carrera, a.hora, a.confianza, a.ip_address, a.estado, a.porcentaje
               FROM asistencias a
               JOIN estudiantes e ON a.estudiante_id = e.id
               WHERE 1=1"""
    params = []
    
    # Aplicar filtros
    if estudiante_id:
        query += " AND a.estudiante_id = ?"
        params.append(estudiante_id)
        
    if materia_id:
        query += " AND a.materia_id = ?"
        params.append(materia_id)
    
    if mes and anio:
        query += " AND strftime('%m', a.fecha) = ? AND strftime('%Y', a.fecha) = ?"
        params.append(str(mes).zfill(2))
        params.append(anio)
    elif fecha_inicio and fecha_fin:
        query += " AND a.fecha BETWEEN ? AND ?"
        params.append(fecha_inicio)
        params.append(fecha_fin)
    elif not (mes or anio or fecha_inicio or fecha_fin):
        # Si no hay filtros de fecha, mostrar solo hoy
        today = datetime.now().strftime("%Y-%m-%d")
        query += " AND a.fecha = ?"
        params.append(today)
    
    query += " ORDER BY a.fecha DESC, a.hora DESC"
    
    c.execute(query, params)
    rows = c.fetchall()
    
    attendance = []
    for row in rows:
        # Convertir confianza de bytes a float si es necesario
        confianza = row[3]
        if isinstance(confianza, bytes):
            import struct
            confianza = struct.unpack('f', confianza)[0]
        else:
            confianza = float(confianza)
        
        attendance.append({
            'nombre': row[0], 
            'carrera': row[1],
            'hora': row[2], 
            'confianza': f"{confianza*100:.1f}%",
            'ip': row[4] if row[4] else 'No registrado',
            'estado': row[5] if row[5] else 'A_TIEMPO',
            'porcentaje': row[6] if len(row) > 6 else 100
        })
    conn.close()
    return jsonify(attendance)

@app.route('/api/stats')
def api_stats():
    """Estadísticas generales"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Total estudiantes
    c.execute("SELECT COUNT(*) FROM estudiantes")
    total_students = c.fetchone()[0]
    
    # Asistencias hoy
    today = datetime.now().strftime("%Y-%m-%d")
    c.execute("SELECT COUNT(*) FROM asistencias WHERE fecha=?", (today,))
    today_attendance = c.fetchone()[0]
    
    # Total asistencias
    c.execute("SELECT COUNT(*) FROM asistencias")
    total_attendance = c.fetchone()[0]
    
    conn.close()
    
    return jsonify({
        'total_estudiantes': total_students,
        'asistencias_hoy': today_attendance,
        'total_asistencias': total_attendance,
        'modelo_cargado': model is not None
    })

# ============================================================
# API DE EXPORTACIÓN
# ============================================================
@app.route('/api/export/excel')
def api_export_excel():
    """Exportar todas las asistencias a Excel"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Obtener todas las asistencias con detalles
        c.execute("""
            SELECT 
                e.nombre,
                e.id as codigo,
                e.carrera,
                e.semestre,
                a.fecha,
                a.hora,
                m.nombre as materia,
                a.ip_address,
                a.confianza
            FROM asistencias a
            JOIN estudiantes e ON a.estudiante_id = e.id
            LEFT JOIN materias m ON a.materia_id = m.id
            ORDER BY a.fecha DESC, a.hora DESC
        """)
        rows = c.fetchall()
        conn.close()
        
        # Crear archivo Excel
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Asistencias"
        
        # Encabezados con estilo
        headers = ['Nombre', 'Código', 'Carrera', 'Semestre', 'Fecha', 'Hora', 'Materia', 'IP', 'Confianza']
        ws.append(headers)
        
        # Estilo para encabezados
        header_fill = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # Agregar datos
        for row in rows:
            nombre, codigo, carrera, semestre, fecha, hora, materia, ip, confianza = row
            
            if isinstance(confianza, bytes):
                import struct
                confianza = struct.unpack('f', confianza)[0]
            else:
                confianza = float(confianza)
            
            ws.append([
                nombre,
                codigo,
                carrera,
                semestre,
                fecha,
                hora,
                materia if materia else 'Sin materia',
                ip if ip else 'No registrado',
                f"{confianza*100:.1f}%"
            ])
        
        # Ajustar anchos de columna
        for column in ws.columns:
            max_length = 0
            column = [cell for cell in column]
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = (max_length + 2)
            ws.column_dimensions[column[0].column_letter].width = adjusted_width
        
        # Guardar en memoria
        output = BytesIO()
        wb.save(output)
        output.seek(0)
        
        # Crear respuesta
        response = make_response(output.getvalue())
        response.headers['Content-Disposition'] = f'attachment; filename=asistencias_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
        response.headers['Content-Type'] = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        
        return response
        
    except Exception as e:
        print(f"[ERROR] Error exportando Excel: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/export/pdf')
def api_export_pdf():
    """Exportar todas las asistencias a PDF"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Obtener todas las asistencias con detalles
        c.execute("""
            SELECT 
                e.nombre,
                e.id as codigo,
                e.carrera,
                a.fecha,
                a.hora,
                m.nombre as materia,
                a.ip_address,
                a.confianza
            FROM asistencias a
            JOIN estudiantes e ON a.estudiante_id = e.id
            LEFT JOIN materias m ON a.materia_id = m.id
            ORDER BY a.fecha DESC, a.hora DESC
        """)
        rows = c.fetchall()
        conn.close()
        
        # Crear PDF
        output = BytesIO()
        doc = SimpleDocTemplate(output, pagesize=letter)
        elements = []
        styles = getSampleStyleSheet()
        
        # Título
        title = Paragraph("<b>Reporte de Asistencias - SmartAttend</b>", styles['Title'])
        elements.append(title)
        elements.append(Spacer(1, 0.3*inch))
        
        # Fecha del reporte
        date_text = Paragraph(f"Generado el: {datetime.now().strftime('%d/%m/%Y %H:%M')}", styles['Normal'])
        elements.append(date_text)
        elements.append(Spacer(1, 0.3*inch))
        
        # Datos de la tabla
        data = [['Nombre', 'Código', 'Carrera', 'Fecha', 'Hora', 'Materia', 'IP', 'Conf.']]
        
        for row in rows:
            nombre, codigo, carrera, fecha, hora, materia, ip, confianza = row
            
            if isinstance(confianza, bytes):
                import struct
                confianza = struct.unpack('f', confianza)[0]
            else:
                confianza = float(confianza)
            
            data.append([
                nombre[:20],  # Limitar longitud
                codigo,
                carrera[:15],
                fecha,
                hora,
                (materia[:12] if materia else 'N/A'),
                ip if ip else 'N/A',
                f"{confianza*100:.0f}%"
            ])
        
        # Crear tabla
        table = Table(data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4F81BD')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
        ]))
        
        elements.append(table)
        doc.build(elements)
        
        output.seek(0)
        
        # Crear respuesta
        response = make_response(output.getvalue())
        response.headers['Content-Disposition'] = f'attachment; filename=asistencias_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
        response.headers['Content-Type'] = 'application/pdf'
        
        return response
        
    except Exception as e:
        print(f"[ERROR] Error exportando PDF: {e}")
        return jsonify({'error': str(e)}), 500


# ============================================================
# API DE VALIDACIÓN
# ============================================================
@app.route('/api/check_duplicate', methods=['POST'])
def api_check_duplicate():
    """Verificar si existe un estudiante con el mismo ID o nombre"""
    try:
        data = request.get_json()
        student_id = data.get('id', '').strip()
        nombre = data.get('nombre', '').strip()
        
        if not student_id or not nombre:
            return jsonify({'error': 'ID y nombre son requeridos'}), 400
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Verificar ID duplicado
        c.execute("SELECT COUNT(*) FROM estudiantes WHERE id=?", (student_id,))
        id_exists = c.fetchone()[0] > 0
        
        # Verificar nombre duplicado
        c.execute("SELECT COUNT(*) FROM estudiantes WHERE LOWER(nombre)=LOWER(?)", (nombre,))
        nombre_exists = c.fetchone()[0] > 0
        
        conn.close()
        
        return jsonify({
            'id_exists': id_exists,
            'nombre_exists': nombre_exists,
            'is_duplicate': id_exists or nombre_exists
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Error en check_duplicate: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================
# API DE REGISTRO DE ESTUDIANTES
# ============================================================
@app.route('/api/registrar_estudiante', methods=['POST'])
def api_registrar_estudiante():
    """Registrar un nuevo estudiante con sus im\u00e1genes faciales"""
    try:
        nombre = request.form.get('nombre', '').strip()
        codigo = request.form.get('codigo', '').strip()
        carrera = request.form.get('carrera', '').strip()
        semestre = request.form.get('semestre', '6to Semestre').strip()
        
        if not nombre or not codigo or not carrera:
            return jsonify({'error': 'Todos los campos son requeridos'}), 400
        
        # Verificar duplicados
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute("SELECT COUNT(*) FROM estudiantes WHERE id=?", (codigo,))
        if c.fetchone()[0] > 0:
            conn.close()
            return jsonify({'error': f'El c\u00f3digo {codigo} ya est\u00e1 registrado'}), 400
        
        c.execute("SELECT COUNT(*) FROM estudiantes WHERE LOWER(nombre)=LOWER(?)", (nombre,))
        if c.fetchone()[0] > 0:
            conn.close()
            return jsonify({'error': f'El nombre {nombre} ya est\u00e1 registrado'}), 400
        
        # Guardar en base de datos
        fecha_registro = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.execute("""INSERT INTO estudiantes (id, nombre, carrera, semestre, fecha_registro)
                     VALUES (?, ?, ?, ?, ?)""", 
                  (codigo, nombre, carrera, semestre, fecha_registro))
        conn.commit()
        conn.close()
        
        # Crear directorio para im\u00e1genes
        student_dir = os.path.join('att_dataset', codigo)
        os.makedirs(student_dir, exist_ok=True)
        
        # Guardar im\u00e1genes
        images = request.files.getlist('images')
        if len(images) == 0:
            return jsonify({'error': 'No se recibieron im\u00e1genes'}), 400
        
        for idx, image_file in enumerate(images):
            if image_file:
                # Convertir a escala de grises
                img_bytes = image_file.read()
                nparr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # IMPORTANTE: Detectar y recortar solo el rostro
                faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(50, 50))
                
                if len(faces) > 0:
                    # Usar el rostro más grande (el principal)
                    if len(faces) > 1:
                        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                    
                    x, y, w, h = faces[0]
                    # Recortar solo la región del rostro
                    face_roi = gray[y:y+h, x:x+w]
                    
                    # Redimensionar a tamaño estándar (similar al dataset AT&T)
                    face_resized = cv2.resize(face_roi, (92, 112))
                    
                    # Guardar en ambos formatos
                    # PGM para entrenamiento (más eficiente)
                    pgm_path = os.path.join(student_dir, f'{idx+1}.pgm')
                    cv2.imwrite(pgm_path, face_resized)
                    
                    # PNG para visualización fácil
                    png_path = os.path.join(student_dir, f'{idx+1}.png')
                    cv2.imwrite(png_path, face_resized)
                else:
                    print(f"[WARNING] No se detectó rostro en imagen {idx+1}, omitiendo...")
        
        print(f"[OK] Estudiante {nombre} ({codigo}) registrado con {len(images)} im\u00e1genes")
        
        return jsonify({
            'success': True,
            'message': f'Estudiante {nombre} registrado correctamente',
            'codigo': codigo,
            'imagenes': len(images)
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Error en registrar_estudiante: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/reentrenar_modelo', methods=['POST'])
def api_reentrenar_modelo():
    """Reentrenar el modelo despu\u00e9s de registrar un estudiante"""
    import subprocess
    try:
        print("[INFO] Iniciando reentrenamiento del modelo...")
        result = subprocess.run(
            ["python", "train_cnn.py", "--silent"], 
            check=True,
            capture_output=True,
            text=True,
            cwd=os.getcwd()
        )
        
        # Recargar modelo
        load_model()
        
        print("[OK] Modelo reentrenado y recargado")
        
        return jsonify({
            'success': True, 
            'message': 'Modelo reentrenado correctamente'
        }), 200
        
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error en entrenamiento: {e.stderr}")
        return jsonify({
            'success': False, 
            'error': f'Error en entrenamiento: {e.stderr}'
        }), 500
    except Exception as e:
        print(f"[ERROR] Error inesperado: {e}")
        return jsonify({
            'success': False, 
            'error': str(e)
        }), 500

# ============================================================
# REENTRENAR MODELO
# ============================================================
@app.route('/api/retrain', methods=['POST'])
def api_retrain():
    """Reentrenar el modelo"""
    import subprocess
    try:
        result = subprocess.run(
            ["python", "train_cnn.py", "--silent"], 
            check=True,
            capture_output=True,
            text=True
        )
        load_model()
        return jsonify({
            'success': True, 
            'message': 'Modelo reentrenado correctamente'
        })
    except subprocess.CalledProcessError as e:
        return jsonify({
            'success': False, 
            'error': f'Error en entrenamiento: {e.stderr}'
        }), 500
    except Exception as e:
        return jsonify({
            'success': False, 
            'error': str(e)
        }), 500

# ============================================================
# EXPORTACIÓN DE REPORTES (CON FILTROS)
# ============================================================
@app.route('/api/export/excel')
def export_excel():
    """Exportar asistencias a Excel respetando filtros"""
    try:
        from openpyxl import Workbook
        import io
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Obtener filtros
        estudiante_id = request.args.get('estudiante_id')
        materia_id = request.args.get('materia_id')
        fecha_inicio = request.args.get('fecha_inicio')
        fecha_fin = request.args.get('fecha_fin')
        
        # Construir query con filtros
        query = """
            SELECT e.nombre, e.id, e.carrera, e.semestre, a.fecha, a.hora, 
                   m.nombre as materia, a.ip_address, a.estado
            FROM asistencias a
            JOIN estudiantes e ON a.estudiante_id = e.id
            LEFT JOIN materias m ON a.materia_id = m.id
            WHERE 1=1
        """
        params = []
        
        if estudiante_id:
            query += " AND a.estudiante_id = ?"
            params.append(estudiante_id)
        if materia_id:
            query += " AND a.materia_id = ?"
            params.append(materia_id)
        if fecha_inicio and fecha_fin:
            query += " AND a.fecha BETWEEN ? AND ?"
            params.append(fecha_inicio)
            params.append(fecha_fin)
        elif not fecha_inicio and not fecha_fin:
            # Si no hay filtros de fecha, usar hoy
            today = datetime.now().strftime("%Y-%m-%d")
            query += " AND a.fecha = ?"
            params.append(today)
            
        query += " ORDER BY a.fecha DESC, a.hora DESC"
        
        c.execute(query, params)
        rows = c.fetchall()
        
        # Crear Excel
        wb = Workbook()
        ws = wb.active
        ws.title = "Asistencias"
        
        # Headers
        ws.append(['Nombre', 'Código', 'Carrera', 'Semestre', 'Fecha', 'Hora', 'Materia', 'IP', 'Estado', '% Asistencia'])
        
        for row in rows:
            nombre, codigo, carrera, semestre, fecha, hora, materia, ip, estado = row
            estado_texto = {'A_TIEMPO': 'A tiempo', 'TARDE': 'Tarde', 'MUY_TARDE': 'Muy tarde', 'BLOQUEADO': 'Bloqueado'}.get(estado, '-')
            
            # Calcular porcentaje (misma lógica que frontend)
            porcentaje = 0
            if estado == 'A_TIEMPO': porcentaje = 100
            elif estado == 'TARDE': porcentaje = 80
            elif estado == 'MUY_TARDE': porcentaje = 50
            
            ws.append([nombre, codigo, carrera, semestre, fecha, hora, materia or 'Sin materia', ip or 'N/A', estado_texto, f"{porcentaje}%"])
        
        # Guardar en memoria
        output = io.BytesIO()
        wb.save(output)
        output.seek(0)
        
        conn.close()
        return send_file(output, download_name='asistencias.xlsx', as_attachment=True, mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    
    except Exception as e:
        print(f"[ERROR] Error exportando Excel: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/export/pdf')
def export_pdf():
    """Exportar asistencias a PDF respetando filtros"""
    try:
        from reportlab.lib.pagesizes import letter, A4
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib import colors
        import io
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Obtener filtros (mismo código que Excel)
        estudiante_id = request.args.get('estudiante_id')
        materia_id = request.args.get('materia_id')
        fecha_inicio = request.args.get('fecha_inicio')
        fecha_fin = request.args.get('fecha_fin')
        
        query = """
            SELECT e.nombre, e.id, a.fecha, a.hora, m.nombre as materia, a.estado
            FROM asistencias a
            JOIN estudiantes e ON a.estudiante_id = e.id
            LEFT JOIN materias m ON a.materia_id = m.id
            WHERE 1=1
        """
        params = []
        
        if estudiante_id:
            query += " AND a.estudiante_id = ?"
            params.append(estudiante_id)
        if materia_id:
            query += " AND a.materia_id = ?"
            params.append(materia_id)
        if fecha_inicio and fecha_fin:
            query += " AND a.fecha BETWEEN ? AND ?"
            params.append(fecha_inicio)
            params.append(fecha_fin)
        elif not fecha_inicio and not fecha_fin:
            today = datetime.now().strftime("%Y-%m-%d")
            query += " AND a.fecha = ?"
            params.append(today)
            
        query += " ORDER BY a.fecha DESC, a.hora DESC"
        
        c.execute(query, params)
        rows = c.fetchall()
        
        # Crear PDF
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        elements = []
        
        # Título
        styles = getSampleStyleSheet()
        elements.append(Paragraph("Reporte de Asistencias", styles['Title']))
        
        # Tabla
        data = [['Nombre', 'Código', 'Fecha', 'Hora', 'Materia', 'Estado', '%']]
        for row in rows:
            nombre, codigo, fecha, hora, materia, estado = row
            estado_texto = {'A_TIEMPO': 'A tiempo', 'TARDE': 'Tarde', 'MUY_TARDE': 'Muy tarde', 'BLOQUEADO': 'Bloqueado'}.get(estado, '-')
            
            # Calcular porcentaje (misma lógica que frontend)
            porcentaje = 0
            if estado == 'A_TIEMPO': porcentaje = 100
            elif estado == 'TARDE': porcentaje = 80
            elif estado == 'MUY_TARDE': porcentaje = 50
            
            data.append([nombre, str(codigo), fecha, hora, materia or 'Sin materia', estado_texto, f"{porcentaje}%"])
        
        table = Table(data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        elements.append(table)
        doc.build(elements)
        
        buffer.seek(0)
        conn.close()
        return send_file(buffer, download_name='asistencias.pdf', as_attachment=True, mimetype='application/pdf')
    
    except Exception as e:
        print(f"[ERROR] Error exportando PDF: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
  
    
    app.run(debug=True, host='0.0.0.0', port=5000)