import os
import sys
import io
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import to_categorical
import matplotlib
matplotlib.use('Agg')

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

SILENT_MODE = '--silent' in sys.argv

def print_info(message):
    if not SILENT_MODE:
        try:
            print(message)
        except:
            pass

print_info("=" * 60)
print_info("ENTRENAMIENTO CNN CON DETECCIÓN DE DESCONOCIDOS")
print_info("=" * 60)

os.makedirs("models", exist_ok=True)

IMG_SIZE = (64, 64)
MODEL_PATH = "models/cnn_model.h5"
LABELS_PATH = "models/label_encoder.npy"

# ============================================================
# CARGAR DATOS DE att_dataset
# ============================================================
print_info("\n[INFO] Cargando att_dataset...")

images = []
labels = []

if not os.path.exists('att_dataset'):
    print_info("[ERROR] att_dataset no existe")
    exit(1)

# Aceptar cualquier carpeta como ID de estudiante (no solo las que empiezan con 's')
folders = sorted([f for f in os.listdir('att_dataset') 
                  if os.path.isdir(os.path.join('att_dataset', f))])

if not folders:
    print_info("[ERROR] No hay estudiantes registrados")
    exit(1)

for folder in folders:
    folder_path = os.path.join('att_dataset', folder)
    count = 0
    for img_file in os.listdir(folder_path):
        if img_file.endswith('.pgm'):
            img_path = os.path.join(folder_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, IMG_SIZE)
                images.append(img)
                labels.append(folder)
                count += 1
    print_info(f"  • {folder}: {count} imágenes")

if len(images) == 0:
    print_info("[ERROR] No hay imágenes en att_dataset")
    exit(1)

print_info(f"\n[OK] Total: {len(images)} imágenes de {len(set(labels))} estudiantes")

# ============================================================
# AUMENTAR DATOS (Data Augmentation)
# ============================================================
print_info("\n[INFO] Aumentando datos para mejor generalización...")

def augment_image(img):
    """Genera variaciones de la imagen"""
    augmented = []
    
    # Original
    augmented.append(img)
    
    # Flip horizontal
    augmented.append(cv2.flip(img, 1))
    
    # Rotaciones pequeñas
    for angle in [-10, 10]:
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        rotated = cv2.warpAffine(img, M, (w, h))
        augmented.append(rotated)
    
    # Ajustes de brillo
    bright = np.clip(img * 1.2, 0, 255).astype(np.uint8)
    dark = np.clip(img * 0.8, 0, 255).astype(np.uint8)
    augmented.append(bright)
    augmented.append(dark)
    
    return augmented

images_augmented = []
labels_augmented = []

for img, label in zip(images, labels):
    aug_imgs = augment_image(img)
    images_augmented.extend(aug_imgs)
    labels_augmented.extend([label] * len(aug_imgs))

print_info(f"[OK] Datos aumentados: {len(images)} -> {len(images_augmented)} imágenes")

# ============================================================
# PREPARAR DATOS
# ============================================================
X = np.array(images_augmented) / 255.0
X = np.expand_dims(X, axis=-1)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(labels_augmented)
y = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y_encoded
)

# ============================================================
# CREAR MODELO MEJORADO
# ============================================================
print_info("\n[INFO] Creando modelo CNN mejorado...")

model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),
    
    # Bloque 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Bloque 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Bloque 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Clasificador
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(len(label_encoder.classes_), activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ============================================================
# ENTRENAR
# ============================================================
print_info(f"\n[INFO] Entrenando ({len(X_train)} imágenes, 50 épocas)...")

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=0.00001
)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, reduce_lr],
    verbose=0 if SILENT_MODE else 1
)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print_info(f"\n[OK] Precisión final: {test_acc*100:.2f}%")

# ============================================================
# GUARDAR MÉTRICAS Y GRÁFICAS
# ============================================================
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

# Gráfica de Precisión
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Precisión del Modelo')
plt.xlabel('Época')
plt.ylabel('Precisión')
plt.legend()

# Gráfica de Pérdida
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Pérdida del Modelo')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()

plt.tight_layout()
plt.savefig('models/training_history.png')
print_info("\n[OK] Gráficas de entrenamiento guardadas en models/training_history.png")

# ============================================================
# GUARDAR MODELO
# ============================================================
model.save(MODEL_PATH)
np.save(LABELS_PATH, label_encoder.classes_)

print_info(f"\n[SUCCESS] ENTRENAMIENTO COMPLETADO")
print_info(f"   - Estudiantes: {', '.join(label_encoder.classes_)}")
print_info(f"   - Precisión: {test_acc*100:.2f}%")
print_info(f"   - Modelo: {MODEL_PATH}")
print_info(f"\n[INFO] IMPORTANTE: El modelo usa UMBRAL DE CONFIANZA")
print_info(f"   Si confianza < 70%, se marca como 'DESCONOCIDO'")
print_info("=" * 60)

# ============================================================
# SINCRONIZAR CON BASE DE DATOS
# ============================================================
print_info("\n[INFO] Sincronizando con base de datos...")
try:
    import sqlite3
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    
    # Obtener estudiantes de la BD
    c.execute("SELECT id, nombre FROM estudiantes ORDER BY id")
    db_students = c.fetchall()
    
    print_info(f"[OK] Estudiantes en BD: {len(db_students)}")
    print_info(f"[OK] Estudiantes en modelo: {len(label_encoder.classes_)}")
    
    # Verificar sincronización
    model_ids = set(label_encoder.classes_)
    db_ids = set([s[0] for s in db_students])
    
    if model_ids == db_ids:
        print_info("[OK] Modelo y BD están sincronizados")
    else:
        print_info("[WARNING] Modelo y BD NO están sincronizados:")
        only_model = model_ids - db_ids
        only_db = db_ids - model_ids
        if only_model:
            print_info(f"  - Solo en modelo: {only_model}")
        if only_db:
            print_info(f"  - Solo en BD: {only_db}")
    
    conn.close()
except Exception as e:
    print_info(f"[WARNING] No se pudo verificar sincronización con BD: {e}")

print_info("=" * 60)