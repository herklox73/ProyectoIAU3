# Proyecto: Implementación de una Aplicación de Control de Asistencia con Reconocimiento Facial y Visión por Computadora

## Descripción del Proyecto

El presente proyecto consiste en el desarrollo de **SmartAttend**, una aplicación web inteligente diseñada para automatizar el control de asistencia en entornos educativos mediante técnicas avanzadas de **Visión por Computadora** y **Deep Learning**.

La aplicación integra el framework **DeepFace** para la verificación de identidad facial en tiempo real, procesando flujos de video para detectar, alinear y reconocer rostros de estudiantes previamente registrados. El sistema permite la gestión de múltiples materias, validación de horarios y generación de reportes detallados, ofreciendo una solución tecnológica eficiente para sustituir los métodos tradicionales de lista manual.

Este desarrollo evidencia la aplicación práctica de algoritmos de **Machine Learning** (redes neuronales convolucionales pre-entrenadas como VGG-Face) y técnicas de procesamiento de imágenes para resolver la problemática de la gestión de asistencia, garantizando precisión, seguridad y optimización de tiempo en el aula.

## Requisitos Técnicos Implementados

El sistema cumple con los siguientes requerimientos técnicos y tecnológicos:

### 1. Modelo de Machine Learning
*   **Modelo**: VGG-Face (Visual Geometry Group).
*   **Librería**: DeepFace (interfaz para TensorFlow/Keras).
*   **Métrica de Similitud**: Distancia Coseno (Cosine Similarity) con umbral optimizado.
*   **Tipo**: Aprendizaje Supervisado (Verificación Facial One-to-Many).

### 2. Visión por Computadora
*   **Preprocesamiento**: Detección de rostros, alineación y normalización de imágenes.
*   **Captura**: Procesamiento de flujo de video en tiempo real desde webcam o dispositivo móvil.
*   **Herramientas**: OpenCV para manipulación de frames y DeepFace/RetinaFace para detección.

### 3. Stack Tecnológico
*   **Lenguaje**: Python 3.10+.
*   **Backend**: Flask (Microframework web).
*   **Base de Datos**: SQLite (Relacional) para gestión de estudiantes, materias y asistencias.
*   **Frontend**: HTML5, CSS3, JavaScript (Diseño responsivo y dinámico).
*   **Librerías Clave**: `deepface`, `opencv-python`, `tensorflow`, `flask`, `numpy`, `pandas`.

### 4. Funcionalidades de la Aplicación
*   **Registro Biométrico**: Captura y entrenamiento automático con muestras faciales del estudiante.
*   **Reconocimiento en Tiempo Real**: Identificación de estudiantes y registro automático de asistencia.
*   **Validación de Reglas de Negocio**: 
    *   Verificación de horarios de clase.
    *   Cálculo de estado (A Tiempo, Tarde, Muy Tarde).
    *   Bloqueo de registros fuera de horario.
*   **Gestión Académica**: Roles de Profesor y Estudiante con interfaces diferenciadas.
*   **Reportes**: Generación de informes en Excel y PDF con filtros por materia y fecha.

## Instrucciones de Instalación y Ejecución

Siga los siguientes pasos para desplegar el proyecto en un entorno local.

### Prerrequisitos
*   Python 3.10 o superior instalado.
*   Cámara web funcional.
*   Conexión a internet (para descarga inicial de modelos).

### Pasos de Instalación

1.  **Clonar el repositorio o descargar el código fuente.**
    ```bash
    git clone https://github.com/herklox73/ProyectoIAU3.git
    cd proyectoIAV2
    ```

2.  **Crear y activar un entorno virtual (Recomendado).**
    *   Windows:
        ```bash
        python -m venv .venv
        .\.venv\Scripts\Activate
        ```
    *   Linux/Mac:
        ```bash
        python3 -m venv .venv
        source .venv/bin/activate
        ```

3.  **Instalar dependencias.**
    ```bash
    pip install -r requirements.txt
    ```
    *Nota: Esto instalará Flask, DeepFace, TensorFlow, OpenCV y otras librerías necesarias.*

4.  **Inicializar la base de datos (si es la primera vez).**
    El sistema utiliza `database.db`. Si no existe, se creará automáticamente al iniciar, pero puede poblar las materias ejecutando:
    *(Este paso es opcional si ya cuenta con la base de datos configurada).*

### Ejecución del Sistema

1.  **Iniciar el servidor Flask.**
    ```bash
    python app.py
    ```

2.  **Acceder a la aplicación.**
    Abra su navegador web y vaya a:
    `http://localhost:5000`

## Estructura del Repositorio

El proyecto se organiza de la siguiente manera:

*   **app.py**: Archivo principal. Contiene la lógica del servidor, rutas API y controlador de reconocimiento.
*   **train_cnn.py**: Script para el re-entrenamiento o generación de representaciones (embeddings) de los rostros.
*   **database.db**: Archivo de base de datos SQLite.
*   **requirements.txt**: Lista de dependencias del proyecto.
*   **att_dataset/**: Directorio donde se almacenan las imágenes de los rostros registrados.
*   **templates/**: Archivos HTML de la interfaz de usuario (Vistas).
*   **static/**: Archivos CSS, JavaScript e imágenes estáticas.
*   **models/**: Almacenamiento de pesos de modelos pre-entrenados (si aplica).
*   **tools/**: Scripts de utilidad para mantenimiento (limpieza de caché, eliminación manual de estudiantes).

## Consideraciones Finales

Este proyecto demuestra la viabilidad de integrar tecnologías de Inteligencia Artificial en procesos administrativos cotidianos, mejorando la eficiencia y reduciendo el error humano. La arquitectura modular permite la escalabilidad y la incorporación de nuevos modelos de reconocimiento en el futuro.
