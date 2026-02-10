"""
Script para eliminar un estudiante del sistema
"""

import sqlite3
import os
import shutil

DB_PATH = "database.db"

def listar_estudiantes():
    """Mostrar todos los estudiantes registrados"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, nombre, carrera FROM estudiantes ORDER BY id")
    estudiantes = c.fetchall()
    conn.close()
    
    if not estudiantes:
        print("[INFO] No hay estudiantes registrados")
        return []
    
    print("\n" + "=" * 60)
    print("ESTUDIANTES REGISTRADOS")
    print("=" * 60)
    for i, (id, nombre, carrera) in enumerate(estudiantes, 1):
        print(f"{i}. ID: {id} | Nombre: {nombre} | Carrera: {carrera}")
    print("=" * 60 + "\n")
    
    return estudiantes

def eliminar_estudiante(student_id):
    """Eliminar un estudiante del sistema"""
    print(f"\n[INFO] Eliminando estudiante {student_id}...")
    
    # 1. Eliminar de la base de datos
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Verificar que existe
    c.execute("SELECT nombre FROM estudiantes WHERE id=?", (student_id,))
    result = c.fetchone()
    
    if not result:
        print(f"[ERROR] No se encontró estudiante con ID: {student_id}")
        conn.close()
        return False
    
    nombre = result[0]
    
    # Eliminar asistencias
    c.execute("DELETE FROM asistencias WHERE estudiante_id=?", (student_id,))
    asistencias_eliminadas = c.rowcount
    
    # Eliminar estudiante
    c.execute("DELETE FROM estudiantes WHERE id=?", (student_id,))
    
    conn.commit()
    conn.close()
    
    print(f"[OK] Eliminado de BD: {nombre}")
    print(f"[OK] Asistencias eliminadas: {asistencias_eliminadas}")
    
    # 2. Eliminar carpeta de imágenes
    dataset_path = os.path.join('att_dataset', student_id)
    if os.path.exists(dataset_path):
        shutil.rmtree(dataset_path)
        print(f"[OK] Carpeta eliminada: {dataset_path}")
    else:
        print(f"[WARNING] No se encontró carpeta: {dataset_path}")
    
    print(f"\n[SUCCESS] Estudiante {student_id} eliminado completamente")
    print("[INFO] Recuerda reentrenar el modelo ejecutando: python train_cnn.py")
    
    return True

def main():
    print("\n" + "=" * 60)
    print("ELIMINAR ESTUDIANTE DEL SISTEMA")
    print("=" * 60)
    
    estudiantes = listar_estudiantes()
    
    if not estudiantes:
        return
    
    # Pedir ID del estudiante
    student_id = input("\nIngresa el ID del estudiante a eliminar (o 'q' para salir): ").strip()
    
    if student_id.lower() == 'q':
        print("[INFO] Operación cancelada")
        return
    
    # Confirmar
    confirmacion = input(f"\n¿Estás seguro de eliminar al estudiante {student_id}? (s/n): ").strip().lower()
    
    if confirmacion == 's':
        if eliminar_estudiante(student_id):
            # Preguntar si quiere reentrenar
            reentrenar = input("\n¿Deseas reentrenar el modelo ahora? (s/n): ").strip().lower()
            if reentrenar == 's':
                print("\n[INFO] Reentrenando modelo...")
                import subprocess
                subprocess.run(["python", "train_cnn.py"])
    else:
        print("[INFO] Operación cancelada")

if __name__ == "__main__":
    main()
