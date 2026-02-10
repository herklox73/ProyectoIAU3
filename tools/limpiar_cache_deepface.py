"""
Script para limpiar el caché de DeepFace
Esto fuerza a DeepFace a re-analizar todas las imágenes
"""
import os
import shutil
from pathlib import Path

ATT_DATASET = "att_dataset"

def limpiar_cache_deepface():
    """Elimina archivos .pkl de caché de DeepFace"""
    
    total_eliminados = 0
    
    print("=" * 60)
    print("LIMPIEZA DE CACHÉ DE DEEPFACE")
    print("=" * 60)
    
    # Buscar y eliminar archivos .pkl en att_dataset
    for pkl_file in Path(ATT_DATASET).rglob("*.pkl"):
        try:
            pkl_file.unlink()
            total_eliminados += 1
            print(f"  ✅ Eliminado: {pkl_file}")
        except Exception as e:
            print(f"  ❌ Error con {pkl_file}: {e}")
    
    # También limpiar representaciones en carpetas
    for folder in Path(ATT_DATASET).iterdir():
        if folder.is_dir():
            representations_file = folder / "representations_vgg_face.pkl"
            if representations_file.exists():
                try:
                    representations_file.unlink()
                    total_eliminados += 1
                    print(f"  ✅ Eliminado: {representations_file}")
                except Exception as e:
                    print(f"  ❌ Error: {e}")
    
    print("\n" + "=" * 60)
    print(f"✅ Total eliminado: {total_eliminados} archivos de caché")
    print("🎉 DeepFace re-analizará las imágenes en el próximo reconocimiento")
    print("=" * 60)

if __name__ == "__main__":
    if not os.path.exists(ATT_DATASET):
        print(f"❌ ERROR: No existe la carpeta '{ATT_DATASET}'")
        exit(1)
    
    limpiar_cache_deepface()
