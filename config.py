"""Configuración central de IODES AI.

Todos los hiperparámetros viven aquí para no repetirlos en cada script.
Si cambias D_MODEL o BLOCK_SIZE tienes que volver a correr paso3 (el modelo
cambia de forma) y después paso4.
"""
from pathlib import Path

BASE = Path(__file__).resolve().parent


def buscar_archivo(nombre):
    """Devuelve la ruta de `nombre` dentro de la carpeta del proyecto.

    Ignora mayúsculas/minúsculas, así `Datos.txt` y `datos.txt` funcionan igual
    en Windows, macOS y Linux.
    """
    ruta = BASE / nombre
    if ruta.exists():
        return ruta
    for p in BASE.iterdir():
        if p.name.lower() == nombre.lower():
            return p
    return ruta


# --- Formato de chat:  «pregunta»respuesta§ ---------------------------------
INICIO, SEP, FIN = "«", "»", "§"

# --- Modelo ------------------------------------------------------------------
D_MODEL = 32
BLOCK_SIZE = 64   # debe ser >= la línea más larga de chat_puro.txt (paso1 la imprime)

# --- Pre-entrenamiento (paso3) ----------------------------------------------
PASOS = 3000
BATCH = 4              # ventanas por paso (acumulación de gradientes)
LR = 0.01              # lr máximo de Adam
LR_MIN = 0.001
WARMUP = 100           # pasos de calentamiento lineal
CLIP = 1.0             # recorte de la norma del gradiente
EVAL_CADA = 100        # cada cuántos pasos medir la pérdida de validación
EVAL_VENTANAS = 20

# --- Ajuste fino (paso4) -----------------------------------------------------
FT_EPOCAS = 30
FT_LR = 0.003
FT_BATCH = 4
FT_PACIENCIA = 5       # épocas sin mejorar la validación antes de parar

# --- Generación (paso5) ------------------------------------------------------
TEMPERATURA = 0.7
TOP_K = 8
MAX_TOKENS = 200

SEMILLA = 42