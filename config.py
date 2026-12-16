"""Configuración central de IODES AI.

Aquí están TODOS los números que se pueden cambiar para experimentar.

Si cambias D_MODEL o BLOCK_SIZE el modelo cambia de forma, así que hay que
volver a ejecutar `python iodes.py entrenar` y después `python iodes.py ajustar`.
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


# --- Archivos ----------------------------------------------------------------
CORPUS = "Datos.txt"                       # texto para el pre-entrenamiento
CHAT = "Chat_puro.txt"                     # diálogos «pregunta»respuesta§
PESOS_BASE = "pesos_preentrenados.json"    # lo escribe `entrenar`
PESOS_CHAT = "pesos_chat.json"             # lo escriben `ajustar` y `chat`

# --- Formato de chat:  «pregunta»respuesta§ ---------------------------------
INICIO, SEP, FIN = "«", "»", "§"

# Caracteres que el modelo conoce aunque no aparezcan en el corpus ni en el chat.
# Sin esto no se podría escribir, por ejemplo, «3 + 8».
CARACTERES_EXTRA = (
    INICIO + SEP + FIN + " \n"
    + "abcdefghijklmnñopqrstuvwxyzABCDEFGHIJKLMNÑOPQRSTUVWXYZ"
    + "áéíóúüÁÉÍÓÚÜ0123456789¿?¡!.,;:()'\"+-*/=%$#@&_"
)

# --- Modelo ------------------------------------------------------------------
D_MODEL = 32       # tamaño del vector que representa cada carácter
BLOCK_SIZE = 64    # caracteres que ve a la vez; una línea de chat debe caber aquí

# --- Pre-entrenamiento (`entrenar`) -----------------------------------------
PASOS = 3000
BATCH = 4              # ventanas por paso (se acumulan sus gradientes)
LR = 0.01              # learning rate máximo de Adam
LR_MIN = 0.001
WARMUP = 100           # pasos de calentamiento lineal
CLIP = 1.0             # recorte de la norma del gradiente
EVAL_CADA = 100        # cada cuántos pasos medir la pérdida de validación
EVAL_VENTANAS = 20
FRACCION_VAL = 0.1     # parte del corpus reservada para validar

# --- Ajuste fino con los diálogos (`ajustar`) -------------------------------
FT_EPOCAS = 120
FT_LR = 0.005
FT_BATCH = 4
FT_PACIENCIA = 15      # épocas sin mejorar la pérdida antes de parar
REPASO_CORPUS = 1      # trozos del corpus mezclados en cada paso de `ajustar` y
                       # `chat`, para que no olvide el español que ya aprendió

# --- Aprendizaje por corrección (`chat`) ------------------------------------
CORR_MAX = 40          # máximo de rondas de repaso para aprender una corrección
CORR_LR = 0.001        # más bajo que FT_LR para no desordenar lo ya aprendido

# --- Generación --------------------------------------------------------------
TEMPERATURA = 0.3      # 0 = siempre lo más probable; más alto = más variado
TOP_K = 8              # solo se elige entre los K caracteres más probables
MAX_TOKENS = 60        # largo máximo de una respuesta

SEMILLA = 42
