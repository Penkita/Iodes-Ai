<div align="center">

# IODES AI

### Una pequeña inteligencia artificial construida desde cero, en Python puro.

Un proyecto experimental para comprender cómo funciona un modelo de lenguaje: cómo convierte texto en números, cómo aprende y cómo escribe una respuesta.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Implementación](https://img.shields.io/badge/Implementación-Python%20puro-222222?style=for-the-badge)
![Estado](https://img.shields.io/badge/Estado-Experimental-orange?style=for-the-badge)

</div>

---

## Índice

- [Inicio rápido](#inicio-rápido)
- [Comandos](#comandos)
- [Cómo funciona](#cómo-funciona)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Enseñarle cosas nuevas](#enseñarle-cosas-nuevas)
- [Configuración](#configuración)
- [Resultados medidos](#resultados-medidos)
- [Pruebas](#pruebas)
- [Limitaciones](#limitaciones)
- [Seguridad](#seguridad)

Ver también: [CAMBIOS.md](CAMBIOS.md) (qué se corrigió) y [CONSEJOS_MEJORA.md](CONSEJOS_MEJORA.md) (cómo seguir).

---

## Inicio rápido

Solo necesitas Python 3.8 o superior. No hay que instalar ningún paquete.

```bash
git clone https://github.com/Penkita/Iodes-Ai.git
cd Iodes-Ai
python iodes.py chat
```

El repositorio incluye el modelo ya entrenado, así que el chat funciona sin entrenar nada.
En algunos sistemas el comando es `python3` en lugar de `python`.

Ejemplo de uso:

```text
Tú: Hola
IODES: ¡Hola! ¿Cómo estás?
¿Respondió bien? (Enter = sí / n = corregir):
```

Para salir escribe `salir`.

Si ejecutas `python iodes.py` sin nada más (por ejemplo, con el botón «Run» del editor),
también se abre el chat.

## Comandos

Todo se hace con `iodes.py`:

| Comando | Qué hace | Modifica |
|---|---|---|
| `python iodes.py chat` | Conversar. Si responde mal, le enseñas la respuesta. | `pesos_chat.json` y `Chat_puro.txt`, solo al corregir |
| `python iodes.py explorar "Hola"` | Muestra por dentro: números, atención y predicción. | Nada |
| `python iodes.py evaluar` | Prueba todos los diálogos y cuenta aciertos. | Nada |
| `python iodes.py ajustar` | Aprende los diálogos de `Chat_puro.txt` (unos minutos). | `pesos_chat.json` |
| `python iodes.py entrenar` | Pre-entrena desde cero con `Datos.txt` (cerca de 45 min o más). | `pesos_preentrenados.json` |

Para volver a crear el modelo completo:

```bash
python iodes.py entrenar
python iodes.py ajustar
python iodes.py evaluar
```

Para experimentar sin tocar el modelo bueno:

```bash
python iodes.py entrenar --pasos 300 --salida experimento.json
```

`entrenar` guarda el mejor modelo cada 100 pasos y, antes de empezar, deja una copia del anterior con la extensión `.bak`.

## Cómo funciona

```mermaid
flowchart TD
    A["Datos.txt · Don Quijote"] --> E["entrenar"]
    E --> P["pesos_preentrenados.json"]
    P --> F["ajustar"]
    C["Chat_puro.txt · diálogos"] --> F
    F --> W["pesos_chat.json"]
    W --> H["chat"]
    H -- "corrección" --> C
    H -- "aprende" --> W
```

Hay dos fases de aprendizaje:

1. **Pre-entrenamiento:** el modelo lee trozos de Don Quijote e intenta adivinar el siguiente carácter. Así aprende cómo se forman las palabras en español.
2. **Ajuste fino:** aprende los diálogos. Solo se le corrige la respuesta, no la pregunta.

### El camino de una pregunta

| Paso | Qué ocurre | Dónde verlo en `motor.py` |
|---|---|---|
| 1. Tokenización | Cada carácter se convierte en un número. | `codificar` |
| 2. Embeddings | Cada número se vuelve un vector, más otro según su posición. | `MiniTransformer.forward`, parte A |
| 3. Atención causal | Cada posición decide a cuáles de las anteriores mirar (Q, K, V). | parte B |
| 4. Feed-forward | Una pequeña red con ReLU procesa cada posición. | parte C |
| 5. Predicción | Se puntúa cada carácter del vocabulario y se elige uno. | parte D y `generar` |

Se repite el paso 5 carácter por carácter hasta que el modelo escribe `§`, que significa «terminé».

### Cómo aprende

- `Valor` es un número que recuerda de qué cuentas salió.
- La **pérdida** (`entropia_cruzada`) mide cuánto se equivocó.
- `backward()` recorre las cuentas al revés y calcula cuánto influyó cada peso en el error.
- `Adam` mueve cada peso un poco en la dirección que reduce ese error.

### Formato de los diálogos

Un diálogo por línea en `Chat_puro.txt`:

```text
«Pregunta del usuario»Respuesta de IODES§
```

La línea completa debe tener como máximo 65 caracteres (con `BLOCK_SIZE = 64`).

## Estructura del repositorio

| Archivo | Para qué sirve |
|---|---|
| `iodes.py` | El programa que ejecutas: entrenar, ajustar, evaluar, explorar y chat. |
| `motor.py` | El modelo y el aprendizaje, comentados paso a paso. |
| `config.py` | Todos los números que puedes cambiar. |
| `test_iodes.py` | Pruebas automáticas. |
| `Datos.txt` | Texto de pre-entrenamiento (Don Quijote de la Mancha). |
| `Chat_puro.txt` | Diálogos que debe aprender. |
| `pesos_preentrenados.json` | Modelo después de `entrenar`. |
| `pesos_chat.json` | Modelo después de `ajustar`; es el que usa el chat. |
| `CAMBIOS.md` | Registro de errores corregidos y archivos eliminados. |
| `CONSEJOS_MEJORA.md` | Ideas para mejorar el proyecto. |

Cada archivo de pesos guarda también su vocabulario y sus medidas, así no pueden desincronizarse.

## Enseñarle cosas nuevas

**Desde el chat:** responde `n` cuando se equivoque y escribe la respuesta correcta. El programa:

1. Entrena con esa corrección repasando todos los diálogos, para no olvidarlos (cerca de un minuto).
2. Guarda el diálogo en `Chat_puro.txt`. Si la pregunta ya existía, reemplaza la respuesta.
3. Guarda el modelo en `pesos_chat.json`.

**En bloque:** añade líneas a `Chat_puro.txt` y ejecuta `python iodes.py ajustar`, que rehace el ajuste desde el modelo pre-entrenado con todos los diálogos. Es la forma más fiable cuando son muchos.

## Configuración

Los valores están en `config.py`:

| Nombre | Valor | Significado |
|---|---|---|
| `D_MODEL` | 32 | Tamaño del vector de cada carácter. |
| `BLOCK_SIZE` | 64 | Caracteres que ve a la vez. |
| `PASOS` / `BATCH` | 3000 / 4 | Duración del pre-entrenamiento. |
| `LR` / `LR_MIN` | 0.01 / 0.001 | Velocidad de aprendizaje. |
| `FT_EPOCAS` / `FT_LR` | 120 / 0.005 | Ajuste con diálogos. |
| `CORR_MAX` / `CORR_LR` | 40 / 0.001 | Rondas y velocidad al aprender una corrección. |
| `REPASO_CORPUS` | 1 | Trozos del libro que se mezclan al ajustar, para que no olvide el español. |
| `TEMPERATURA` | 0.3 | 0 es siempre lo más probable; más alto es más variado. |
| `TOP_K` | 8 | Solo se elige entre los 8 caracteres más probables. |

Si cambias `D_MODEL` o `BLOCK_SIZE`, ejecuta otra vez `entrenar` y `ajustar`.

## Resultados medidos

Medidos el 16 de diciembre de 2026 con los pesos incluidos, en un equipo en la nube usando un solo núcleo y Python 3.13:

| Medida | Valor |
|---|---|
| Diálogos enseñados que responde exactos | 20 de 20 |
| Pérdida de validación en el libro, tras `entrenar` | 1,94 |
| Pérdida de validación en el libro, tras `ajustar` | 2,47 |
| Pérdida adivinando al azar | 4,69 |
| Duración de `entrenar` (3000 pasos) | 46 min |
| Duración de `ajustar` | 6 min |
| Duración de cada corrección en el chat | cerca de 1 min |

La pérdida indica cuánto se equivoca: **menor es mejor**. Los 20 de 20 miden memoria, no comprensión (ver Limitaciones). Las pruebas pasan en Python 3.8 y 3.13.

## Pruebas

```bash
python -m unittest -v
```

Comprueban, entre otras cosas, que los gradientes son correctos (comparándolos con la derivada numérica), que la atención no mira el futuro, que un archivo de pesos incoherente se rechaza y que el modelo incluido responde al menos el 80 % de los diálogos.

La última prueba fallará si añades diálogos y todavía no ejecutaste `ajustar`, o si cambias la configuración sin volver a entrenar.

## Limitaciones

- **Memoriza, no razona.** Con tan pocos diálogos repite lo aprendido. Si preguntas de otra forma, o algo nuevo, la respuesta puede no tener sentido. No sabe sumar: solo recuerda los ejemplos.
- **Distingue cada carácter.** `¿Quién eres?` y `quien eres` son preguntas distintas para él.
- **Modelo muy pequeño:** un bloque, una cabeza de atención y sin normalización de capas.
- **Lento:** todo son bucles de Python. Es el precio de poder leer cada cuenta.

## Seguridad

Es un programa local: no usa internet ni envía datos. Aun así:

- Todo lo que corrijas en el chat queda escrito en `Chat_puro.txt`. No pongas datos personales ni contraseñas, y revisa ese archivo antes de publicarlo.
- Quien use el chat puede enseñarle cualquier respuesta. Revisa los diálogos si lo usan varias personas.

---

<div align="center">

**Un carácter a la vez. Un paso a la vez.**

Desarrollado por [@Penkita](https://github.com/Penkita) · Sostenido y documentado por [@Lulubumps](https://github.com/lulubumps)

</div>
