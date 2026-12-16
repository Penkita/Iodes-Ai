# Registro de cambios

Revisión del 16 de diciembre de 2026, a partir del commit `e99ae0a`.

## Errores encontrados

Cada uno se reprodujo ejecutando el código original, salvo donde dice «por lectura».

| # | Error | Efecto | Solución |
|---|---|---|---|
| 1 | El chat (`Guarda_y_carga_chat.py`) usaba `responder`, `modelo`, `params`, `stoi`, `Valor` y `softmax_valor` sin definirlos. | `NameError` al escribir el primer mensaje: no había chat. | Chat reescrito en `iodes.py chat`. |
| 2 | El último commit borró `paso4_5_chat_puro.py`, el único programa de ajuste y chat. | No quedaba forma de enseñarle los diálogos. | Comandos `ajustar` y `chat`. |
| 3 | `pesos_preentrenados.json` declaraba `d_model` y `block_size` de 64, pero sus matrices eran de 16 (commit `3084677`). | `IndexError` con más de 16 caracteres. | Modelo reentrenado. Al cargar se comprueban las medidas. |
| 4 | Los programas abrían `datos.txt` y `chat_puro.txt`; los archivos se llaman `Datos.txt` y `Chat_puro.txt`. | `FileNotFoundError` en Linux. | Los nombres se buscan sin distinguir mayúsculas. |
| 5 | El vocabulario no tenía `+`, `8`, `9`, `w` y otros. | Se ignoraban sin avisar; «3 + 1» perdía el `+`. | Lista de caracteres extra, y el chat avisa de los desconocidos. |
| 6 | `motor.py` y `config.py` estaban añadidos, pero ningún programa los usaba. | El mismo motor repetido en varios archivos. | Un solo motor. |
| 7 | Las pruebas, `paso4` y `paso5` que mencionaba `motor.py` no existían en el repositorio. | No había forma de saber si algo se rompía. | `test_iodes.py`. |
| 8 | Al corregir, el chat añadía otra línea aunque la pregunta ya existiera (por lectura). | Diálogos contradictorios. | Ahora reemplaza la respuesta. |
| 9 | El README describía archivos que ya no existían y un enlace de clonado con espacios. | Las instrucciones no funcionaban. | README nuevo. |

## Olvido al aprender

El modelo olvidaba lo anterior cada vez que aprendía algo nuevo. Se midió durante esta revisión, comparando el aprendizaje sin repaso y con repaso:

| Situación | Sin repaso | Con repaso |
|---|---|---|
| Pérdida en el libro tras ajustar con diálogos (menor es mejor) | 15,66 | 2,46 |
| Diálogos correctos tras tres correcciones seguidas | 18 de 22 | 22 de 22 |

- `ajustar` ahora mezcla trozos del libro con los diálogos (`REPASO_CORPUS`).
- Cada corrección repasa todos los diálogos y no termina mientras se pierda alguno de los que ya sabía (con un máximo de `CORR_MAX` rondas).

## Mejoras de rendimiento

- El recolector de basura de Python se pausa durante el entrenamiento y el grafo se libera tras cada paso.
- La pérdida se calcula en un solo nodo y solo en las posiciones que hacen falta.
- En una prueba en el mismo equipo, el tiempo por ventana bajó de unos 0,51 s a 0,21 s (d=32, 64 caracteres).

## Valores cambiados en `config.py`

| Valor | Antes | Ahora | Motivo |
|---|---|---|---|
| `TEMPERATURA` | 0.7 | 0.3 | Respuestas más estables. |
| `MAX_TOKENS` | 200 | 60 | Las respuestas caben en el contexto. |
| `FT_EPOCAS` / `FT_LR` / `FT_PACIENCIA` | 30 / 0.003 / 5 | 120 / 0.005 / 15 | Para que aprenda todos los diálogos. |

`D_MODEL` (32), `BLOCK_SIZE` (64) y los valores del pre-entrenamiento no cambiaron.

## Archivos unificados o eliminados

| Antes | Ahora |
|---|---|
| `paso1_puro.py` | Ya no hace falta: `entrenar` prepara los datos en memoria. |
| `paso2_motor_puro.py` | `iodes.py explorar` |
| `Tokenizador_simple.py` | `iodes.py explorar` |
| `paso3_entrenar_puro.py` | `iodes.py entrenar` |
| `paso4_5_chat_puro.py`, `Guarda_y_carga_chat.py` | `iodes.py ajustar` y `iodes.py chat` |
| `train.bin`, `val.bin` (4,2 MB) | Se generan en memoria a partir de `Datos.txt`. |
| `vocabulario.json` | El vocabulario va dentro de cada archivo de pesos. |

También se quitaron las últimas líneas de `Datos.txt` (`§`, `k`, `K`), que no eran parte del libro.

## Archivos nuevos

`iodes.py`, `test_iodes.py`, `CAMBIOS.md`, `CONSEJOS_MEJORA.md`, `.gitignore` y `pesos_chat.json`.

## Cómo recuperar algo borrado

Todo sigue en el historial de Git. Por ejemplo:

```bash
git show e99ae0a:paso3_entrenar_puro.py > paso3_entrenar_puro.py
```

Los pesos anteriores (16 dimensiones) están en `git show 3084677^:pesos_preentrenados.json`.

## Después de la revisión

- `python iodes.py` sin comando (por ejemplo, con el botón «Run» del editor) daba
  `error: the following arguments are required: comando`. Ahora abre el chat.
