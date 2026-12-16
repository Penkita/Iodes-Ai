# Consejos para mejorar IODES AI

Ordenados por lo que conviene hacer primero. Se basan en pruebas hechas con este modelo el 16 de diciembre de 2026.

## Lo que hoy pasa (y por qué)

Antes de mejorar conviene entender esto. Con un modelo ajustado a los 20 diálogos:

| Se le pregunta | Responde | Lectura |
|---|---|---|
| `¿Quien eres?` (sin tilde) | `Soy una IA hecha en Python puro.` | Bien: se parece mucho a lo aprendido. |
| `¿Quién eres tú?` | `Es una estrella.` | Con una palabra más, lo confunde con la pregunta del sol. |
| `¿Cuanto es 8 + 1?` | `Es 4` | No suma: recuerda el ejemplo más parecido. |
| `¿Como te llamas?` | `A` | Sabe `¿Tienes nombre?`, pero no que es lo mismo. |
| `Buenos días` | `pirondo a hablar` | No tiene ningún ejemplo parecido. |

El modelo **memoriza** y no **generaliza**. Casi todos los consejos apuntan a eso.

## 1. Más diálogos y con variaciones (mayor efecto, poco esfuerzo)

- Pasar de 20 a varios cientos de líneas en `Chat_puro.txt`.
- Escribir cada intención de varias formas: con y sin tildes, con y sin `¿?`, en minúsculas, con saludos distintos. Las respuestas pueden repetirse.
- Añadir ejemplos para «no sé», por ejemplo `«Buenos días»¡Hola!§` y `«¿Quién ganó el mundial?»Eso no lo sé§`.
- No pedirle cálculos: con un modelo así no los va a aprender de verdad.
- Al ajustar, la pérdida en el libro sube de 1,94 a 2,47: parte del español se olvida. Probar `REPASO_CORPUS = 2` o `3` (será más lento).

## 2. Medir de forma honesta (poco esfuerzo)

Hoy `evaluar` pregunta exactamente lo que se le enseñó, así que un resultado perfecto solo demuestra memoria.

- Crear `Chat_prueba.txt` con preguntas reformuladas que **nunca** se usen para entrenar, y contar cuántas acierta. Ese es el número que hay que subir.
- Anotar cada experimento en una tabla: fecha, cambio, pérdida de validación, aciertos.
- Cambiar **una sola cosa** por experimento.
- Guardar la pérdida de cada 100 pasos en un archivo CSV y graficarla. Ver la curva ayuda mucho a entender.

## 3. Entrenar más rápido (esfuerzo medio)

El entrenamiento es lento porque cada número es un objeto de Python.

| Opción | Qué ganas | Qué cuesta |
|---|---|---|
| Ejecutar con [PyPy](https://pypy.org) | Suele acelerar mucho el código de bucles. No lo pude probar aquí. | Instalar otro intérprete, sin cambiar código. |
| Repartir el lote entre núcleos con `multiprocessing` | Hasta unas pocas veces más rápido, según el equipo. | Código algo más complejo. |
| Gradientes por matrices en vez de número a número | Mucho más rápido. | Se pierde parte de la claridad de `Valor`. |
| Versión con NumPy o PyTorch **al lado** de la actual | Permite modelos mucho más grandes. | Instalar librerías. |

La última es buena para aprender: escribir lo mismo en PyTorch y comprobar que da las mismas pérdidas confirma que se entendió.

## 4. Mejorar el modelo (esfuerzo medio, de uno en uno)

1. **LayerNorm** antes de la atención y de la red feed-forward. Estabiliza el entrenamiento. La primera versión (`paso2_motor_puro.py`, en el historial) ya tenía una.
2. **Varias cabezas de atención** (por ejemplo, 4 de 8 dimensiones).
3. **Dos bloques** en lugar de uno. Aproximadamente duplica el tiempo.
4. Después, subir `D_MODEL` y `PASOS` y comparar.

Una referencia útil, medida sobre los mismos trozos de validación:

| Método | Pérdida (menor es mejor) |
|---|---|
| Contar pares de letras (mira 1 letra) | 2,32 |
| Contar tríos de letras (mira 2 letras) | 1,94 |
| IODES tras `entrenar` | 1,93 a 1,94 |

Es decir, aunque puede ver 64 caracteres, hoy rinde como si mirara solo dos. Ese es el primer objetivo: bajar claramente de 1,94.

## 5. Entender cómo funciona (lo que más enseña)

- Usar `python iodes.py explorar "..."` con distintas frases y anotar a qué letras mira.
- Dibujar la matriz de atención completa como un mapa de calor.
- Apagar una pieza (la posición, la atención o la red) y medir cuánto empeora.
- Leer `motor.py` en orden y explicar cada sección a otra persona.
- Los videos y los repositorios `micrograd` y `nanoGPT` de Andrej Karpathy explican estas mismas piezas.

## 6. Cuidar el proyecto

- Trabajar en ramas y revisar los cambios antes de unirlos a `main`. El error de los pesos (cabecera distinta de las matrices) habría saltado con una prueba.
- Ejecutar `python -m unittest` automáticamente en cada subida con GitHub Actions.
- No editar a mano los archivos de pesos: se generan con `entrenar` y `ajustar`.
- Añadir un archivo `LICENSE` para que se sepa qué pueden hacer otros con el código.

## 7. Antes de que lo use más gente

- El chat guarda lo que cualquiera le corrija. Conviene revisar las correcciones antes de aceptarlas.
- No guardar datos personales en `Chat_puro.txt`, porque queda en el repositorio.
- Aprender una corrección repasa todos los diálogos, así que tardará más cuantos más haya. Con cientos, es mejor anotar las correcciones y ejecutar `ajustar` de una vez.
- Si algún día responde preguntas reales de personas, avisar que es un experimento y que puede inventar.
