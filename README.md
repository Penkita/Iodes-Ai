 <div align="center">

# IODES AI

### Construyendo una pequeña inteligencia artificial desde cero, en Python puro.

Un proyecto experimental para comprender cómo funciona un modelo de lenguaje: desde la representación de caracteres y el entrenamiento de una red neuronal hasta la generación de respuestas en una consola interactiva.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Implementación](https://img.shields.io/badge/Implementación-Python%20puro-222222?style=for-the-badge)
![Estado](https://img.shields.io/badge/Estado-Experimental-orange?style=for-the-badge)
![Modelo](https://img.shields.io/badge/Modelo-Mini%20Transformer-7B61FF?style=for-the-badge)

**De los caracteres a una conversación: aprendiendo cómo se construye un modelo de lenguaje.**

</div>

---

## 📑 Índice

- [Sobre el proyecto](#-sobre-el-proyecto)
- [¿Cómo funciona?](#-cómo-funciona)
- [Arquitectura](#-arquitectura)
- [Estructura del repositorio](#-estructura-del-repositorio)
- [Requisitos](#-requisitos)
- [Instalación](#-instalación)
- [Puesta en marcha](#-puesta-en-marcha)
- [Conversar con MinIA](#-conversar-con-minia)
- [Detalles técnicos](#-detalles-técnicos)
- [Limitaciones conocidas](#-limitaciones-conocidas)
- [Seguridad](#-seguridad)
- [Estado del proyecto](#-estado-del-proyecto)

---

## 🧠 Sobre el proyecto

**IODES AI** es un proyecto experimental de aprendizaje que explora la construcción de un modelo de lenguaje pequeño sin depender de frameworks de inteligencia artificial como PyTorch o TensorFlow.

El objetivo es comprender y experimentar con las piezas fundamentales de un modelo de lenguaje:

- Tokenización a nivel de carácter.
- Construcción de un vocabulario.
- Conversión de texto a secuencias numéricas.
- Separación de datos de entrenamiento y validación.
- Embeddings de tokens y posiciones.
- Autoatención causal (*causal self-attention*).
- Redes *feed-forward*.
- Diferenciación automática mediante un motor de gradientes propio.
- Entrenamiento con descenso de gradiente estocástico (SGD).
- Ajuste fino con ejemplos de conversación.
- Generación autorregresiva de texto.

El proyecto utiliza como corpus principal el texto de **Don Quijote de la Mancha**, de Miguel de Cervantes, junto con un pequeño conjunto de preguntas y respuestas para experimentar con el ajuste conversacional.

> **MinIA** es el nombre que aparece en los ejemplos de conversación. IODES AI es el repositorio y el motor experimental que los hace posibles.

## ⚙️ ¿Cómo funciona?

El proyecto está organizado como un recorrido progresivo. Cada script representa una etapa del desarrollo.

| Etapa | Archivo | Responsabilidad |
|---|---|---|
| Exploración | `Tokenizador_simple.py` | Prueba la tokenización y reconstrucción de texto. |
| Preparación | `paso1_puro.py` | Crea el vocabulario y los conjuntos binarios de entrenamiento y validación. |
| Motor inicial | `paso2_motor_puro.py` | Implementa una primera versión del Transformer y prueba generación sin entrenamiento. |
| Entrenamiento | `paso3_entrenar_puro.py` | Entrena el modelo y guarda sus parámetros en JSON. |
| Conversación | `paso4_5_chat_puro.py` | Carga los pesos, realiza ajuste fino con diálogos y abre una consola interactiva. |

### Flujo general

```mermaid
flowchart TD
    A["Datos.txt · Corpus de texto"] --> B["paso1_puro.py"]
    B --> C["vocabulario.json"]
    B --> D["train.bin · 90%"]
    B --> E["val.bin · 10%"]
    D --> F["paso2_motor_puro.py"]
    D --> G["paso3_entrenar_puro.py"]
    G --> H["pesos_preentrenados.json"]
    C --> I["paso4_5_chat_puro.py"]
    H --> I
    J["Chat_puro.txt · Diálogos"] --> I
    I --> K["Ajuste fino"]
    K --> L["Consola interactiva · MinIA"]
```

*La etapa 2 es una demostración independiente con pesos aleatorios; el entrenamiento se realiza en la etapa 3.*

## 🏗️ Arquitectura

El núcleo del proyecto es una implementación compacta de un **Transformer autorregresivo a nivel de caracteres**.

### 1. Tokenización por caracteres

Cada carácter se representa mediante un identificador numérico.

El vocabulario contiene dos mapas:

- `stoi`: convierte un carácter en su identificador (*string to integer*).
- `itos`: convierte un identificador nuevamente en un carácter (*integer to string*).

### 2. Embeddings

Cada carácter recibe un vector aprendido (`token_emb`) y cada posición de la secuencia tiene un vector posicional (`pos_emb`). Ambos se combinan para representar el token dentro de su contexto.

### 3. Autoatención causal

El motor calcula las matrices **Query (Q)**, **Key (K)** y **Value (V)**. Después calcula las afinidades entre posiciones y aplica una máscara causal: cada posición solo puede atender a los caracteres anteriores y al actual.

La atención se normaliza mediante *softmax* y se proyecta nuevamente al espacio del modelo.

### 4. Red Feed-Forward

La salida de atención pasa por una red densa con activación ReLU. Se utilizan conexiones residuales para sumar la entrada con la salida de cada bloque.

### 5. Entrenamiento y generación

La etapa de entrenamiento implementa una clase `Valor` que registra operaciones y propaga gradientes hacia atrás (*backpropagation*).

La pérdida se calcula mediante entropía cruzada y los parámetros se actualizan con SGD.

Durante la generación, el modelo predice un carácter a la vez. La temperatura modifica la distribución de probabilidades antes de seleccionar el siguiente carácter.

> La implementación actual es deliberadamente pequeña y utiliza una sola operación de autoatención. No es una reproducción completa de un Transformer moderno ni un modelo comparable con los LLM de producción.

## 📁 Estructura del repositorio

```text
IODES AI/
├── .gitattributes
├── Datos.txt
├── Chat_puro.txt
├── Tokenizador_simple.py
├── paso1_puro.py
├── paso2_motor_puro.py
├── paso3_entrenar_puro.py
├── paso4_5_chat_puro.py
├── vocabulario.json
├── train.bin
├── val.bin
└── pesos_preentrenados.json
```

| Archivo | Descripción |
|---|---|
| `Datos.txt` | Corpus de texto utilizado para preparar el entrenamiento. |
| `Chat_puro.txt` | Ejemplos de preguntas y respuestas para el ajuste conversacional. |
| `Tokenizador_simple.py` | Experimento inicial de tokenización por caracteres. |
| `paso1_puro.py` | Construcción del vocabulario y preparación de datos. |
| `paso2_motor_puro.py` | Primera implementación del MiniTransformer. |
| `paso3_entrenar_puro.py` | Motor de gradientes y entrenamiento del modelo. |
| `paso4_5_chat_puro.py` | Ajuste fino y chat interactivo. |
| `vocabulario.json` | Diccionarios `stoi` e `itos`. |
| `train.bin` | Secuencia de entrenamiento codificada. |
| `val.bin` | Secuencia de validación codificada. |
| `pesos_preentrenados.json` | Parámetros del modelo entrenado. |

Los archivos de vocabulario, datos binarios y pesos son artefactos utilizados por las distintas etapas. El script de preparación puede volver a generarlos.

## 💻 Requisitos

- Python 3.8 o superior (versión recomendada; no se ha definido una matriz formal de compatibilidad).
- Git para clonar el repositorio.
- Terminal o consola.
- Espacio suficiente para el corpus, los datos codificados y los parámetros del modelo.

**No se requieren paquetes externos de machine learning.** El código utiliza módulos de la biblioteca estándar de Python, como `array`, `json`, `math` y `random`.

## 🚀 Instalación

Clona el repositorio:

```bash
git clone https://github.com/Penkita/IODES AI.git
cd IODES AI
```

Comprueba que Python esté disponible:

```bash
python --version
```

### Importante: nombres de archivos

Algunos scripts buscan los archivos con nombres en minúsculas:

- `datos.txt`
- `chat_puro.txt`

En el repositorio están guardados como `Datos.txt` y `Chat_puro.txt`. En sistemas de archivos sensibles a mayúsculas y minúsculas, como muchas instalaciones de Linux, los nombres no coinciden.

Antes de ejecutar el flujo, renómbralos:

**Linux / macOS**

```bash
mv Datos.txt datos.txt
mv Chat_puro.txt chat_puro.txt
```

**Windows PowerShell**

```powershell
Rename-Item .\Datos.txt datos.txt
Rename-Item .\Chat_puro.txt chat_puro.txt
```

Como alternativa, modifica las rutas de apertura en los scripts para que coincidan con los nombres originales.

## ▶️ Puesta en marcha

Ejecuta las etapas desde la raíz del repositorio y respeta el orden.

### Paso 0 — Probar el tokenizador (opcional)

```bash
python Tokenizador_simple.py
```

Muestra cómo se convierten los caracteres en identificadores y cómo se reconstruye el texto.

### Paso 1 — Preparar los datos

```bash
python paso1_puro.py
```

Este paso:

1. Lee el corpus.
2. Construye el vocabulario de caracteres.
3. Guarda `vocabulario.json`.
4. Codifica el texto.
5. Separa el contenido en 90% para entrenamiento y 10% para validación.
6. Genera `train.bin` y `val.bin`.

### Paso 2 — Probar el motor inicial

```bash
python paso2_motor_puro.py
```

Construye un MiniTransformer con parámetros aleatorios y genera una muestra de texto. Es una prueba del recorrido de inferencia, **no una evaluación del modelo entrenado**.

### Paso 3 — Entrenar el modelo

```bash
python paso3_entrenar_puro.py
```

El script carga el vocabulario y los datos de entrenamiento, inicializa el modelo, ejecuta 2.000 pasos de entrenamiento y guarda sus parámetros en:

```text
pesos_preentrenados.json
```

El entrenamiento se realiza con operaciones de Python puro y puede ser lento, especialmente en equipos con recursos limitados.

### Paso 4 y 5 — Ajustar y conversar

```bash
python paso4_5_chat_puro.py
```

Carga el vocabulario y los pesos, utiliza los ejemplos de `chat_puro.txt` para el ajuste fino y abre una consola interactiva.

Para cerrar la conversación, escribe:

```text
salir
```

## 💬 Conversar con MinIA

El formato de los ejemplos de entrenamiento conversacional es:

```text
«Pregunta del usuario»Respuesta de MinIA§
```

- `«` marca el comienzo de la pregunta.
- `»` separa la pregunta de la respuesta.
- `§` marca el final de la respuesta esperada.

El generador utiliza por defecto una temperatura de `0.7` y un máximo de `20` caracteres nuevos por respuesta. Estos valores se pueden modificar en la llamada a `responder()` dentro de `paso4_5_chat_puro.py`.

## 🔬 Detalles técnicos

| Componente | Implementación actual |
|---|---|
| Unidad de tokenización | Carácter |
| Arquitectura | Mini Transformer autorregresivo |
| Atención | Autoatención causal, una cabeza |
| Dimensión del modelo entrenable | `d_model = 16` |
| Ventana de contexto entrenable | `block_size = 16` |
| Proyección feed-forward | `16 → 32 → 16` |
| Optimizador | Descenso de gradiente estocástico (SGD) |
| Pasos de entrenamiento | 2.000 |
| Ajuste conversacional | 15 épocas |
| Temperatura de generación | `0.7` |
| Límite de generación | 20 caracteres por defecto |
| Persistencia de pesos | JSON |

Los valores corresponden a los parámetros definidos en los scripts actuales. La etapa 2 utiliza una configuración distinta: dimensión 16 y ventana de contexto 8.

## ⚠️ Limitaciones conocidas

Este repositorio está en una etapa experimental. Conviene tener presentes estos puntos:

1. **Modelo pequeño:** el vocabulario es de caracteres y la ventana de contexto es reducida. Las respuestas pueden ser incoherentes o limitarse a patrones aprendidos.
2. **Corpus y diálogos acotados:** el resultado depende directamente del texto y de los ejemplos disponibles.
3. **Entrenamiento lento:** las operaciones matriciales y la propagación de gradientes se implementan con listas y bucles de Python.
4. **Artefactos dependientes de la preparación:** si se cambia el corpus, hay que regenerar el vocabulario y los archivos binarios antes de entrenar.
5. **Ajuste fino no persistido:** actualmente, `paso4_5_chat_puro.py` modifica los pesos en memoria durante el ajuste conversacional, pero no guarda esos cambios en un nuevo archivo JSON. Al cerrar el programa, ese ajuste se pierde.
6. **Formato binario nativo:** `array.array("H")` utiliza la representación nativa de enteros sin signo de la plataforma. Para máxima portabilidad, conviene regenerar `train.bin` y `val.bin` en el equipo donde se ejecutará el proyecto.
7. **Validación pendiente:** el repositorio no incluye todavía una suite de pruebas automatizadas ni una evaluación cuantitativa de calidad del modelo.

## 🔐 Seguridad

IODES AI es actualmente un proyecto local de experimentación. En el código revisado no se observan llamadas a servicios remotos, endpoints, mecanismos de autenticación ni gestión de cuentas.

Recomendaciones para su uso:

- Ejecuta los scripts únicamente sobre archivos de datos y pesos que consideres confiables.
- No cargues archivos JSON de procedencia desconocida sin validarlos previamente.
- Mantén copias de los artefactos antes de volver a ejecutar el entrenamiento, ya que los archivos generados pueden sobrescribirse.
- Si el proyecto incorpora una API, interfaz web, servicio remoto o distribución de modelos, será necesario revisar nuevamente autenticación, permisos, validación de entradas, dependencias y configuración de despliegue.

Esta sección refleja una revisión estática inicial del código consultado; no representa una auditoría de seguridad completa ni pruebas dinámicas.

## 🛠️ Estado del proyecto

El repositorio contiene una primera cadena funcional de experimentación:

- [x] Tokenización por caracteres.
- [x] Construcción del vocabulario.
- [x] Preparación de datos de entrenamiento y validación.
- [x] Primera implementación de autoatención causal.
- [x] Motor propio de diferenciación automática.
- [x] Entrenamiento y exportación de pesos.
- [x] Ajuste fino con ejemplos de conversación.
- [x] Consola interactiva de generación.
- [ ] Persistir los pesos después del ajuste fino.
- [ ] Unificar y corregir las rutas de archivos para distintos sistemas operativos.
- [ ] Incorporar pruebas automatizadas y métricas de evaluación.
- [ ] Documentar experimentos, resultados y configuraciones reproducibles.

---

<div align="center">

**Un carácter a la vez. Un paso a la vez.**

Hecho con curiosidad, Python y ganas de entender cómo funciona la inteligencia artificial desde dentro.

**IODES AI · MinIA**

Desarrollado por [@Penkita](https://github.com/Penkita)
Sostenido y Documentado por [@Lulubumps](https://github.com/lulubumps)

</div>
