import array
import json
import math
import random

random.seed(42)

# Crear matriz de [filas x columnas] con pesos aleatorios pequeños
def crear_matriz(filas, cols, escala=0.08):
    return [[random.gauss(0, escala) for _ in range(cols)] for _ in range(filas)]

# Multiplicar matriz A [M x K] por matriz B [K x N] -> resultado [M x N]
def matmul(A, B):
    M, K, N = len(A), len(B), len(B[0])
    C = [[0.0] * N for _ in range(M)]
    for i in range(M):
        for k in range(K):
            a_ik = A[i][k]
            for j in range(N):
                C[i][j] += a_ik * B[k][j]
    return C

# Transponer una matriz [M x N] -> [N x M]
def transponer(A):
    return [list(col) for col in zip(*A)]

# Convertir puntajes en probabilidades que suman 1.0
def softmax(vector):
    max_val = max(vector) # Evita desbordamiento numérico
    exps = [math.exp(x - max_val) for x in vector]
    suma = sum(exps)
    return [e / suma for e in exps]

# Normalizar cada fila para estabilizar los números (LayerNorm simplificado)
def layer_norm(matriz, eps=1e-5):
    salida = []
    for fila in matriz:
        media = sum(fila) / len(fila)
        varianza = sum((x - media) ** 2 for x in fila) / len(fila)
        desv = math.sqrt(varianza + eps)
        salida.append([(x - media) / desv for x in fila])
    return salida


# T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T T
# V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V V


# PORFAVOR DEBEMOS LEER Y APRENDER QUE SIGNIFICA TODOESTO, SI NO SE NOS SALDRA DE LAS MANOS!!!!!!






class MiniTransformerPuro:
    def __init__(self, vocab_size, d_model=16, block_size=8):
        self.vocab_size = vocab_size
        self.d_model = d_model       # Tamaño del vector de cada token
        self.block_size = block_size # Memoria máxima (ventana de contexto)

        # 1. Tablas de Embeddings (significado + posición)
        self.token_emb = crear_matriz(vocab_size, d_model)
        self.pos_emb = crear_matriz(block_size, d_model)

        # 2. Pesos de Autoatención (Query, Key, Value y Proyección)
        self.Wq = crear_matriz(d_model, d_model)
        self.Wk = crear_matriz(d_model, d_model)
        self.Wv = crear_matriz(d_model, d_model)
        self.Wo = crear_matriz(d_model, d_model)

        # 3. Pesos de la Red Feed-Forward (expande 4x y vuelve a d_model)
        self.W1 = crear_matriz(d_model, d_model * 4)
        self.W2 = crear_matriz(d_model * 4, d_model)

        # 4. Capa final que traduce vectores de vuelta a puntajes del vocabulario
        self.lm_head = crear_matriz(d_model, vocab_size)

    def forward(self, tokens_ids):
        T = len(tokens_ids) # Largo de la secuencia actual
        assert T <= self.block_size, "Secuencia supera la ventana de contexto"

        # PASO A: Sumar Embedding del token + Embedding de su posición
        x = []
        for pos, tok_id in enumerate(tokens_ids):
            vec = [self.token_emb[tok_id][j] + self.pos_emb[pos][j] for j in range(self.d_model)]
            x.append(vec)

        # PASO B: Self-Attention (Cada token mira solo a los tokens anteriores)
        x_norm = layer_norm(x)
        Q = matmul(x_norm, self.Wq)
        K = matmul(x_norm, self.Wk)
        V = matmul(x_norm, self.Wv)

        # Calcular afinidad entre palabras: (Q * K^T) / sqrt(d_model)
        scores = matmul(Q, transponer(K))
        escala = math.sqrt(self.d_model)
        
        pesos_atencion = []
        for i in range(T):
            fila_scores = []
            for j in range(T):
                if j > i:
                    # Máscara causal: prohibido mirar palabras del futuro
                    fila_scores.append(-1e9)
                else:
                    fila_scores.append(scores[i][j] / escala)
            pesos_atencion.append(softmax(fila_scores))

        atencion = matmul(pesos_atencion, V)
        atencion_proj = matmul(atencion, self.Wo)

        # Conexión residual (sumar la entrada original)
        x = [[x[i][j] + atencion_proj[i][j] for j in range(self.d_model)] for i in range(T)]

        # PASO C: Red Feed-Forward con activación ReLU
        x_norm2 = layer_norm(x)
        oculta = matmul(x_norm2, self.W1)
        # ReLU: convierte números negativos en 0
        oculta = [[max(0.0, val) for val in fila] for fila in oculta]
        ff_salida = matmul(oculta, self.W2)

        # Segunda conexión residual
        x = [[x[i][j] + ff_salida[i][j] for j in range(self.d_model)] for i in range(T)]

        # PASO D: Proyectar al tamaño del vocabulario (Logits)
        logits = matmul(layer_norm(x), self.lm_head)
        return logits




# SEPARAMOS LOS PASOS DE ESTA MONDA



# 1. Cargar vocabulario del Paso 1
with open("vocabulario.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

stoi = vocab["stoi"]
itos = {int(k): v for k, v in vocab["itos"].items()}
vocab_size = len(stoi)

# 2. Cargar datos binarios del Paso 1
train_data = array.array("H")
with open("train.bin", "rb") as f:
    train_data.fromfile(f, 100) # Leemos los primeros 100 tokens de prueba

# 3. Instanciar el motor
modelo = MiniTransformerPuro(vocab_size=vocab_size, d_model=16, block_size=8)

# 4. Función para generar texto autorregresivamente
def generar_texto(inicio_ids, nuevos_tokens=20):
    contexto = list(inicio_ids)
    for _ in range(nuevos_tokens):
        # Recortar al tamaño máximo de ventana (block_size)
        ventana = contexto[-modelo.block_size:]
        
        # Pasar por el Transformer
        logits = modelo.forward(ventana)
        
        # Tomar los puntajes del último token y convertirlos a probabilidades
        probs = softmax(logits[-1])
        
        # Elegir el siguiente token según su probabilidad
        siguiente_id = random.choices(range(vocab_size), weights=probs, k=1)[0]
        contexto.append(siguiente_id)
        
    return "".join(itos[i] for i in contexto)

# --- EJECUCIÓN DE PRUEBA ---
semilla = list(train_data[:4])
print("Texto inicial:", "".join(itos[i] for i in semilla))
print("Generación (sin entrenar aún):", generar_texto(semilla, nuevos_tokens=25))
