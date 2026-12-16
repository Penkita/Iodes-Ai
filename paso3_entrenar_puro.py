import array
import json
import math
import random

random.seed(42)

class Valor:
    def __init__(self, data, _hijos=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_hijos)

    def __add__(self, otro):
        otro = otro if isinstance(otro, Valor) else Valor(otro)
        out = Valor(self.data + otro.data, (self, otro), "+")
        def _backward():
            self.grad += out.grad
            otro.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, otro):
        otro = otro if isinstance(otro, Valor) else Valor(otro)
        out = Valor(self.data * otro.data, (self, otro), "*")
        def _backward():
            self.grad += otro.data * out.grad
            otro.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, exponente):
        out = Valor(self.data ** exponente, (self,), f"**{exponente}")
        def _backward():
            self.grad += (exponente * (self.data ** (exponente - 1))) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Valor(0.0 if self.data < 0 else self.data, (self,), "ReLU")
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(min(self.data, 20.0)) # Evita desbordamiento numérico
        out = Valor(e, (self,), "exp")
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        val = max(self.data, 1e-12) # Evita log(0)
        out = Valor(math.log(val), (self,), "log")
        def _backward():
            self.grad += (1.0 / val) * out.grad
        out._backward = _backward
        return out

    def __neg__(self): return self * -1.0
    def __sub__(self, otro): return self + (-otro)
    def __truediv__(self, otro): return self * (otro ** -1)
    def __radd__(self, otro): return self + otro
    def __rmul__(self, otro): return self * otro

    def backward(self):
        topo = []
        visitados = set()
        def construir_topo(v):
            if v not in visitados:
                visitados.add(v)
                for hijo in v._prev:
                    construir_topo(hijo)
                topo.append(v)
        construir_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


# Separacion

def crear_matriz(filas, cols, escala=0.08):
    return [[Valor(random.gauss(0, escala)) for _ in range(cols)] for _ in range(filas)]

def matmul(A, B):
    M, K, N = len(A), len(B), len(B[0])
    C = [[Valor(0.0) for _ in range(N)] for _ in range(M)]
    for i in range(M):
        for k in range(K):
            for j in range(N):
                C[i][j] = C[i][j] + (A[i][k] * B[k][j])
    return C

def transponer(A):
    return [list(col) for col in zip(*A)]

def softmax_valor(vector):
    max_val = max(v.data for v in vector)
    exps = [(v - max_val).exp() for v in vector]
    suma = sum(exps)
    return [e / suma for e in exps]

class MiniTransformerEntrenable:
    def __init__(self, vocab_size, d_model=8, block_size=6):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.block_size = block_size

        self.token_emb = crear_matriz(vocab_size, d_model)
        self.pos_emb = crear_matriz(block_size, d_model)

        self.Wq = crear_matriz(d_model, d_model)
        self.Wk = crear_matriz(d_model, d_model)
        self.Wv = crear_matriz(d_model, d_model)
        self.Wo = crear_matriz(d_model, d_model)

        self.W1 = crear_matriz(d_model, d_model * 2)
        self.W2 = crear_matriz(d_model * 2, d_model)
        self.lm_head = crear_matriz(d_model, vocab_size)

    def parametros(self):
        matrices = [
            self.token_emb, self.pos_emb, self.Wq, self.Wk,
            self.Wv, self.Wo, self.W1, self.W2, self.lm_head
        ]
        return [p for mat in matrices for fila in mat for p in fila]

    def forward(self, tokens_ids):
        T = len(tokens_ids)
        x = [[self.token_emb[tok][j] + self.pos_emb[pos][j] for j in range(self.d_model)]
             for pos, tok in enumerate(tokens_ids)]

        # Self-Attention causal
        Q = matmul(x, self.Wq)
        K = matmul(x, self.Wk)
        V = matmul(x, self.Wv)

        scores = matmul(Q, transponer(K))
        escala = math.sqrt(self.d_model)
        
        pesos_atencion = []
        for i in range(T):
            fila = []
            for j in range(T):
                if j > i:
                    fila.append(Valor(-1e9))
                else:
                    fila.append(scores[i][j] * (1.0 / escala))
            pesos_atencion.append(softmax_valor(fila))

        atencion = matmul(pesos_atencion, V)
        proj = matmul(atencion, self.Wo)
        x = [[x[i][j] + proj[i][j] for j in range(self.d_model)] for i in range(T)]

        # Feed-Forward con ReLU
        oculta = [[val.relu() for val in fila] for fila in matmul(x, self.W1)]
        ff_out = matmul(oculta, self.W2)
        x = [[x[i][j] + ff_out[i][j] for j in range(self.d_model)] for i in range(T)]

        return matmul(x, self.lm_head)


# Separacion 2


# 1. Cargar vocabulario y datos del Paso 1
with open("vocabulario.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

stoi = vocab["stoi"]
itos = {int(k): v for k, v in vocab["itos"].items()}
vocab_size = len(stoi)

train_data = array.array("H")
with open("train.bin", "rb") as f:
    try:
        while True:
            train_data.fromfile(f, 1024)
    except EOFError:
        pass

# 2. Inicializar modelo (dimensiones compactas para correr rápido en Python puro)
modelo = MiniTransformerEntrenable(vocab_size=vocab_size, d_model=16, block_size=16)
params = modelo.parametros()
print(f"Total de parámetros entrenables: {len(params)}")

# 3. Bucle de entrenamiento
learning_rate = 0.05
pasos = 2000

for paso in range(pasos):
    # Elegir un fragmento aleatorio del texto
    idx = random.randint(0, len(train_data) - modelo.block_size - 1)
    x_ids = list(train_data[idx : idx + modelo.block_size])
    y_ids = list(train_data[idx + 1 : idx + 1 + modelo.block_size])

    # Forward pass
    logits = modelo.forward(x_ids)

    # Calcular pérdida promedio (Cross-Entropy Loss)
    loss_total = Valor(0.0)
    for t in range(modelo.block_size):
        probs = softmax_valor(logits[t])
        prob_correcta = probs[y_ids[t]]
        loss_total = loss_total - prob_correcta.log()
    loss = loss_total * (1.0 / modelo.block_size)

    # Limpiar gradientes anteriores y calcular los nuevos (Backpropagation)
    for p in params:
        p.grad = 0.0
    loss.backward()

    # Actualizar pesos (Stochastic Gradient Descent)
    for p in params:
        p.data -= learning_rate * p.grad

    if paso % 30 == 0 or paso == pasos - 1:
        print(f"Paso {paso:3d} | Error (Loss): {loss.data:.4f}")

# 4. Guardar los pesos entrenados en JSON puro
pesos_guardados = {
    "d_model": modelo.d_model,
    "block_size": modelo.block_size,
    "token_emb": [[v.data for v in fila] for fila in modelo.token_emb],
    "pos_emb": [[v.data for v in fila] for fila in modelo.pos_emb],
    "Wq": [[v.data for v in fila] for fila in modelo.Wq],
    "Wk": [[v.data for v in fila] for fila in modelo.Wk],
    "Wv": [[v.data for v in fila] for fila in modelo.Wv],
    "Wo": [[v.data for v in fila] for fila in modelo.Wo],
    "W1": [[v.data for v in fila] for fila in modelo.W1],
    "W2": [[v.data for v in fila] for fila in modelo.W2],
    "lm_head": [[v.data for v in fila] for fila in modelo.lm_head],
}

with open("pesos_preentrenados.json", "w", encoding="utf-8") as f:
    json.dump(pesos_guardados, f)

print("¡Entrenamiento terminado y pesos guardados en pesos_preentrenados.json!")
