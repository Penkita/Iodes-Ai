import json
import math
import random

# --- 1. MOTOR AUTOGRAD Y TRANSFORMER (Misma base del Paso 3) ---
class Valor:
    def __init__(self, data, _hijos=()):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_hijos)

    def __add__(self, otro):
        otro = otro if isinstance(otro, Valor) else Valor(otro)
        out = Valor(self.data + otro.data, (self, otro))
        def _backward():
            self.grad += out.grad
            otro.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, otro):
        otro = otro if isinstance(otro, Valor) else Valor(otro)
        out = Valor(self.data * otro.data, (self, otro))
        def _backward():
            self.grad += otro.data * out.grad
            otro.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, exp):
        out = Valor(self.data ** exp, (self,))
        def _backward():
            self.grad += (exp * (self.data ** (exp - 1))) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Valor(0.0 if self.data < 0 else self.data, (self,))
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Valor(math.exp(min(self.data, 20.0)), (self,))
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        val = max(self.data, 1e-12)
        out = Valor(math.log(val), (self,))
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
        topo, visitados = [], set()
        def construir(v):
            if v not in visitados:
                visitados.add(v)
                for h in v._prev: construir(h)
                topo.append(v)
        construir(self)
        self.grad = 1.0
        for v in reversed(topo): v._backward()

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

def cargar_matriz(datos):
    return [[Valor(val) for val in fila] for fila in datos]

class MiniTransformerChat:
    def __init__(self, pesos_dict):
        self.d_model = pesos_dict["d_model"]
        self.block_size = pesos_dict["block_size"]
        self.token_emb = cargar_matriz(pesos_dict["token_emb"])
        self.pos_emb = cargar_matriz(pesos_dict["pos_emb"])
        self.Wq = cargar_matriz(pesos_dict["Wq"])
        self.Wk = cargar_matriz(pesos_dict["Wk"])
        self.Wv = cargar_matriz(pesos_dict["Wv"])
        self.Wo = cargar_matriz(pesos_dict["Wo"])
        self.W1 = cargar_matriz(pesos_dict["W1"])
        self.W2 = cargar_matriz(pesos_dict["W2"])
        self.lm_head = cargar_matriz(pesos_dict["lm_head"])

    def parametros(self):
        mats = [self.token_emb, self.pos_emb, self.Wq, self.Wk, self.Wv, self.Wo, self.W1, self.W2, self.lm_head]
        return [p for m in mats for f in m for p in f]

    def forward(self, tokens_ids):
        T = len(tokens_ids)
        x = [[self.token_emb[tok][j] + self.pos_emb[pos][j] for j in range(self.d_model)]
             for pos, tok in enumerate(tokens_ids)]

        Q, K, V = matmul(x, self.Wq), matmul(x, self.Wk), matmul(x, self.Wv)
        scores = matmul(Q, transponer(K))
        escala = math.sqrt(self.d_model)

        pesos_atencion = []
        for i in range(T):
            fila = [Valor(-1e9) if j > i else scores[i][j] * (1.0 / escala) for j in range(T)]
            pesos_atencion.append(softmax_valor(fila))

        proj = matmul(matmul(pesos_atencion, V), self.Wo)
        x = [[x[i][j] + proj[i][j] for j in range(self.d_model)] for i in range(T)]

        oculta = [[val.relu() for val in fila] for fila in matmul(x, self.W1)]
        ff_out = matmul(oculta, self.W2)
        x = [[x[i][j] + ff_out[i][j] for j in range(self.d_model)] for i in range(T)]
        return matmul(x, self.lm_head)

# --- 2. CARGAR VOCABULARIO Y PESOS PREENTRENADOS ---
with open("vocabulario.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

stoi = vocab["stoi"]
itos = {int(k): v for k, v in vocab["itos"].items()}

with open("pesos_preentrenados.json", "r", encoding="utf-8") as f:
    pesos = json.load(f)

# Asegurar que los símbolos especiales «, » y § existan en el vocabulario
for simbolo in ["«", "»", "§"]:
    if simbolo not in stoi:
        nuevo_id = len(stoi)
        stoi[simbolo] = nuevo_id
        itos[nuevo_id] = simbolo
        pesos["token_emb"].append([random.gauss(0, 0.08) for _ in range(pesos["d_model"])])
        for fila in pesos["lm_head"]:
            fila.append(random.gauss(0, 0.08))

modelo = MiniTransformerChat(pesos)
params = modelo.parametros()

# --- 3. PASO 4: AJUSTE FINO CON ENMASCARAMIENTO (LOSS MASKING) ---
with open("chat_puro.txt", "r", encoding="utf-8") as f:
    lineas_chat = [l.strip() for l in f if l.strip()]

print("Iniciando ajuste fino de chat (Supervised Fine-Tuning)...")
lr_chat = 0.01 # Tasa de aprendizaje más suave que en el preentrenamiento

for epoca in range(15):
    loss_epoca = 0.0
    for linea in lineas_chat:
        # Separar pregunta del usuario y respuesta esperada
        partes = linea.split("»")
        if len(partes) != 2: continue
        
        pregunta_ids = [stoi[c] for c in (partes[0] + "»") if c in stoi]
        respuesta_ids = [stoi[c] for c in partes[1] if c in stoi]
        
        secuencia_completa = pregunta_ids + respuesta_ids
        # Recortar al máximo block_size del modelo
        secuencia = secuencia_completa[-modelo.block_size - 1:]
        if len(secuencia) < 2: continue

        x_ids = secuencia[:-1]
        y_ids = secuencia[1:]

        # Calcular dónde empieza realmente la respuesta para enmascarar al usuario
        inicio_resp = max(0, len(pregunta_ids) - 1 - max(0, len(secuencia_completa) - modelo.block_size - 1))

        logits = modelo.forward(x_ids)
        loss_turno = Valor(0.0)
        tokens_entrenados = 0

        for t in range(len(x_ids)):
            # Solo calculamos error si el token objetivo pertenece al asistente
            if t >= inicio_resp:
                probs = softmax_valor(logits[t])
                loss_turno = loss_turno - probs[y_ids[t]].log()
                tokens_entrenados += 1

        if tokens_entrenados > 0:
            loss_turno = loss_turno * (1.0 / tokens_entrenados)
            for p in params: p.grad = 0.0
            loss_turno.backward()
            for p in params: p.data -= lr_chat * p.grad
            loss_epoca += loss_turno.data

    if epoca % 5 == 0 or epoca == 14:
        print(f"Época {epoca:2d} | Error promedio de respuesta: {loss_epoca / max(1, len(lineas_chat)):.4f}")

# --- 4. PASO 5: CONSOLA DE CHAT INTERACTIVA (INFERENCIA CON TEMPERATURA) ---
def responder(mensaje_usuario, temperatura=0.7, max_tokens=20):
    prompt = f"«{mensaje_usuario}»"
    contexto = [stoi[c] for c in prompt if c in stoi]
    respuesta_generada = []

    for _ in range(max_tokens):
        ventana = contexto[-modelo.block_size:]
        logits = modelo.forward(ventana)
        
        # Aplicar temperatura (valores bajos = más predecible; altos = más creativo)
        ultimos_logits = [v.data / temperatura for v in logits[-1]]
        max_l = max(ultimos_logits)
        exps = [math.exp(l - max_l) for l in ultimos_logits]
        suma = sum(exps)
        probs = [e / suma for e in exps]

        siguiente_id = random.choices(range(len(stoi)), weights=probs, k=1)[0]
        caracter = itos[siguiente_id]

        # Condición de parada al detectar el símbolo de fin §
        if caracter == "§":
            break

        respuesta_generada.append(caracter)
        contexto.append(siguiente_id)

    return "".join(respuesta_generada)

print("\n--- MOTOR DE CHAT LISTO (Escribe 'salir' para terminar) ---")
while True:
    entrada = input("Tú: ")
    if entrada.lower() == "salir":
        break
    print("IA:", responder(entrada))
