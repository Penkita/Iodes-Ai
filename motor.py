"""Motor de IODES AI: autograd, Transformer, Adam y utilidades.

Todo en Python puro (solo biblioteca estándar). Lo importan paso3, paso4,
paso5 y los tests, así no hay código duplicado.
"""
import array
import json
import math
import random
import sys
from operator import mul
from pathlib import Path

import config as C


# =============================================================================
# 1. Autograd
# =============================================================================
def _nada():
    pass


class Valor:
    __slots__ = ("data", "grad", "_backward", "_prev")

    def __init__(self, data, _hijos=()):
        self.data = float(data)
        self.grad = 0.0
        self._backward = _nada
        self._prev = _hijos  # siempre una tupla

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

    def __pow__(self, exponente):
        out = Valor(self.data ** exponente, (self,))

        def _backward():
            self.grad += exponente * (self.data ** (exponente - 1)) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Valor(0.0 if self.data < 0 else self.data, (self,))

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Valor(math.exp(min(self.data, 20.0)), (self,))  # evita desbordar

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        val = max(self.data, 1e-12)  # evita log(0)
        out = Valor(math.log(val), (self,))

        def _backward():
            self.grad += (1.0 / val) * out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, otro):
        return self + (-otro)

    def __truediv__(self, otro):
        return self * (otro ** -1)

    def __radd__(self, otro):
        return self + otro

    def __rmul__(self, otro):
        return self * otro

    def backward(self):
        """Backpropagation con orden topológico ITERATIVO (sin RecursionError)."""
        topo, visitados, pila = [], set(), [(self, False)]
        while pila:
            v, listo = pila.pop()
            if listo:
                topo.append(v)
                continue
            if v in visitados:
                continue
            visitados.add(v)
            pila.append((v, True))
            for h in v._prev:
                pila.append((h, False))
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


def suma(valores):
    """Suma de una lista de Valor en UN solo nodo (en vez de una cadena de sumas)."""
    out = Valor(sum(v.data for v in valores), tuple(valores))

    def _backward():
        g = out.grad
        for v in valores:
            v.grad += g
    out._backward = _backward
    return out


def suma_productos(a, b):
    """Producto punto de dos listas de Valor en UN solo nodo.

    Reemplaza la cadena de `*` y `+` del matmul original: mucho menos nodos
    en el grafo, así que forward y backward son bastante más rápidos.
    """
    out = Valor(sum(x.data * y.data for x, y in zip(a, b)), tuple(a) + tuple(b))

    def _backward():
        g = out.grad
        for x, y in zip(a, b):
            x.grad += y.data * g
            y.grad += x.data * g
    out._backward = _backward
    return out


def matmul(A, B):
    Bt = list(zip(*B))
    return [[suma_productos(fila, col) for col in Bt] for fila in A]


def softmax_valor(vector):
    m = max(v.data for v in vector)
    exps = [(v - m).exp() for v in vector]
    inv = suma(exps) ** -1
    return [e * inv for e in exps]


def crear_matriz(filas, cols, escala):
    return [[Valor(random.gauss(0, escala)) for _ in range(cols)] for _ in range(filas)]


def cargar_matriz(datos):
    return [[Valor(x) for x in fila] for fila in datos]


# =============================================================================
# 2. Modelo
# =============================================================================
NOMBRES = ["token_emb", "pos_emb", "Wq", "Wk", "Wv", "Wo", "W1", "W2", "lm_head"]


def _dot(a, b):
    return sum(map(mul, a, b))


def _matmul_f(A, Bt):
    return [[_dot(fila, col) for col in Bt] for fila in A]


class MiniTransformer:
    """Transformer autorregresivo de caracteres: 1 bloque, 1 cabeza."""

    def __init__(self, vocab_size, d_model, block_size):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.block_size = block_size
        s = 1.0 / math.sqrt(d_model)
        self.token_emb = crear_matriz(vocab_size, d_model, 0.1)
        self.pos_emb = crear_matriz(block_size, d_model, 0.1)
        self.Wq = crear_matriz(d_model, d_model, s)
        self.Wk = crear_matriz(d_model, d_model, s)
        self.Wv = crear_matriz(d_model, d_model, s)
        self.Wo = crear_matriz(d_model, d_model, s)
        self.W1 = crear_matriz(d_model, d_model * 2, s)
        self.W2 = crear_matriz(d_model * 2, d_model, 1.0 / math.sqrt(d_model * 2))
        self.lm_head = crear_matriz(d_model, vocab_size, s)
        self._f = None  # caché de pesos en float para inferencia

    # ---- parámetros / guardado ------------------------------------------------
    def parametros(self):
        return [p for n in NOMBRES for fila in getattr(self, n) for p in fila]

    def a_dict(self):
        d = {"d_model": self.d_model, "block_size": self.block_size}
        for n in NOMBRES:
            d[n] = [[v.data for v in fila] for fila in getattr(self, n)]
        return d

    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(self.a_dict(), f)

    @classmethod
    def cargar(cls, ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            d = json.load(f)
        m = cls.__new__(cls)
        m.d_model = d["d_model"]
        m.block_size = d["block_size"]
        for n in NOMBRES:
            setattr(m, n, cargar_matriz(d[n]))
        m.vocab_size = len(m.token_emb)
        m._f = None
        return m

    # ---- forward con autograd (entrenamiento) ----------------------------------
    def forward(self, tokens_ids):
        T = len(tokens_ids)
        d = self.d_model
        if T > self.block_size:
            raise ValueError(f"Secuencia de {T} tokens > block_size={self.block_size}")
        x = [[self.token_emb[tok][j] + self.pos_emb[pos][j] for j in range(d)]
             for pos, tok in enumerate(tokens_ids)]

        Q, K, V = matmul(x, self.Wq), matmul(x, self.Wk), matmul(x, self.Wv)
        Vt = list(zip(*V))
        escala = 1.0 / math.sqrt(d)

        # Atención causal: la posición i solo mira a j <= i (no se calcula el resto)
        atencion = []
        for i in range(T):
            scores = [suma_productos(Q[i], K[j]) * escala for j in range(i + 1)]
            pesos = softmax_valor(scores)
            atencion.append([suma_productos(pesos, Vt[c][:i + 1]) for c in range(d)])

        proj = matmul(atencion, self.Wo)
        x = [[x[i][j] + proj[i][j] for j in range(d)] for i in range(T)]

        oculta = [[v.relu() for v in fila] for fila in matmul(x, self.W1)]
        ff = matmul(oculta, self.W2)
        x = [[x[i][j] + ff[i][j] for j in range(d)] for i in range(T)]
        return matmul(x, self.lm_head)

    def perdida_valor(self, x_ids, y_ids, desde=0):
        """Entropía cruzada promedio (con grafo) sobre las posiciones t >= desde.

        `desde` permite enmascarar la pregunta y entrenar solo la respuesta.
        Devuelve None si no hay posiciones que entrenar.
        """
        n = len(x_ids) - desde
        if n <= 0:
            return None
        logits = self.forward(x_ids)
        total = None
        for t in range(desde, len(x_ids)):
            fila = logits[t]
            m = max(v.data for v in fila)
            exps = [(v - m).exp() for v in fila]
            nll = suma(exps).log() - (fila[y_ids[t]] - m)  # -log softmax[y]
            total = nll if total is None else total + nll
        return total * (1.0 / n)

    # ---- inferencia sin grafo (rápida) ------------------------------------------
    def preparar_inferencia(self):
        """Copia los pesos a floats. Llamar de nuevo si los pesos cambiaron."""
        f = {"token_emb": [[v.data for v in fila] for fila in self.token_emb],
             "pos_emb": [[v.data for v in fila] for fila in self.pos_emb]}
        for n in NOMBRES[2:]:
            f[n] = list(zip(*[[v.data for v in fila] for fila in getattr(self, n)]))
        self._f = f

    def logits_float(self, tokens_ids):
        if self._f is None:
            self.preparar_inferencia()
        f, d, T = self._f, self.d_model, len(tokens_ids)
        if T > self.block_size:
            raise ValueError(f"Secuencia de {T} tokens > block_size={self.block_size}")
        x = [[a + b for a, b in zip(f["token_emb"][t], f["pos_emb"][p])]
             for p, t in enumerate(tokens_ids)]
        Q, K, V = (_matmul_f(x, f["Wq"]), _matmul_f(x, f["Wk"]), _matmul_f(x, f["Wv"]))
        Vt = list(zip(*V))
        escala = 1.0 / math.sqrt(d)
        att = []
        for i in range(T):
            sc = [_dot(Q[i], K[j]) * escala for j in range(i + 1)]
            m = max(sc)
            ex = [math.exp(s - m) for s in sc]
            z = sum(ex)
            w = [e / z for e in ex]
            att.append([_dot(w, Vt[c][:i + 1]) for c in range(d)])
        proj = _matmul_f(att, f["Wo"])
        x = [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(x, proj)]
        h = [[v if v > 0 else 0.0 for v in fila] for fila in _matmul_f(x, f["W1"])]
        ff = _matmul_f(h, f["W2"])
        x = [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(x, ff)]
        return _matmul_f(x, f["lm_head"])

    def perdida_float(self, x_ids, y_ids, desde=0):
        """Igual que perdida_valor pero sin grafo: sirve para validación."""
        logits = self.logits_float(x_ids)
        total, n = 0.0, 0
        for t in range(desde, len(x_ids)):
            fila = logits[t]
            m = max(fila)
            z = sum(math.exp(v - m) for v in fila)
            total += math.log(z) - (fila[y_ids[t]] - m)
            n += 1
        return total / n if n else 0.0


# =============================================================================
# 3. Optimizador Adam + programa de learning rate
# =============================================================================
class Adam:
    def __init__(self, params, clip=None, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.m = [0.0] * len(params)
        self.v = [0.0] * len(params)
        self.b1, self.b2, self.eps, self.clip = b1, b2, eps, clip
        self.t = 0

    def cero_grad(self):
        for p in self.params:
            p.grad = 0.0

    def paso(self, lr):
        """Un paso de Adam. Devuelve la norma del gradiente (antes de recortar)."""
        self.t += 1
        norma = math.sqrt(sum(p.grad * p.grad for p in self.params))
        esc = 1.0
        if self.clip and norma > self.clip:
            esc = self.clip / norma
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for i, p in enumerate(self.params):
            g = p.grad * esc
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * g * g
            p.data -= lr * (self.m[i] / c1) / (math.sqrt(self.v[i] / c2) + self.eps)
        return norma


def lr_en(paso, total, lr_max, lr_min, warmup):
    """Calentamiento lineal y luego decaimiento coseno."""
    if paso <= warmup:
        return lr_max * paso / max(1, warmup)
    progreso = (paso - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progreso))


# =============================================================================
# 4. Datos: vocabulario y archivos binarios portables
# =============================================================================
def cargar_vocab():
    with open(C.buscar_archivo("vocabulario.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    stoi = d["stoi"]
    itos = {int(k): v for k, v in d["itos"].items()}
    return stoi, itos


def escribir_bin(ruta, ids):
    """Enteros de 16 bits SIEMPRE en little-endian (portable entre equipos)."""
    arr = array.array("H", ids)
    if sys.byteorder == "big":
        arr.byteswap()
    Path(ruta).write_bytes(arr.tobytes())


def leer_bin(ruta):
    arr = array.array("H")
    arr.frombytes(Path(ruta).read_bytes())
    if sys.byteorder == "big":
        arr.byteswap()
    return arr


def muestrear_ventana(datos, block_size, rng=random):
    idx = rng.randint(0, len(datos) - block_size - 2)
    return (list(datos[idx: idx + block_size]),
            list(datos[idx + 1: idx + 1 + block_size]))


# =============================================================================
# 5. Generación (chat)
# =============================================================================
def generar(modelo, stoi, itos, mensaje, temperatura=C.TEMPERATURA,
            top_k=C.TOP_K, max_tokens=C.MAX_TOKENS, rng=random):
    """Responde a `mensaje`. Devuelve (respuesta, caracteres_desconocidos)."""
    limpio = "".join(c for c in mensaje if c not in (C.INICIO, C.SEP, C.FIN))
    desconocidos = sorted({c for c in limpio if c not in stoi})
    prompt = C.INICIO + limpio + C.SEP
    contexto = [stoi[c] for c in prompt if c in stoi]

    modelo.preparar_inferencia()
    t = max(temperatura, 1e-3)  # evita división por cero
    salida = []
    for _ in range(max_tokens):
        logits = modelo.logits_float(contexto[-modelo.block_size:])[-1]
        orden = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
        if top_k and top_k < len(orden):
            orden = orden[:top_k]
        m = max(logits[i] for i in orden)
        pesos = [math.exp((logits[i] - m) / t) for i in orden]
        sig = rng.choices(orden, weights=pesos, k=1)[0]
        car = itos[sig]
        if car == C.FIN:
            break
        salida.append(car)
        contexto.append(sig)
    return "".join(salida), desconocidos