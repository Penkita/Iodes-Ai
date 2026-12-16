"""Motor de IODES AI: el «cerebro» completo en Python puro.

Todo usa solo la biblioteca estándar. Se lee de arriba hacia abajo:

  1. Autograd ............ cómo se calculan los gradientes (cómo aprende).
  2. Operaciones ......... sumas, productos, softmax y la función de pérdida.
  3. Modelo .............. el mini Transformer (cómo predice).
  4. Optimizador ......... Adam y el programa de learning rate.
  5. Datos y generación .. texto <-> números y cómo se escribe una respuesta.
"""
import array
import gc
import json
import math
import os
import random
from contextlib import contextmanager
from operator import mul
from pathlib import Path

import config as C


# =============================================================================
# 1. Autograd
# =============================================================================
def _nada():
    pass


class Valor:
    """Un número que recuerda cómo se calculó.

    `data` es el número y `grad` indica cuánto cambia el error final si este
    número sube un poquito. Cada operación guarda una función `_backward` que
    reparte el gradiente a los números de los que salió (regla de la cadena).
    """

    __slots__ = ("data", "grad", "_backward", "_prev")

    def __init__(self, data, _hijos=()):
        self.data = float(data)
        self.grad = 0.0
        self._backward = _nada
        self._prev = _hijos  # de qué números salió (tupla vacía si es un peso)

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

    def __rsub__(self, otro):
        return (-self) + otro

    def __truediv__(self, otro):
        return self * (otro ** -1)

    def __rtruediv__(self, otro):
        return (self ** -1) * otro

    __radd__ = __add__
    __rmul__ = __mul__

    def backward(self):
        """Reparte el gradiente desde este nodo hasta los pesos.

        Usa una pila en vez de recursión (así no aparece RecursionError) y, al
        terminar, desconecta el grafo para liberar memoria. Por eso solo se
        puede llamar una vez por cada cálculo.
        """
        orden, vistos, pila = [], set(), [(self, False)]
        while pila:
            v, listo = pila.pop()
            if listo:
                orden.append(v)
            elif v not in vistos:
                vistos.add(v)
                pila.append((v, True))
                # Los pesos (sin hijos) no necesitan visitarse.
                pila.extend((h, False) for h in v._prev if h._prev and h not in vistos)
        self.grad = 1.0
        for v in reversed(orden):
            v._backward()
            v._backward, v._prev = _nada, ()


@contextmanager
def sin_recolector():
    """Pausa el recolector de basura de Python mientras se entrena.

    Entrenar crea cientos de miles de objetos y el recolector los revisa una y
    otra vez sin encontrar nada que borrar. Pausarlo hace el paso unas dos veces
    más rápido; la memoria se libera igual porque `backward` desconecta el grafo.
    """
    estaba_activo = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if estaba_activo:
            gc.enable()


# =============================================================================
# 2. Operaciones sobre listas de Valor
#    Cada una crea UN solo nodo aunque sume muchos números: menos memoria y
#    bastante más rápido que encadenar sumas y multiplicaciones sueltas.
# =============================================================================
def suma(valores):
    out = Valor(sum(v.data for v in valores), tuple(valores))

    def _backward():
        g = out.grad
        for v in valores:
            v.grad += g
    out._backward = _backward
    return out


def suma_productos(a, b):
    """Producto punto: a[0]*b[0] + a[1]*b[1] + ..."""
    out = Valor(sum([x.data * y.data for x, y in zip(a, b)]), tuple(a) + tuple(b))

    def _backward():
        g = out.grad
        for x, y in zip(a, b):
            x.grad += y.data * g
            y.grad += x.data * g
    out._backward = _backward
    return out


def matmul(A, B):
    """Multiplicación de matrices (listas de filas)."""
    columnas = list(zip(*B))
    return [[suma_productos(fila, col) for col in columnas] for fila in A]


def softmax_valor(vector):
    """Convierte puntajes en probabilidades que suman 1."""
    m = max(v.data for v in vector)
    exps = [(v - m).exp() for v in vector]
    inverso = suma(exps) ** -1
    return [e * inverso for e in exps]


def entropia_cruzada(logits, objetivo):
    """Pérdida: -log(probabilidad que el modelo dio al carácter correcto).

    Si el modelo está seguro y acierta, vale casi 0. Su gradiente es muy simple:
    (probabilidad - 1) para el carácter correcto y (probabilidad) para el resto.
    """
    m = max(v.data for v in logits)
    exps = [math.exp(v.data - m) for v in logits]
    z = sum(exps)
    out = Valor(math.log(z) - (logits[objetivo].data - m), tuple(logits))

    def _backward():
        g = out.grad
        for v, e in zip(logits, exps):
            v.grad += g * e / z
        logits[objetivo].grad -= g
    out._backward = _backward
    return out


# =============================================================================
# 3. Modelo
# =============================================================================
def _dot(a, b):
    return sum(map(mul, a, b))


def _matmul_f(A, columnas_b):
    return [[_dot(fila, col) for col in columnas_b] for fila in A]


class MiniTransformer:
    """Transformer autorregresivo de caracteres: 1 bloque y 1 cabeza de atención.

    Recibe caracteres y, para cada posición, puntúa cuál podría ser el
    siguiente. `vocab` es un texto con todos los caracteres que conoce; el
    número de cada carácter es su posición dentro de ese texto.
    """

    def __init__(self, vocab, d_model, block_size):
        self.vocab = vocab
        self.stoi = {c: i for i, c in enumerate(vocab)}  # carácter -> número
        self.d_model = d_model
        self.block_size = block_size
        for nombre, (filas, cols) in self.formas().items():
            escala = 0.1 if nombre.endswith("_emb") else 1.0 / math.sqrt(filas)
            setattr(self, nombre,
                    [[Valor(random.gauss(0, escala)) for _ in range(cols)]
                     for _ in range(filas)])

    def formas(self):
        """Tamaño (filas, columnas) de cada matriz de pesos."""
        d, v = self.d_model, len(self.vocab)
        return {
            "token_emb": (v, d),                # significado de cada carácter
            "pos_emb": (self.block_size, d),    # significado de cada posición
            "Wq": (d, d),                       # atención: «qué busco»
            "Wk": (d, d),                       # atención: «qué ofrezco»
            "Wv": (d, d),                       # atención: «qué entrego»
            "Wo": (d, d),                       # salida de la atención
            "W1": (d, 2 * d),                   # red feed-forward (expande)
            "W2": (2 * d, d),                   # red feed-forward (reduce)
            "lm_head": (d, v),                  # puntaje de cada carácter
        }

    # ---- parámetros, guardado y carga -----------------------------------------
    def parametros(self):
        return [p for n in self.formas() for fila in getattr(self, n) for p in fila]

    def guardar(self, ruta):
        """Guarda pesos y vocabulario juntos, para que nunca se desincronicen."""
        datos = {"d_model": self.d_model, "block_size": self.block_size,
                 "vocab": self.vocab}
        for n in self.formas():
            datos[n] = [[round(v.data, 6) for v in fila] for fila in getattr(self, n)]
        ruta = Path(ruta)
        temporal = ruta.with_name(ruta.name + ".tmp")
        temporal.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
        os.replace(temporal, ruta)  # si se corta a medias, el original queda intacto

    @classmethod
    def cargar(cls, ruta):
        """Carga un modelo y comprueba que las matrices midan lo que dicen."""
        ruta = Path(ruta)
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta.name}.")
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        m = cls.__new__(cls)
        try:
            m.vocab = datos["vocab"]
            m.d_model = datos["d_model"]
            m.block_size = datos["block_size"]
            m.stoi = {c: i for i, c in enumerate(m.vocab)}
            for n, (filas, cols) in m.formas().items():
                matriz = datos[n]
                if len(matriz) != filas or any(len(f) != cols for f in matriz):
                    raise ValueError(f"'{n}' no mide {filas}x{cols}")
                setattr(m, n, [[Valor(x) for x in fila] for fila in matriz])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{ruta.name} está incompleto o no coincide consigo mismo ({error}). "
                "Vuelve a entrenar."
            ) from error
        return m

    def _revisar_largo(self, ids):
        if len(ids) > self.block_size:
            raise ValueError(
                f"Secuencia de {len(ids)} caracteres > block_size={self.block_size}")

    # ---- forward con gradientes (entrenamiento) --------------------------------
    def forward(self, ids, desde=0):
        """Puntajes del siguiente carácter para las posiciones `desde` en adelante."""
        self._revisar_largo(ids)
        d = self.d_model

        # A) Cada carácter = su vector + el vector de su posición.
        x = [[self.token_emb[tok][j] + self.pos_emb[pos][j] for j in range(d)]
             for pos, tok in enumerate(ids)]

        # B) Autoatención causal: la posición i solo mira a las posiciones j <= i.
        Q = matmul(x[desde:], self.Wq)
        K = matmul(x, self.Wk)
        V = matmul(x, self.Wv)
        columnas_v = list(zip(*V))
        escala = 1.0 / math.sqrt(d)
        atencion = []
        for i, q in enumerate(Q, start=desde):
            pesos = softmax_valor([suma_productos(q, K[j]) * escala for j in range(i + 1)])
            atencion.append([suma_productos(pesos, col[:i + 1]) for col in columnas_v])
        proy = matmul(atencion, self.Wo)
        x = [[a + b for a, b in zip(f1, f2)] for f1, f2 in zip(x[desde:], proy)]

        # C) Red feed-forward con ReLU y conexión residual.
        oculta = [[v.relu() for v in fila] for fila in matmul(x, self.W1)]
        ff = matmul(oculta, self.W2)
        x = [[a + b for a, b in zip(f1, f2)] for f1, f2 in zip(x, ff)]

        # D) Puntaje de cada carácter del vocabulario.
        return matmul(x, self.lm_head)

    def perdida_valor(self, x_ids, y_ids, desde=0):
        """Pérdida promedio (con gradientes) de las posiciones t >= desde.

        `desde` sirve para que en el chat solo se entrene la respuesta y no la
        pregunta del usuario.
        """
        logits = self.forward(x_ids, desde)
        perdidas = [entropia_cruzada(fila, y) for fila, y in zip(logits, y_ids[desde:])]
        return suma(perdidas) * (1.0 / len(perdidas))

    # ---- forward sin gradientes (rápido, para usar el modelo) -------------------
    def pesos_float(self):
        """Copia de los pesos como números simples."""
        f = {}
        for n in self.formas():
            filas = [[v.data for v in fila] for fila in getattr(self, n)]
            f[n] = filas if n.endswith("_emb") else list(zip(*filas))
        return f

    def logits_float(self, ids, pesos=None, ver_atencion=None):
        """Lo mismo que `forward`, pero mucho más rápido porque no aprende.

        Si `ver_atencion` es una lista, se llena con los pesos de atención.
        """
        self._revisar_largo(ids)
        f = pesos or self.pesos_float()
        x = [[a + b for a, b in zip(f["token_emb"][t], f["pos_emb"][p])]
             for p, t in enumerate(ids)]
        Q, K, V = (_matmul_f(x, f["Wq"]), _matmul_f(x, f["Wk"]), _matmul_f(x, f["Wv"]))
        columnas_v = list(zip(*V))
        escala = 1.0 / math.sqrt(self.d_model)
        atencion = []
        for i in range(len(ids)):
            puntajes = [_dot(Q[i], K[j]) * escala for j in range(i + 1)]
            m = max(puntajes)
            exps = [math.exp(s - m) for s in puntajes]
            z = sum(exps)
            w = [e / z for e in exps]
            if ver_atencion is not None:
                ver_atencion.append(w)
            atencion.append([_dot(w, col[:i + 1]) for col in columnas_v])
        proy = _matmul_f(atencion, f["Wo"])
        x = [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(x, proy)]
        oculta = [[v if v > 0 else 0.0 for v in fila] for fila in _matmul_f(x, f["W1"])]
        ff = _matmul_f(oculta, f["W2"])
        x = [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(x, ff)]
        return _matmul_f(x, f["lm_head"])

    def perdida_float(self, x_ids, y_ids, desde=0, pesos=None):
        """Igual que `perdida_valor` pero sin gradientes: sirve para medir."""
        logits = self.logits_float(x_ids, pesos)
        total = 0.0
        for t in range(desde, len(x_ids)):
            fila = logits[t]
            m = max(fila)
            total += math.log(sum(math.exp(v - m) for v in fila)) - (fila[y_ids[t]] - m)
        return total / (len(x_ids) - desde)


# =============================================================================
# 4. Optimizador Adam + programa de learning rate
# =============================================================================
class Adam:
    """Ajusta los pesos usando los gradientes y recordando los pasos anteriores."""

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
# 5. Datos y generación
# =============================================================================
def construir_vocab(*textos):
    """Todos los caracteres distintos de los textos, más los de CARACTERES_EXTRA."""
    return "".join(sorted(set(C.CARACTERES_EXTRA).union(*textos)))


def codificar(texto, stoi):
    """Texto -> números. Ignora los caracteres que no estén en el vocabulario."""
    return array.array("H", (stoi[c] for c in texto if c in stoi))


def muestrear_ventana(datos, block_size, rng=random):
    """Un trozo al azar (x) y el mismo trozo desplazado un carácter (y)."""
    if len(datos) < block_size + 1:
        raise ValueError(f"Se necesitan al menos {block_size + 1} caracteres de datos.")
    i = rng.randint(0, len(datos) - block_size - 1)
    return list(datos[i: i + block_size]), list(datos[i + 1: i + 1 + block_size])


def limpiar(texto):
    """Quita los símbolos reservados del formato de chat y los saltos de línea."""
    for simbolo in (C.INICIO, C.SEP, C.FIN):
        texto = texto.replace(simbolo, "")
    return " ".join(texto.split())


def generar(modelo, mensaje, temperatura=C.TEMPERATURA, top_k=C.TOP_K,
            max_tokens=C.MAX_TOKENS, rng=random, pesos=None):
    """Responde a `mensaje`, un carácter cada vez.

    Devuelve (respuesta, caracteres_desconocidos).
    """
    limpio = limpiar(mensaje)
    desconocidos = sorted({c for c in limpio if c not in modelo.stoi})
    contexto = [modelo.stoi[c] for c in C.INICIO + limpio + C.SEP if c in modelo.stoi]
    pesos = pesos or modelo.pesos_float()
    salida = []
    for _ in range(max_tokens):
        logits = modelo.logits_float(contexto[-modelo.block_size:], pesos)[-1]
        orden = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
        if top_k:
            orden = orden[:top_k]
        if temperatura <= 0:
            siguiente = orden[0]
        else:
            m = logits[orden[0]]
            probs = [math.exp((logits[i] - m) / temperatura) for i in orden]
            siguiente = rng.choices(orden, weights=probs, k=1)[0]
        caracter = modelo.vocab[siguiente]
        if caracter == C.FIN:
            break
        salida.append(caracter)
        contexto.append(siguiente)
    return "".join(salida), desconocidos
