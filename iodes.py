"""IODES AI: un solo programa para todo.

    python iodes.py explorar "Hola"   ver por dentro cómo «piensa» el modelo
    python iodes.py entrenar          pre-entrenar con Datos.txt (lento)
    python iodes.py ajustar           enseñarle los diálogos de Chat_puro.txt
    python iodes.py evaluar           medir cuántos diálogos responde bien
    python iodes.py chat              conversar y corregirlo

El funcionamiento interno está en `motor.py` y los números ajustables en
`config.py`.
"""
import argparse
import math
import random
import shutil
import sys
import time

import config as C
import motor as M


# =============================================================================
# Diálogos:  «pregunta»respuesta§  (uno por línea)
# =============================================================================
def partir_linea(linea):
    """'«hola»adiós§' -> ('hola', 'adiós'). Devuelve None si no es un diálogo."""
    linea = linea.strip()
    if not (linea.startswith(C.INICIO) and linea.endswith(C.FIN) and C.SEP in linea):
        return None
    pregunta, respuesta = linea[1:-1].split(C.SEP, 1)
    return pregunta, respuesta


def leer_chat(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return [par for par in map(partir_linea, f) if par]


def guardar_ejemplo(ruta, pregunta, respuesta):
    """Añade un diálogo. Si la pregunta ya existía, reemplaza su respuesta."""
    with open(ruta, "r", encoding="utf-8") as f:
        lineas = f.read().splitlines()
    nueva = f"{C.INICIO}{pregunta}{C.SEP}{respuesta}{C.FIN}"
    resultado, puesta = [], False
    for linea in lineas:
        par = partir_linea(linea)
        if par and par[0] == pregunta:
            if not puesta:
                resultado.append(nueva)
                puesta = True
        else:
            resultado.append(linea)
    if not puesta:
        resultado.append(nueva)
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(resultado) + "\n")


def tokenizar(modelo, pregunta, respuesta):
    """Un diálogo -> (entrada, objetivo, desde): solo se aprende desde `desde`."""
    inicio = M.codificar(C.INICIO + pregunta + C.SEP, modelo.stoi)
    resto = M.codificar(respuesta + C.FIN, modelo.stoi)
    secuencia = list(inicio) + list(resto)
    if len(secuencia) > modelo.block_size + 1:
        raise ValueError(
            f"El diálogo «{pregunta}» es demasiado largo "
            f"({len(secuencia)} caracteres, máximo {modelo.block_size + 1}).")
    return secuencia[:-1], secuencia[1:], len(inicio) - 1


def entrenar_lote(modelo, optimizador, lote, lr):
    """Un paso de aprendizaje con varios ejemplos. Devuelve la pérdida media."""
    total = 0.0
    with M.sin_recolector():
        optimizador.cero_grad()
        for x, y, desde in lote:
            perdida = modelo.perdida_valor(x, y, desde) * (1.0 / len(lote))
            total += perdida.data
            perdida.backward()  # los gradientes se acumulan en los pesos
        optimizador.paso(lr)
    return total


def repaso_del_corpus(datos, block_size):
    """Trozos al azar del corpus, con el mismo formato que un diálogo tokenizado."""
    return [(*M.muestrear_ventana(datos, block_size), 0) for _ in range(C.REPASO_CORPUS)]


def contar_aciertos(modelo, pares):
    """Cuántas preguntas responde EXACTAMENTE como se le enseñó."""
    pesos = modelo.pesos_float()
    return sum(M.generar(modelo, p, temperatura=0, pesos=pesos)[0] == r
               for p, r in pares)


def cargar_modelo_de_chat():
    """El modelo ajustado si existe; si no, el pre-entrenado."""
    ruta = C.buscar_archivo(C.PESOS_CHAT)
    if ruta.exists():
        return M.MiniTransformer.cargar(ruta)
    ruta = C.buscar_archivo(C.PESOS_BASE)
    if not ruta.exists():
        sys.exit("No hay modelo todavía. Ejecuta: python iodes.py entrenar")
    print("Aviso: aún no se ha hecho el ajuste con diálogos "
          "(python iodes.py ajustar); las respuestas no tendrán sentido.")
    return M.MiniTransformer.cargar(ruta)


def leer_texto(nombre):
    with open(C.buscar_archivo(nombre), "r", encoding="utf-8") as f:
        return f.read()


def dividir_corpus(modelo):
    datos = M.codificar(leer_texto(C.CORPUS), modelo.stoi)
    corte = int((1 - C.FRACCION_VAL) * len(datos))
    return datos[:corte], datos[corte:]


def ventanas_de_validacion(datos, block_size):
    rng = random.Random(C.SEMILLA)  # siempre las mismas, para poder comparar
    return [M.muestrear_ventana(datos, block_size, rng) for _ in range(C.EVAL_VENTANAS)]


def perdida_media(modelo, ventanas):
    pesos = modelo.pesos_float()
    return sum(modelo.perdida_float(x, y, pesos=pesos) for x, y in ventanas) / len(ventanas)


# =============================================================================
# Comandos
# =============================================================================
def cmd_entrenar(args):
    """Pre-entrenamiento: aprende cómo se escribe en español leyendo el corpus."""
    random.seed(C.SEMILLA)
    vocab = M.construir_vocab(leer_texto(C.CORPUS), leer_texto(C.CHAT))
    modelo = M.MiniTransformer(vocab, C.D_MODEL, C.BLOCK_SIZE)
    train, val = dividir_corpus(modelo)
    ventanas = ventanas_de_validacion(val, modelo.block_size)
    params = modelo.parametros()
    optimizador = M.Adam(params, clip=C.CLIP)
    salida = C.BASE / args.salida
    if salida.exists():
        respaldo = salida.with_name(salida.name + ".bak")
        shutil.copy2(salida, respaldo)
        print(f"Copia del modelo anterior en {respaldo.name}")
    print(f"Vocabulario: {len(vocab)} caracteres | parámetros: {len(params)} | "
          f"corpus: {len(train) + len(val)} caracteres")

    mejor, comienzo = float("inf"), time.time()
    for paso in range(1, args.pasos + 1):
        lote = [(*M.muestrear_ventana(train, modelo.block_size), 0) for _ in range(C.BATCH)]
        lr = M.lr_en(paso, args.pasos, C.LR, C.LR_MIN, min(C.WARMUP, args.pasos // 10))
        perdida = entrenar_lote(modelo, optimizador, lote, lr)
        if paso == 1 or paso % C.EVAL_CADA == 0 or paso == args.pasos:
            validacion = perdida_media(modelo, ventanas)
            minutos = (time.time() - comienzo) / 60
            faltan = minutos / paso * (args.pasos - paso)
            marca = ""
            if validacion < mejor:
                mejor = validacion
                modelo.guardar(salida)
                marca = "  (guardado)"
            print(f"Paso {paso:5d}/{args.pasos} | pérdida {perdida:.3f} | "
                  f"validación {validacion:.3f} | {minutos:.1f} min, "
                  f"faltan ~{faltan:.0f}{marca}", flush=True)
    print(f"Listo. Mejor validación {mejor:.3f}. Pesos en {salida.name}")
    print("Siguiente paso: python iodes.py ajustar")


def cmd_ajustar(args):
    """Ajuste fino: aprende a contestar los diálogos de Chat_puro.txt."""
    random.seed(C.SEMILLA)
    modelo = M.MiniTransformer.cargar(C.buscar_archivo(C.PESOS_BASE))
    pares = leer_chat(C.buscar_archivo(C.CHAT))
    if not pares:
        sys.exit(f"No hay diálogos válidos en {C.CHAT}.")
    ejemplos = [tokenizar(modelo, p, r) for p, r in pares]
    corpus, _ = dividir_corpus(modelo)
    params = modelo.parametros()
    optimizador = M.Adam(params, clip=C.CLIP)

    mejor, mejores_pesos, sin_mejora = float("inf"), None, 0
    for epoca in range(1, args.epocas + 1):
        random.shuffle(ejemplos)
        for i in range(0, len(ejemplos), C.FT_BATCH):
            lote = ejemplos[i:i + C.FT_BATCH] + repaso_del_corpus(corpus, modelo.block_size)
            entrenar_lote(modelo, optimizador, lote, C.FT_LR)
        pesos = modelo.pesos_float()
        perdida = sum(modelo.perdida_float(x, y, d, pesos)
                      for x, y, d in ejemplos) / len(ejemplos)
        if perdida < mejor - 1e-3:
            mejor, mejores_pesos, sin_mejora = perdida, [p.data for p in params], 0
        else:
            sin_mejora += 1
        if epoca == 1 or epoca % 10 == 0:
            print(f"Época {epoca:3d} | pérdida {perdida:.3f} | "
                  f"aciertos {contar_aciertos(modelo, pares)}/{len(pares)}", flush=True)
        if sin_mejora >= C.FT_PACIENCIA:
            print(f"Parada anticipada en la época {epoca}.")
            break
    for p, valor in zip(params, mejores_pesos):
        p.data = valor
    modelo.guardar(C.BASE / C.PESOS_CHAT)
    print(f"Listo: {contar_aciertos(modelo, pares)}/{len(pares)} diálogos exactos. "
          f"Pesos en {C.PESOS_CHAT}")


def cmd_evaluar(args):
    """Informe: qué responde a cada diálogo y cuánto sabe del corpus."""
    modelo = cargar_modelo_de_chat()
    pares = leer_chat(C.buscar_archivo(C.CHAT))
    pesos = modelo.pesos_float()
    aciertos = 0
    for pregunta, esperada in pares:
        dada = M.generar(modelo, pregunta, temperatura=0, pesos=pesos)[0]
        ok = dada == esperada
        aciertos += ok
        print(f"{'OK' if ok else 'NO'}  {pregunta} -> {dada}" +
              ("" if ok else f"   (esperado: {esperada})"))
    print(f"\nDiálogos exactos: {aciertos}/{len(pares)}")
    _, val = dividir_corpus(modelo)
    perdida = perdida_media(modelo, ventanas_de_validacion(val, modelo.block_size))
    print(f"Pérdida de validación en el corpus: {perdida:.3f} "
          f"(adivinando al azar sería {math.log(len(modelo.vocab)):.3f})")


def cmd_explorar(args):
    """Muestra los pasos internos para un texto: números, atención y predicción."""
    modelo = cargar_modelo_de_chat()
    texto = C.INICIO + M.limpiar(args.texto) + C.SEP
    conocidos = [c for c in texto if c in modelo.stoi][-modelo.block_size:]
    ids = [modelo.stoi[c] for c in conocidos]

    print("1) Cada carácter se convierte en un número:")
    print("   " + "  ".join(f"{c!r}={i}" for c, i in zip(conocidos, ids)))

    atencion = []
    logits = modelo.logits_float(ids, ver_atencion=atencion)[-1]
    print("\n2) Atención: a qué caracteres mira la última posición")
    for peso, c in sorted(zip(atencion[-1], conocidos), reverse=True)[:5]:
        print(f"   {c!r:6} {peso:6.1%} {'#' * round(peso * 40)}")

    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    z = sum(exps)
    print("\n3) Predicción del primer carácter de la respuesta")
    for prob, c in sorted(zip((e / z for e in exps), modelo.vocab), reverse=True)[:5]:
        print(f"   {c!r:6} {prob:6.1%} {'#' * round(prob * 40)}")


def pedir(texto):
    """input() que devuelve None al cerrar con Ctrl+C o Ctrl+D."""
    try:
        return input(texto).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def aprender_correccion(modelo, optimizador, pregunta, respuesta, memoria, corpus=None):
    """Aprende una corrección sin olvidar lo que ya sabía.

    Entrenar solo con la frase nueva haría que olvidara las anteriores, así que
    cada ronda repasa TODOS los diálogos (y algún trozo del corpus, si se pasa).
    Para cuando responde bien la nueva y todas las que ya sabía.

    Devuelve (aprendida, conservados, sabidos_antes).
    """
    antiguos = [(p, r) for p, r in memoria if p != pregunta]
    sabidos = [par for par in antiguos if contar_aciertos(modelo, [par])]
    objetivo = sabidos + [(pregunta, respuesta)]
    nuevo = tokenizar(modelo, pregunta, respuesta)
    ejemplos = [tokenizar(modelo, p, r) for p, r in antiguos] + [nuevo]

    for _ in range(C.CORR_MAX):
        random.shuffle(ejemplos)
        for i in range(0, len(ejemplos), C.FT_BATCH):
            lote = ejemplos[i:i + C.FT_BATCH]
            if nuevo not in lote:
                lote.append(nuevo)
            if corpus is not None:
                lote += repaso_del_corpus(corpus, modelo.block_size)
            entrenar_lote(modelo, optimizador, lote, C.CORR_LR)
        if contar_aciertos(modelo, objetivo) == len(objetivo):
            break

    aprendida = contar_aciertos(modelo, [(pregunta, respuesta)]) == 1
    return aprendida, contar_aciertos(modelo, sabidos), len(sabidos)


def cmd_chat(args):
    """Conversación con aprendizaje: si se equivoca, le enseñas la respuesta."""
    modelo = cargar_modelo_de_chat()
    optimizador = M.Adam(modelo.parametros(), clip=C.CLIP)
    ruta_chat = C.buscar_archivo(C.CHAT)
    corpus, _ = dividir_corpus(modelo)
    print("\n--- CHAT DE IODES (escribe 'salir' para terminar) ---")
    while True:
        entrada = pedir("\nTú: ")
        if entrada is None or entrada.lower() == "salir":
            break
        pregunta = M.limpiar(entrada)
        if not pregunta:
            continue
        respuesta, desconocidos = M.generar(modelo, pregunta)
        if desconocidos:
            print(f"(No conozco estos caracteres y los ignoré: {' '.join(desconocidos)})")
        print("IODES:", respuesta)

        opinion = pedir("¿Respondió bien? (Enter = sí / n = corregir): ")
        if opinion is None or opinion.lower() == "salir":
            break
        if opinion.lower() != "n":
            continue
        correcta = M.limpiar(pedir("Escribe la respuesta correcta: ") or "")
        if not correcta:
            continue
        raros = sorted({c for c in pregunta + correcta if c not in modelo.stoi})
        if raros:
            print(f"No puedo aprenderlo: no conozco {' '.join(raros)}")
            continue
        print("Aprendiendo (puede tardar cerca de un minuto)...", flush=True)
        try:
            aprendida, conservados, antes = aprender_correccion(
                modelo, optimizador, pregunta, correcta, leer_chat(ruta_chat), corpus)
        except ValueError as error:  # diálogo demasiado largo
            print(error)
            continue
        guardar_ejemplo(ruta_chat, pregunta, correcta)
        modelo.guardar(C.BASE / C.PESOS_CHAT)
        if aprendida and conservados == antes:
            print(f"[Aprendido y guardado. Conserva los {antes} diálogos que ya sabía]")
        else:
            problema = ("todavía no lo responde exacto" if not aprendida
                        else f"olvidó {antes - conservados} diálogos")
            print(f"[Guardado, pero {problema}. Ejecuta: python iodes.py ajustar]")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="comando")
    p = sub.add_parser("entrenar", help="pre-entrenar con el corpus")
    p.add_argument("--pasos", type=int, default=C.PASOS)
    p.add_argument("--salida", default=C.PESOS_BASE, help="archivo de pesos a escribir")
    p.set_defaults(funcion=cmd_entrenar)
    p = sub.add_parser("ajustar", help="aprender los diálogos")
    p.add_argument("--epocas", type=int, default=C.FT_EPOCAS)
    p.set_defaults(funcion=cmd_ajustar)
    sub.add_parser("evaluar", help="medir aciertos").set_defaults(funcion=cmd_evaluar)
    p = sub.add_parser("explorar", help="ver el modelo por dentro")
    p.add_argument("texto", nargs="?", default="Hola")
    p.set_defaults(funcion=cmd_explorar)
    sub.add_parser("chat", help="conversar y corregir").set_defaults(funcion=cmd_chat)
    args = parser.parse_args(argv)
    if args.comando is None:  # p. ej. al pulsar el botón «Run» del editor
        print("No escribiste ningún comando, así que abro el chat. "
              "Para ver los demás: python iodes.py -h")
    try:
        getattr(args, "funcion", cmd_chat)(args)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
