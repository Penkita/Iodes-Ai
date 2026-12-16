import os
import json

ARCHIVO_PESOS = "pesos_chat.json" if os.path.exists("pesos_chat.json") else "pesos_preentrenados.json"

with open(ARCHIVO_PESOS, "r", encoding="utf-8") as f:
    pesos = json.load(f)

def guardar_pesos(modelo, ruta="pesos_chat.json"):
    datos = {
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
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f)


#   Division

def corregir_en_vivo(modelo, params, pregunta, respuesta_correcta, stoi, lr=0.015, repeticiones=8):
    # 1. Guardar el aprendizaje en el historial permanente
    registro = f"«{pregunta}»{respuesta_correcta}§"
    with open("chat_puro.txt", "a", encoding="utf-8") as f:
        f.write("\n" + registro)

    # 2. Preparar los tokens con enmascaramiento (solo aprende la respuesta)
    pregunta_ids = [stoi[c] for c in f"«{pregunta}»" if c in stoi]
    respuesta_ids = [stoi[c] for c in f"{respuesta_correcta}§" if c in stoi]
    
    secuencia_completa = pregunta_ids + respuesta_ids
    secuencia = secuencia_completa[-modelo.block_size - 1:]
    if len(secuencia) < 2:
        return

    x_ids = secuencia[:-1]
    y_ids = secuencia[1:]
    inicio_resp = max(0, len(pregunta_ids) - 1 - max(0, len(secuencia_completa) - modelo.block_size - 1))

    # 3. Ajustar los pesos varias veces sobre este error específico
    for _ in range(repeticiones):
        logits = modelo.forward(x_ids)
        loss = Valor(0.0)
        tokens_validos = 0

        for t in range(len(x_ids)):
            if t >= inicio_resp:
                probs = softmax_valor(logits[t])
                loss = loss - probs[y_ids[t]].log()
                tokens_validos += 1

        if tokens_validos > 0:
            loss = loss * (1.0 / tokens_validos)
            for p in params: p.grad = 0.0
            loss.backward()
            for p in params: p.data -= lr * p.grad

    # 4. Guardar el progreso en disco inmediatamente
    guardar_pesos(modelo)
    print(f"[Aprendizaje guardado | Error reducido a: {loss.data:.4f}]")


#   Division

import random

def repaso_memoria(modelo, params, stoi, lr=0.005):
    with open("chat_puro.txt", "r", encoding="utf-8") as f:
        lineas = [l.strip() for l in f if "»" in l]
    if not lineas:
        return
    
    # Repasa 2 recuerdos antiguos al azar para evitar el "olvido catastrófico"
    for muestra in random.sample(lineas, min(2, len(lineas))):
        partes = muestra.split("»")
        pregunta = partes[0].replace("«", "")
        respuesta = partes[1].replace("§", "")
        # Entrena 1 sola pasada suave sin volver a escribir en el archivo
        p_ids = [stoi[c] for c in f"«{pregunta}»" if c in stoi]
        r_ids = [stoi[c] for c in f"{respuesta}§" if c in stoi]
        sec = (p_ids + r_ids)[-modelo.block_size - 1:]
        if len(sec) < 2: continue
        
        x_ids, y_ids = sec[:-1], sec[1:]
        inicio = max(0, len(p_ids) - 1 - max(0, len(p_ids + r_ids) - modelo.block_size - 1))
        logits = modelo.forward(x_ids)
        loss = Valor(0.0)
        cnt = 0
        for t in range(len(x_ids)):
            if t >= inicio:
                loss = loss - softmax_valor(logits[t])[y_ids[t]].log()
                cnt += 1
        if cnt > 0:
            loss = loss * (1.0 / cnt)
            for p in params: p.grad = 0.0
            loss.backward()
            for p in params: p.data -= lr * p.grad

print("\n--- CHAT CON APRENDIZAJE CONTINUO (Escribe 'salir' para terminar) ---")
while True:
    entrada = input("\nTú: ")
    if entrada.lower() == "salir":
        break

    respuesta_ia = responder(entrada)
    print("IA:", respuesta_ia)

    feedback = input("¿Respondió bien? (s = sí / n = corregir): ").strip().lower()
    if feedback == "n":
        correccion = input("Escribe la respuesta correcta: ")
        corregir_en_vivo(modelo, params, entrada, correccion, stoi)
        repaso_memoria(modelo, params, stoi)
