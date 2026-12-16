import array
import json

# 1. Leer el archivo de texto
with open("datos.txt", "r", encoding="utf-8") as f:
    texto = f.read()

# 2. Construir el vocabulario único
caracteres = sorted(list(set(texto)))
vocab_size = len(caracteres)

print(f"Total de caracteres: {len(texto)}")
print(f"Tamaño del vocabulario: {vocab_size}")

# 3. Crear diccionarios de traducción
stoi = {ch: i for i, ch in enumerate(caracteres)}
itos = {i: ch for i, ch in enumerate(caracteres)}

# Guardar el vocabulario en JSON para usarlo en los siguientes pasos
with open("vocabulario.json", "w", encoding="utf-8") as f:
    json.dump({"stoi": stoi, "itos": itos}, f, ensure_ascii=False, indent=2)

# 4. Funciones de codificación y decodificación
def encode(cadena):
    return [stoi[c] for c in cadena]

def decode(lista_ids):
    return "".join([itos[i] for i in lista_ids])

# 5. Codificar todo el texto y dividir en 90% entrenamiento / 10% validación
datos_codificados = encode(texto)
corte = int(0.9 * len(datos_codificados))

train_ids = datos_codificados[:corte]
val_ids = datos_codificados[corte:]

# 6. Guardar en archivos binarios nativos de Python (enteros sin signo de 16 bits 'H')
with open("train.bin", "wb") as f:
    array.array("H", train_ids).tofile(f)

with open("val.bin", "wb") as f:
    array.array("H", val_ids).tofile(f)

print(f"Guardados {len(train_ids)} tokens en train.bin y {len(val_ids)} en val.bin")

# --- PRUEBA RÁPIDA ---
muestra = "Hola, probando el tokenizador sin PyTorch."
ids_prueba = encode(muestra)
print("Tokens:", ids_prueba)
print("Reconstruido:", decode(ids_prueba))
