# 1. Leer el archivo de texto
with open("datos.txt", "r", encoding="utf-8") as f:
    texto = f.read()

# 2. Extraer todos los caracteres únicos y ordenarlos (este es tu Vocabulario)
caracteres = sorted(list(set(texto)))
tamano_vocabulario = len(caracteres)

print(f"Total de caracteres en el texto: {len(texto)}")
print(f"Tamaño del vocabulario (caracteres únicos): {tamano_vocabulario}")
print("Vocabulario:", "".join(caracteres))

# 3. Crear los mapas de traducción (letra -> número y número -> letra)
stoi = { ch: i for i, ch in enumerate(caracteres) } # String to Integer
itos = { i: ch for i, ch in enumerate(caracteres) } # Integer to String

# 4. Funciones para codificar y decodificar
def encode(texto_entrada):
    return [stoi[c] for c in texto_entrada]

def decode(lista_numeros):
    return "".join([itos[i] for i in lista_numeros])

# --- PRUEBA ---
frase = "Hola mundo, ¿cómo estás?"
tokens = encode(frase)
texto_recuperado = decode(tokens)

print("\nFrase original:", frase)
print("Tokens (lo que ve la IA):", tokens)
print("Texto decodificado:", texto_recuperado)
