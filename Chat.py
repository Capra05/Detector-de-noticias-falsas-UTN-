import re
import math
import json
import os
from collections import Counter

# ── CARGA DE DATOS ────────────────────────────────────────

def cargar_datos(ruta_archivo: str) -> list:
    if not os.path.exists(ruta_archivo):
        return []
    with open(ruta_archivo, 'r', encoding='utf-8') as f:
        datos = json.load(f)
    return [(item["texto"], item["etiqueta"]) for item in datos]

# ── PASO 1: tokenizar ─────────────────────────────────────

STOPWORDS = {"el", "la", "los", "las", "un", "una", "unos", "unas", "y", "o", "u", "e", "ni",
             "a", "ante", "bajo", "cabe", "con", "contra", "de", "desde", "en", "entre",
             "hacia", "hasta", "para", "por", "segun", "según", "sin", "so", "sobre", "tras",
             "que", "al", "del", "es", "son", "se", "su", "sus", "lo", "como", "mas", "más"}

def tokenizar(texto: str) -> tuple:
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúüñ\s]", "", texto)
    palabras = texto.split()
    return tuple(p for p in palabras if p not in STOPWORDS)

# ── PASO 2: entrenar ──────────────────────────────────────

def entrenar(noticias: list) -> dict:
    vocab_fake = Counter()
    vocab_real = Counter()
    doc_fake = 0
    doc_real = 0
    for texto, etiqueta in noticias:
        tokens = tokenizar(texto)
        if etiqueta == "FAKE":
            vocab_fake.update(tokens)
            doc_fake += 1
        else:
            vocab_real.update(tokens)
            doc_real += 1
    vocabulario = set(vocab_fake.keys()) | set(vocab_real.keys())
    return {
        "vocab_fake"  : vocab_fake,
        "vocab_real"  : vocab_real,
        "total_fake"  : sum(vocab_fake.values()),
        "total_real"  : sum(vocab_real.values()),
        "doc_fake"    : doc_fake,
        "doc_real"    : doc_real,
        "doc_total"   : doc_fake + doc_real,
        "vocabulario" : vocabulario,
    }


# ── PASO 3: calcular probabilidades con Laplace ───────────

ALPHA = 1  

def prob_laplace(palabra: str, clase: str, modelo: dict) -> float:
    vocab_size = len(modelo["vocabulario"])

    if clase == "FAKE":
        conteo_palabra = modelo["vocab_fake"][palabra]  
        conteo_clase   = modelo["total_fake"]
    else:
        conteo_palabra = modelo["vocab_real"][palabra]
        conteo_clase   = modelo["total_real"]

    numerador   = conteo_palabra + ALPHA
    denominador = conteo_clase   + ALPHA * vocab_size

    return numerador / denominador


def tabla_probabilidades(modelo: dict) -> list:
    filas = []
    for palabra in sorted(modelo["vocabulario"]):
        p_fake = prob_laplace(palabra, "FAKE", modelo)
        p_real = prob_laplace(palabra, "REAL", modelo)
        diferencia = p_fake - p_real        
        filas.append((palabra, p_fake, p_real, diferencia))

    filas.sort(key=lambda f: f[3], reverse=True)
    return filas


# ── PREDICCIÓN GLOBAL ─────────────────────────────────────

def predecir_porcentaje(texto: str, modelo: dict) -> tuple:
    tokens = tokenizar(texto)
    if not tokens:
        return 0.5, 0.5, []

    prior_fake = math.log(modelo["doc_fake"] / modelo["doc_total"])
    prior_real = math.log(modelo["doc_real"] / modelo["doc_total"])

    log_fake = prior_fake
    log_real = prior_real

    for token in tokens:
        if token not in modelo["vocabulario"]:
            continue
        log_fake += math.log(prob_laplace(token, "FAKE", modelo))
        log_real += math.log(prob_laplace(token, "REAL", modelo))

    m = max(log_fake, log_real)
    exp_fake = math.exp(log_fake - m)
    exp_real = math.exp(log_real - m)

    p_fake = exp_fake / (exp_fake + exp_real)
    p_real = exp_real / (exp_fake + exp_real)

    return p_fake, p_real, tokens

# ── PROGRAMA DE CONSOLA ───────────────────────────────────

C_RESET = "\033[0m"
C_CYAN = "\033[96m"
C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"
C_PURPLE = "\033[95m"
C_BOLD = "\033[1m"

def analizar_noticia(texto: str, modelo: dict):
    p_fake, p_real, tokens = predecir_porcentaje(texto, modelo)
    if not tokens:
        print(f"  {C_YELLOW}La noticia está vacía o no contiene palabras válidas.{C_RESET}")
        return

    print(f"\n{C_CYAN}{C_BOLD}  Analizando noticia:\n  '{texto}'{C_RESET}")
    print(f"{C_PURPLE}─{C_RESET}" * 40)
    
    color_resultado = C_GREEN if p_real > 0.50 else C_RED
    
    print(f"{color_resultado}{C_BOLD}  > PROBABILIDAD REAL: {p_real * 100:.2f} %{C_RESET}")
    print(f"{C_PURPLE}─{C_RESET}" * 40)


def main():
    modelo = None
    archivo_json = "dataset.json"

    while True:
        print(f"\n{C_CYAN}{C_BOLD}" + "=" * 40)
        print("      DETECTOR DE NOTICIAS FALSAS")
        print("=" * 40 + C_RESET)
        print(f"  {C_GREEN}1.{C_RESET} Entrenar modelo (Cargar archivo)")
        print(f"  {C_GREEN}2.{C_RESET} Comprobar una noticia")
        print(f"  {C_RED}3.{C_RESET} Salir")
        print(f"{C_CYAN}-{C_RESET}" * 40)
        
        opcion = input(f"{C_YELLOW}Seleccione una opción: {C_RESET}").strip()

        if opcion == "1":
            datos = cargar_datos(archivo_json)
            if not datos:
                print(f"\n{C_RED}[!] No se pudo cargar '{archivo_json}' o está vacío.{C_RESET}")
            else:
                modelo = entrenar(datos)
                print(f"\n{C_GREEN}[+] Modelo entrenado exitosamente con {len(datos)} noticias.{C_RESET}")
                print(f"    {C_CYAN}Vocabulario total: {len(modelo['vocabulario'])} palabras.{C_RESET}")
        elif opcion == "2":
            if not modelo:
                print(f"\n{C_RED}[!] Primero debe entrenar el modelo (Opción 1).{C_RESET}")
            else:
                texto = input(f"\n{C_YELLOW}Ingrese el texto de la noticia a comprobar:\n> {C_RESET}")
                analizar_noticia(texto, modelo)
        elif opcion == "3":
            print(f"\n{C_RED}Saliendo del programa...{C_RESET}")
            break
        else:
            print(f"\n{C_RED}[!] Opción inválida. Intente nuevamente.{C_RESET}")

if __name__ == "__main__":
    main()