# =============================================================
#  Paso 3 – Probabilidades con Suavizado de Laplace
#
#  Fórmula:
#           count(palabra, clase) + α
#  P(p|c) = ─────────────────────────
#            count(clase) + α · |V|
#
#  count(palabra, clase) → veces que aparece en esa clase
#  count(clase)          → total de palabras en esa clase
#  α                     → parámetro de suavizado (usamos 1)
#  |V|                   → tamaño del vocabulario total
# =============================================================

import re
import math
from collections import Counter

# ── PASO 1: tokenizar ─────────────────────────────────────

def tokenizar(texto: str) -> tuple:
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúüñ\s]", "", texto)
    return tuple(texto.split())


# ── PASO 2: entrenar ──────────────────────────────────────

noticias_entrenamiento = [
    ("El Banco Central publicó el informe trimestral con datos verificados "
     "por auditores independientes.", "REAL"),
    ("Científicos de la universidad confirmaron mediante estudios clínicos "
     "controlados la eficacia del tratamiento.", "REAL"),
    ("El gobierno presentó el presupuesto ante el Congreso detallando "
     "partidas y fuentes de financiamiento.", "REAL"),
    ("El informe oficial reveló que la economía creció un tres por ciento "
     "en el último trimestre según datos preliminares.", "REAL"),
    ("Investigadores publicaron en revista científica sus hallazgos sobre "
     "biodiversidad en la región patagónica.", "REAL"),
    ("El tribunal dictó sentencia basándose en pruebas documentales "
     "presentadas durante el juicio oral.", "REAL"),
    ("Médicos no quieren que sepas este remedio milagroso que cura "
     "el cáncer en tres días con agua y limón.", "FAKE"),
    ("El gobierno planea implantar chips en vacunas para controlar "
     "la mente de los ciudadanos según fuentes anónimas.", "FAKE"),
    ("Científicos ocultan pruebas de que la tierra es plana las fotos "
     "satelitales son manipuladas.", "FAKE"),
    ("Bebida que venden en supermercados causa ceguera las grandes "
     "farmacéuticas pagan millones para silenciarlo.", "FAKE"),
    ("Revelan que poderosa élite mundial usa veneno en alimentos para "
     "reducir la población comparte antes de que lo borren.", "FAKE"),
    ("Sustancia secreta en refrescos adormece el cerebro y hace a las "
     "personas obedientes las corporaciones lo ocultan.", "FAKE"),
]

def entrenar(noticias: list) -> dict:
    vocab_fake = Counter()
    vocab_real = Counter()
    for texto, etiqueta in noticias:
        tokens = tokenizar(texto)
        if etiqueta == "FAKE":
            vocab_fake.update(tokens)
        else:
            vocab_real.update(tokens)
    vocabulario = set(vocab_fake.keys()) | set(vocab_real.keys())
    return {
        "vocab_fake"  : vocab_fake,
        "vocab_real"  : vocab_real,
        "total_fake"  : sum(vocab_fake.values()),
        "total_real"  : sum(vocab_real.values()),
        "vocabulario" : vocabulario,
    }

modelo = entrenar(noticias_entrenamiento)


# ── PASO 3: calcular probabilidades con Laplace ───────────

ALPHA = 1   # parámetro de suavizado

def prob_laplace(palabra: str, clase: str, modelo: dict) -> float:
    """
    Calcula P(palabra | clase) con Suavizado de Laplace.

    P(p|c) = (count(p, c) + α) / (count(c) + α · |V|)
    """
    vocab_size = len(modelo["vocabulario"])

    if clase == "FAKE":
        conteo_palabra = modelo["vocab_fake"][palabra]   # 0 si no existe
        conteo_clase   = modelo["total_fake"]
    else:
        conteo_palabra = modelo["vocab_real"][palabra]
        conteo_clase   = modelo["total_real"]

    numerador   = conteo_palabra + ALPHA
    denominador = conteo_clase   + ALPHA * vocab_size

    return numerador / denominador


def tabla_probabilidades(modelo: dict) -> list:
    """
    Genera la tabla completa: para cada palabra del vocabulario
    calcula P(palabra|FAKE) y P(palabra|REAL).
    Devuelve una lista de filas ordenadas por mayor diferencia.
    """
    filas = []
    for palabra in sorted(modelo["vocabulario"]):
        p_fake = prob_laplace(palabra, "FAKE", modelo)
        p_real = prob_laplace(palabra, "REAL", modelo)
        diferencia = p_fake - p_real          # positivo → inclina a FAKE
        filas.append((palabra, p_fake, p_real, diferencia))

    # Ordenar: primero las más "FAKE", luego las más "REAL"
    filas.sort(key=lambda f: f[3], reverse=True)
    return filas


# ── MOSTRAR RESULTADOS ────────────────────────────────────

tabla = tabla_probabilidades(modelo)

vocab_size   = len(modelo["vocabulario"])
total_fake   = modelo["total_fake"]
total_real   = modelo["total_real"]

print("=" * 68)
print("  PASO 3 – Probabilidades con Suavizado de Laplace (α = 1)")
print("=" * 68)
print(f"  Vocabulario total |V| : {vocab_size} palabras")
print(f"  Total palabras FAKE   : {total_fake}")
print(f"  Total palabras REAL   : {total_real}")
print(f"  Denominador FAKE      : {total_fake} + 1·{vocab_size} = {total_fake + vocab_size}")
print(f"  Denominador REAL      : {total_real} + 1·{vocab_size} = {total_real + vocab_size}")

print()
print("─" * 68)
print(f"  {'PALABRA':<22} {'count FAKE':>10} {'P(p|FAKE)':>12} {'count REAL':>10} {'P(p|REAL)':>12}")
print("─" * 68)

for palabra, p_fake, p_real, diferencia in tabla:
    c_fake = modelo["vocab_fake"][palabra]
    c_real = modelo["vocab_real"][palabra]
    print(f"  {palabra:<22} {c_fake:>10} {p_fake:>12.6f} {c_real:>10} {p_real:>12.6f}")

print()
print("─" * 68)
print("  TOP 5 palabras que más indican FAKE:")
print("─" * 68)
for palabra, p_fake, p_real, dif in tabla[:5]:
    print(f"    {palabra:<20}  P(FAKE)={p_fake:.6f}  P(REAL)={p_real:.6f}  diferencia=+{dif:.6f}")

print()
print("─" * 68)
print("  TOP 5 palabras que más indican REAL:")
print("─" * 68)
for palabra, p_fake, p_real, dif in reversed(tabla[-5:]):
    print(f"    {palabra:<20}  P(FAKE)={p_fake:.6f}  P(REAL)={p_real:.6f}  diferencia={dif:.6f}")

print()
print("─" * 68)
print("  EJEMPLO PASO A PASO con la palabra 'millones':")
print("─" * 68)
ej = "millones"
c_f = modelo["vocab_fake"][ej]
c_r = modelo["vocab_real"][ej]
den_f = total_fake + ALPHA * vocab_size
den_r = total_real + ALPHA * vocab_size
print(f"  P('{ej}'|FAKE) = ({c_f} + {ALPHA}) / ({total_fake} + {ALPHA}·{vocab_size})")
print(f"               = {c_f + ALPHA} / {den_f}")
print(f"               = {(c_f + ALPHA) / den_f:.6f}")
print()
print(f"  P('{ej}'|REAL) = ({c_r} + {ALPHA}) / ({total_real} + {ALPHA}·{vocab_size})")
print(f"               = {c_r + ALPHA} / {den_r}")
print(f"               = {(c_r + ALPHA) / den_r:.6f}")
print()
print(f"  → 'millones' es {((c_f+1)/den_f) / ((c_r+1)/den_r):.1f}x más probable en FAKE que en REAL")
print("=" * 68)