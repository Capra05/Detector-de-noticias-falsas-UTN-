# Detector de Noticias Falsas UTN 🕵️‍♂️📰

Programa en Python para detectar la probabilidad de que una noticia sea falsa (Fake News) o real, utilizando técnicas de **Suavizado de Laplace (Laplace Smoothing)** dentro del algoritmo clasificador de Machine Learning **Naïve Bayes**.

## Características
- **Consola Interactiva:** Menú intuitivo coloreado para entrenar y comprobar noticias en tiempo real.
- **Modelo Probabilístico Completo:** Implementación de cálculo *Log-Likelihood* (usando logaritmos para evitar el underflow) y un modelo *Log-Sum-Exp* matemático para normalizar porcentajes puros del 1% al 100%.
- **Dataset de Entrenamiento:** Capacidad de consumir un archivo `.json` categorizado con noticias que le otorgan contexto al modelo estadístico.
- **Filtrado de Stop Words:** Preprocesamiento de texto programado con filtrado dinámico de conectores preposicionales y artículos sin valor lógico incluyente.

## Uso Rápido
1. Asegúrate de tener instalado **Python 3**.
2. Corre en la terminal el archivo principal:
```bash
python Chat.py
```
3. Digita `1` para que el sistema lea el archivo `dataset.json` y entrene su modelo generando las probabilidades base.
4. Digita `2` e ingresa el texto de cualquier titular para recibir el veredicto en porcentaje analizado.

## Estructura
- `Chat.py`: Archivo principal con la lógica estadística de IA y la interfaz de consola interactiva.
- `dataset.json`: Diccionario que contiene las noticias que el programa utilizará como memoria base del sesgo.
