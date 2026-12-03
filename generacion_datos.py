# ============================================================
# MODULO: generacion_datos.py
# Actividad 1. Generacion de datos de envios
# ============================================================

import numpy as np
import pandas as pd
import config


def generar_datos(total=config.TOTAL_ENVIOS):
    """Genera el DataFrame de envios con la variable retraso."""
    distancia_km = np.random.uniform(1, 1500, total)
    peso_kg = np.random.uniform(0.1, 40, total)
    trafico = np.random.randint(1, 11, total)
    preparacion_horas = np.random.uniform(0.1, 12, total)
    paquetes = np.random.randint(1, 21, total)

    # Puntuacion de riesgo.
    puntuacion = (
        -3.8
        + 0.85 * (distancia_km / 100)
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
    )

    # Funcion sigmoide: convierte la puntuacion en probabilidad.
    probabilidad = 1 / (1 + np.exp(-puntuacion))

    retraso = (np.random.random(total) < probabilidad).astype(int)

    return pd.DataFrame({
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
        "retraso": retraso
    })


def mostrar_resumen(datos):
    """Muestra informacion general del DataFrame."""
    print("\nPRIMEROS REGISTROS:")
    print(datos.head())

    print("\nINFORMACION:")
    datos.info()  # info() ya imprime; no necesita print()

    print("\nRESUMEN:")
    print(datos.describe())

    print("\nDISTRIBUCION DE RETRASOS:")
    print(datos[config.OBJETIVO].value_counts())


def guardar_datos(datos, ruta=config.RUTA_DATOS):
    datos.to_csv(ruta, index=False)
    print("\nDATOS GENERADOS:", len(datos))
    print("Guardados en:", ruta)


def ejecutar():
    config.titulo("ACTIVIDAD 1: GENERACION DE DATOS")
    datos = generar_datos()
    mostrar_resumen(datos)
    guardar_datos(datos)
    return datos


if __name__ == "__main__":
    config.preparar_entorno()
    ejecutar()