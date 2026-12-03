# ============================================================
# MODULO: verificacion.py
# Actividad 5. Verificacion general
# ============================================================

import pandas as pd
import config


def verificar(datos):
    config.titulo("VERIFICACION GENERAL")

    print("Total de registros:", len(datos))
    print("Columnas:", list(datos.columns))
    print("Valores nulos:", datos.isnull().sum().sum())
    print("Cantidad de clusters:", datos["cluster"].nunique())

    assert len(datos) == config.TOTAL_ENVIOS, "Cantidad de registros incorrecta"
    assert datos.isnull().sum().sum() == 0, "Existen valores nulos"
    assert datos["cluster"].nunique() == config.N_CLUSTERS, "Clusters incorrectos"
    assert datos[config.OBJETIVO].isin([0, 1]).all(), "Retraso con valores invalidos"

    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")


if __name__ == "__main__":
    datos = pd.read_csv(config.RUTA_SEGMENTADOS)
    verificar(datos)