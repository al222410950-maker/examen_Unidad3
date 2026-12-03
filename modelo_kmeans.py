# ============================================================
# MODULO: modelo_kmeans.py
# Actividad 3. Aprendizaje no supervisado - K-Means
# ============================================================

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import config


def escalar_datos(datos):
    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(datos[config.VARIABLES])
    return X_escalado, escalador


def crear_modelo():
    return KMeans(
        n_clusters=config.N_CLUSTERS,
        random_state=config.SEMILLA,
        n_init=10
    )


def calcular_perfiles(datos):
    perfil = datos.groupby("cluster")[
        config.VARIABLES + [config.OBJETIVO]
    ].mean()

    perfil["porcentaje_retrasos"] = (
        datos.groupby("cluster")[config.OBJETIVO].mean() * 100
    )
    return perfil


def graficar_segmentacion(datos, ruta):
    muestra = datos.sample(15000, random_state=config.SEMILLA)

    plt.figure(figsize=(9, 6))
    plt.scatter(
        muestra["distancia_km"],
        muestra["peso_kg"],
        c=muestra["cluster"],
        alpha=0.5
    )
    plt.xlabel("Distancia km")
    plt.ylabel("Peso kg")
    plt.title("Segmentacion de envios")
    plt.savefig(ruta)
    plt.close()


def ejecutar(datos):
    config.titulo("ACTIVIDAD 3: K-MEANS")

    X_escalado, escalador = escalar_datos(datos)

    modelo = crear_modelo()
    datos["cluster"] = modelo.fit_predict(X_escalado)

    print("\nCANTIDAD POR CLUSTER:")
    print(datos["cluster"].value_counts().sort_index())

    perfil = calcular_perfiles(datos)
    print("\nPERFILES DE CLUSTERS:")
    print(perfil)
    perfil.to_csv(f"{config.CARPETA_RESULTADOS}/perfil_clusters.csv")

    graficar_segmentacion(
        datos, f"{config.CARPETA_RESULTADOS}/segmentacion_kmeans.png"
    )

    joblib.dump(modelo, f"{config.CARPETA_MODELOS}/kmeans.joblib")
    joblib.dump(escalador, f"{config.CARPETA_MODELOS}/escalador.joblib")

    datos.to_csv(config.RUTA_SEGMENTADOS, index=False)

    return datos


if __name__ == "__main__":
    config.preparar_entorno()
    datos = pd.read_csv(config.RUTA_DATOS)
    ejecutar(datos)