# ============================================================
# MODULO: modelo_random_forest.py
# Actividad 2. Aprendizaje supervisado - Random Forest
# ============================================================

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import config


def dividir_datos(datos):
    X = datos[config.VARIABLES]
    y = datos[config.OBJETIVO]

    return train_test_split(
        X, y,
        test_size=0.20,
        random_state=config.SEMILLA,
        stratify=y
    )


def crear_modelo():
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=config.SEMILLA,
        n_jobs=-1
    )


def calcular_metricas(y_real, y_pred):
    return {
        "accuracy": accuracy_score(y_real, y_pred),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred, zero_division=0),
        "f1_score": f1_score(y_real, y_pred, zero_division=0)
    }


def graficar_matriz(matriz, ruta):
    plt.figure(figsize=(7, 5))
    plt.imshow(matriz, cmap="Blues")
    plt.title("Matriz de confusion")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, matriz[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(ruta)
    plt.close()


def calcular_importancias(modelo):
    return pd.DataFrame({
        "variable": config.VARIABLES,
        "importancia": modelo.feature_importances_
    }).sort_values("importancia", ascending=False)


def ejecutar(datos):
    config.titulo("ACTIVIDAD 2: RANDOM FOREST")

    X_train, X_test, y_train, y_test = dividir_datos(datos)
    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    modelo = crear_modelo()

    print("\nENTRENANDO MODELO...")
    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)

    metricas = calcular_metricas(y_test, predicciones)

    print("\nRESULTADOS RANDOM FOREST")
    for nombre, valor in metricas.items():
        print(f"{nombre}: {valor:.4f}")

    print("\nREPORTE:")
    print(classification_report(y_test, predicciones, zero_division=0))

    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])
    print("\nMATRIZ DE CONFUSION:")
    print(matriz)
    graficar_matriz(matriz, f"{config.CARPETA_RESULTADOS}/matriz_confusion.png")

    importancias = calcular_importancias(modelo)
    print("\nIMPORTANCIA DE VARIABLES:")
    print(importancias)
    importancias.to_csv(
        f"{config.CARPETA_RESULTADOS}/importancia_variables.csv", index=False
    )

    pd.DataFrame([metricas]).to_csv(
        f"{config.CARPETA_RESULTADOS}/metricas_random_forest.csv", index=False
    )

    joblib.dump(modelo, f"{config.CARPETA_MODELOS}/random_forest.joblib")

    return modelo, metricas


if __name__ == "__main__":
    config.preparar_entorno()
    datos = pd.read_csv(config.RUTA_DATOS)
    ejecutar(datos)