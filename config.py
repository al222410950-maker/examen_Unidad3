# ============================================================
# MODULO: config.py
# Configuracion general del proyecto
# ============================================================

import os
import numpy as np
import torch

SEMILLA = 42
TOTAL_ENVIOS = 1_000_000

# False permite trabajar primero con las actividades 1, 2 y 3.
EJECUTAR_CNN = True

CARPETA_DATOS = "datos"
CARPETA_MODELOS = "modelos"
CARPETA_RESULTADOS = "resultados"

RUTA_DATOS = os.path.join(CARPETA_DATOS, "envios_logistica.csv")
RUTA_SEGMENTADOS = os.path.join(CARPETA_RESULTADOS, "envios_segmentados.csv")

VARIABLES = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes"
]

OBJETIVO = "retraso"
N_CLUSTERS = 3
EPOCAS_CNN = 5


def preparar_entorno():
    """Fija semillas y crea las carpetas del proyecto."""
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)

    for carpeta in (CARPETA_DATOS, CARPETA_MODELOS, CARPETA_RESULTADOS):
        os.makedirs(carpeta, exist_ok=True)


def titulo(texto):
    """Imprime un encabezado de seccion."""
    print("\n" + "=" * 65)
    print(texto)
    print("=" * 65)