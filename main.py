# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# SISTEMA INTELIGENTE DE DISTRIBUCION
# VERSION 2: PROGRAMA MODULAR
# ============================================================

import time

import config
import generacion_datos
import modelo_random_forest
import modelo_kmeans
import verificacion


def medir(nombre, funcion, *args, tiempos):
    inicio = time.time()
    resultado = funcion(*args)
    tiempos[nombre] = time.time() - inicio
    return resultado


def main():
    print("=" * 65)
    print("SISTEMA INTELIGENTE DE LOGISTICA")
    print("LOGISTICA MEXICANA S.A. DE C.V.")
    print("=" * 65)

    config.preparar_entorno()
    tiempos = {}

    datos = medir("Generacion de datos", generacion_datos.ejecutar, tiempos=tiempos)
    medir("Random Forest", modelo_random_forest.ejecutar, datos, tiempos=tiempos)
    datos = medir("K-Means", modelo_kmeans.ejecutar, datos, tiempos=tiempos)

    if config.EJECUTAR_CNN:
        import modelo_cnn
        medir("CNN", modelo_cnn.ejecutar, tiempos=tiempos)

    medir("Verificacion", verificacion.verificar, datos, tiempos=tiempos)

    config.titulo("TIEMPOS DE EJECUCION")
    for etapa, segundos in tiempos.items():
        print(f"{etapa}: {segundos:.2f} s")

    print("\nPROYECTO FINALIZADO.")


if __name__ == "__main__":
    main()