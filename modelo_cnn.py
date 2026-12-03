# ============================================================
# MODULO: modelo_cnn.py
# Actividad 4. Aprendizaje profundo - Red Neuronal Convolucional
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import config

MEDIA = 0.1307
DESVIACION = 0.3081


class RedCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # 28x28 -> 14x14
        x = self.pool(self.relu(self.conv2(x)))   # 14x14 -> 7x7
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def obtener_dispositivo():
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dispositivo)
    if dispositivo.type == "cuda":
        print(torch.cuda.get_device_name(0))
    return dispositivo


def cargar_mnist():
    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MEDIA,), (DESVIACION,))
    ])

    ruta = f"{config.CARPETA_DATOS}/MNIST"
    entrenamiento = datasets.MNIST(ruta, train=True, download=True, transform=transformacion)
    prueba = datasets.MNIST(ruta, train=False, download=True, transform=transformacion)

    cargador_entrenamiento = DataLoader(entrenamiento, batch_size=128, shuffle=True)
    cargador_prueba = DataLoader(prueba, batch_size=256, shuffle=False)

    return prueba, cargador_entrenamiento, cargador_prueba


def entrenar(modelo, cargador, dispositivo, epocas=config.EPOCAS_CNN):
    perdida = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo.parameters(), lr=0.001)

    for epoca in range(epocas):
        modelo.train()
        perdida_total = 0

        for imagenes, etiquetas in cargador:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            optimizador.zero_grad()
            salidas = modelo(imagenes)
            error = perdida(salidas, etiquetas)
            error.backward()
            optimizador.step()

            perdida_total += error.item()

        print(f"Epoca {epoca + 1}: Perdida {perdida_total / len(cargador):.4f}")


def evaluar(modelo, cargador, dispositivo):
    modelo.eval()
    correctos = 0
    total = 0

    with torch.no_grad():
        for imagenes, etiquetas in cargador:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            predicciones = modelo(imagenes).argmax(dim=1)
            correctos += (predicciones == etiquetas).sum().item()
            total += etiquetas.size(0)

    return correctos / total


def prediccion_individual(modelo, prueba, dispositivo, indice=0):
    imagen, etiqueta_real = prueba[indice]

    modelo.eval()
    with torch.no_grad():
        salida = modelo(imagen.unsqueeze(0).to(dispositivo))
        prediccion = salida.argmax(dim=1).item()

    print("\nPREDICCION CNN")
    print("Numero real:", etiqueta_real)
    print("Numero reconocido:", prediccion)

    plt.figure(figsize=(5, 5))
    plt.imshow(imagen.squeeze().numpy() * DESVIACION + MEDIA, cmap="gray")
    plt.title(f"Real: {etiqueta_real} | Predicho: {prediccion}")
    plt.axis("off")
    plt.savefig(f"{config.CARPETA_RESULTADOS}/prediccion_cnn.png")
    plt.close()


def ejecutar():
    config.titulo("ACTIVIDAD 4: CNN")

    dispositivo = obtener_dispositivo()
    prueba, cargador_entrenamiento, cargador_prueba = cargar_mnist()

    modelo = RedCNN().to(dispositivo)

    entrenar(modelo, cargador_entrenamiento, dispositivo)

    accuracy = evaluar(modelo, cargador_prueba, dispositivo)
    print("\nACCURACY CNN:", round(accuracy * 100, 2), "%")

    prediccion_individual(modelo, prueba, dispositivo)

    pd.DataFrame([{"accuracy_cnn": accuracy}]).to_csv(
        f"{config.CARPETA_RESULTADOS}/metricas_cnn.csv", index=False
    )

    torch.save(modelo.state_dict(), f"{config.CARPETA_MODELOS}/cnn_logistica.pth")

    return accuracy


if __name__ == "__main__":
    config.preparar_entorno()
    ejecutar()