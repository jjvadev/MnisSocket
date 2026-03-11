import argparse
import csv
import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from connection import BACKLOG, HOST, PORT, recv_msg, send_msg
from stratified_split import (
    print_distribution,
    stratified_sample,
    stratified_split_workers,
)


# ==========================================================
# HIPERPARAMETROS
# ==========================================================
ALPHA = 0.1
LAYER_DIMS = [784, 256, 128, 10]
SEED = 42
N_TRAIN = 50_000
PRINT_EVERY = 10
SERVER_IP_FOR_NOTEBOOK = "192.168.1.9"


# ==========================================================
# 1. CARGA DE DATOS
# ==========================================================
def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    tr_ds = datasets.MNIST("./data", train=True, download=True, transform=tf)
    te_ds = datasets.MNIST("./data", train=False, download=True, transform=tf)

    Xa, Ya = next(iter(DataLoader(tr_ds, batch_size=60000, shuffle=False)))
    Xe, Ye = next(iter(DataLoader(te_ds, batch_size=10000, shuffle=False)))

    Xa = Xa.numpy().reshape(Xa.shape[0], -1).T.astype(np.float32)
    Ya = Ya.numpy().astype(np.int64)

    Xe = Xe.numpy().reshape(Xe.shape[0], -1).T.astype(np.float32)
    Ye = Ye.numpy().astype(np.int64)

    X_train, Y_train = stratified_sample(Xa, Ya, n_samples=N_TRAIN, seed=SEED)
    print(f"  [Datos] Train: {X_train.shape} | Test: {Xe.shape}")
    return X_train, Y_train, Xe, Ye


# ==========================================================
# 2. INICIALIZACION DE PARAMETROS
# ==========================================================
def init_params(
    layer_dims: List[int] = LAYER_DIMS,
    seed: int = SEED,
) -> Dict[str, np.ndarray]:
    np.random.seed(seed)
    params: Dict[str, np.ndarray] = {}
    L = len(layer_dims) - 1

    for l in range(1, L + 1):
        params[f"W{l}"] = (
            np.random.randn(layer_dims[l], layer_dims[l - 1]).astype(np.float32)
            * np.sqrt(2.0 / layer_dims[l - 1])
        ).astype(np.float32)
        params[f"b{l}"] = np.zeros((layer_dims[l], 1), dtype=np.float32)

    return params


# ==========================================================
# 3. FORWARD DE EVALUACION
# ==========================================================
def leaky_relu(Z: np.ndarray, a: float = 0.01) -> np.ndarray:
    return np.where(Z > 0, Z, a * Z)


def softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - np.max(Z, axis=0, keepdims=True)
    e = np.exp(Z)
    return e / np.sum(e, axis=0, keepdims=True)


def forward_eval(X: np.ndarray, params: Dict[str, np.ndarray], L: int) -> np.ndarray:
    A = X
    for l in range(1, L + 1):
        Z = params[f"W{l}"] @ A + params[f"b{l}"]
        A = softmax(Z) if l == L else leaky_relu(Z)
    return A


def accuracy(X: np.ndarray, Y: np.ndarray, params: Dict[str, np.ndarray], L: int) -> float:
    A = forward_eval(X, params, L)
    pred = np.argmax(A, axis=0)
    return float(np.mean(pred == Y))


# ==========================================================
# 4. ACTUALIZACION DE PARAMETROS
# ==========================================================
def update_params(
    params: Dict[str, np.ndarray],
    avg_grads: Dict[str, np.ndarray],
    L: int,
    alpha: float = ALPHA,
) -> Dict[str, np.ndarray]:
    for l in range(1, L + 1):
        params[f"W{l}"] -= alpha * avg_grads[f"dW{l}"]
        params[f"b{l}"] -= alpha * avg_grads[f"db{l}"]
    return params


# ==========================================================
# 5. COMUNICACION CON WORKERS
# ==========================================================
def accept_workers(n_workers: int, port: int = PORT):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, port))
    srv.listen(BACKLOG)

    print(f"\n  Servidor escuchando en {HOST}:{port}")
    print(f"  Esperando {n_workers} worker(s)...\n")

    worker_sockets = []
    worker_addrs = []

    while len(worker_sockets) < n_workers:
        conn, addr = srv.accept()
        wid = len(worker_sockets)
        print(f"  ✓ Worker {wid} conectado desde {addr[0]}:{addr[1]}")
        worker_sockets.append(conn)
        worker_addrs.append(addr)

    srv.close()
    print("\n  Todos los workers conectados. Iniciando entrenamiento.\n")
    return worker_sockets, worker_addrs


def send_to_all(sockets, msg) -> None:
    for sock in sockets:
        send_msg(sock, msg)


def recv_from_worker(sock, results, idx) -> None:
    results[idx] = recv_msg(sock)


def recv_from_all(sockets):
    results = [None] * len(sockets)
    threads = []

    for i, sock in enumerate(sockets):
        t = threading.Thread(target=recv_from_worker, args=(sock, results, i))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    return results


# ==========================================================
# 6. PROMEDIO DE GRADIENTES
# ==========================================================
def average_gradients(grad_messages, L: int) -> Dict[str, np.ndarray]:
    all_grads = [m["grads"] for m in grad_messages]
    avg: Dict[str, np.ndarray] = {}

    for l in range(1, L + 1):
        avg[f"dW{l}"] = np.mean(
            [g[f"dW{l}"] for g in all_grads],
            axis=0,
        ).astype(np.float32)
        avg[f"db{l}"] = np.mean(
            [g[f"db{l}"] for g in all_grads],
            axis=0,
        ).astype(np.float32)

    return avg


# ==========================================================
# 7. NOTEBOOK AUTOMATICO
# ==========================================================
def generate_notebook(server_ip: str = SERVER_IP_FOR_NOTEBOOK, port: int = PORT) -> None:
    os.makedirs("results", exist_ok=True)

    nb_path = "results/analysis_comparativo.ipynb"

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Análisis comparativo de entrenamiento distribuido vía sockets\n",
                    "\n",
                    "Este cuaderno fue generado automáticamente por el servidor al finalizar una ejecución.\n",
                    "\n",
                    "Su objetivo es documentar el experimento completo y comparar distintas configuraciones de workers usando los archivos guardados en `results/`.\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Contenido del cuaderno\n",
                    "\n",
                    "- descripción del sistema distribuido,\n",
                    "- arquitectura del modelo,\n",
                    "- justificación de capas ocultas y número de neuronas,\n",
                    "- hiperparámetros del experimento,\n",
                    "- instrucciones para iniciar servidor y workers,\n",
                    "- comparación entre corridas con diferente número de workers,\n",
                    "- análisis de tiempo, costo, accuracy, speedup y eficiencia,\n",
                    "- conclusiones automáticas.\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Arquitectura del sistema distribuido\n",
                    "\n",
                    "El sistema implementa un esquema de entrenamiento distribuido tipo **parameter server** usando sockets TCP.\n",
                    "\n",
                    "### Flujo general\n",
                    "\n",
                    "1. El servidor carga MNIST.\n",
                    "2. Se toma un subconjunto estratificado de entrenamiento.\n",
                    "3. Ese conjunto se divide entre varios workers manteniendo balance de clases.\n",
                    "4. Cada worker recibe su shard local.\n",
                    "5. El servidor envía los parámetros globales en cada época.\n",
                    "6. Los workers calculan gradientes sobre su subconjunto.\n",
                    "7. El servidor recibe y promedia los gradientes.\n",
                    "8. El servidor actualiza los parámetros globales.\n",
                    "9. Al final se guardan métricas, parámetros y este cuaderno.\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Arquitectura del modelo\n",
                    "\n",
                    "La red neuronal usada es una MLP para clasificación de dígitos MNIST.\n",
                    "\n",
                    "- Entrada: **784** neuronas\n",
                    "- Capa oculta 1: **256** neuronas + **LeakyReLU**\n",
                    "- Capa oculta 2: **128** neuronas + **LeakyReLU**\n",
                    "- Salida: **10** neuronas + **Softmax**\n",
                    "\n",
                    "Configuración fija del proyecto:\n",
                    f"- `LAYER_DIMS = {LAYER_DIMS}`\n",
                    f"- `ALPHA = {ALPHA}`\n",
                    f"- `SEED = {SEED}`\n",
                    f"- `N_TRAIN = {N_TRAIN}`\n",
                    f"- `PRINT_EVERY = {PRINT_EVERY}`\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Justificación de la arquitectura\n",
                    "\n",
                    "### Entrada de 784 neuronas\n",
                    "\n",
                    "Cada imagen de MNIST tiene tamaño 28x28. Al aplanarla se obtiene un vector de 784 características.\n",
                    "\n",
                    "### Primera capa oculta de 256 neuronas\n",
                    "\n",
                    "Permite capturar patrones globales relevantes del dígito, como bordes, trazos y combinaciones espaciales, con suficiente capacidad de representación.\n",
                    "\n",
                    "### Segunda capa oculta de 128 neuronas\n",
                    "\n",
                    "Actúa como una representación más compacta y abstracta, refinando las características aprendidas por la primera capa.\n",
                    "\n",
                    "### Uso de dos capas ocultas\n",
                    "\n",
                    "Dos capas ocultas ofrecen un equilibrio adecuado entre capacidad del modelo y costo computacional, especialmente útil cuando se quiere comparar rendimiento distribuido.\n",
                    "\n",
                    "### LeakyReLU\n",
                    "\n",
                    "LeakyReLU reduce el riesgo de neuronas muertas frente a ReLU, manteniendo gradiente incluso cuando la activación es negativa.\n",
                    "\n",
                    "### Salida de 10 neuronas con Softmax\n",
                    "\n",
                    "MNIST tiene 10 clases, por lo que se requieren 10 salidas. Softmax convierte la salida en una distribución de probabilidad sobre las clases.\n",
                    "\n",
                    "### Número de épocas\n",
                    "\n",
                    "Se emplean múltiples épocas para observar convergencia, estabilidad de accuracy y comportamiento temporal del sistema distribuido.\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Cómo ejecutar el sistema\n",
                    "\n",
                    "### Iniciar el servidor\n",
                    "\n",
                    "Ejemplo con 2 workers y 200 épocas:\n",
                    "\n",
                    "```bash\n",
                    f"python server.py --workers 2 --epochs 200 --port {port}\n",
                    "```\n",
                    "\n",
                    "Ejemplo con 4 workers:\n",
                    "\n",
                    "```bash\n",
                    f"python server.py --workers 4 --epochs 200 --port {port}\n",
                    "```\n",
                    "\n",
                    "### Iniciar los workers\n",
                    "\n",
                    "En cada máquina worker:\n",
                    "\n",
                    "```bash\n",
                    f"python worker.py --host {server_ip} --port {port}\n",
                    "```\n",
                    "\n",
                    "### Recomendación para comparación\n",
                    "\n",
                    "Ejecutar varias corridas con distinto número de workers, por ejemplo:\n",
                    "\n",
                    "- 1 worker\n",
                    "- 2 workers\n",
                    "- 4 workers\n",
                    "- 8 workers\n",
                    "\n",
                    "Cada corrida generará archivos en `results/` y este cuaderno los comparará automáticamente.\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 5. Carga de resultados disponibles\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json\n",
                    "import re\n",
                    "from pathlib import Path\n",
                    "\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "\n",
                    "results_dir = Path('results')\n",
                    "summary_files = sorted(results_dir.glob('summary_w*_e*.json'))\n",
                    "history_files = sorted(results_dir.glob('history_w*_e*.csv'))\n",
                    "\n",
                    "print(f'Resúmenes encontrados: {len(summary_files)}')\n",
                    "print(f'Historiales encontrados: {len(history_files)}')\n",
                    "\n",
                    "experiments = []\n",
                    "\n",
                    "for summary_file in summary_files:\n",
                    "    m = re.search(r'summary_w(\\d+)_e(\\d+)\\.json$', summary_file.name)\n",
                    "    if not m:\n",
                    "        continue\n",
                    "\n",
                    "    workers = int(m.group(1))\n",
                    "    epochs = int(m.group(2))\n",
                    "    history_file = results_dir / f'history_w{workers}_e{epochs}.csv'\n",
                    "\n",
                    "    if not history_file.exists():\n",
                    "        continue\n",
                    "\n",
                    "    with open(summary_file, 'r', encoding='utf-8') as f:\n",
                    "        summary = json.load(f)\n",
                    "\n",
                    "    history = pd.read_csv(history_file)\n",
                    "\n",
                    "    experiments.append({\n",
                    "        'workers': workers,\n",
                    "        'epochs': epochs,\n",
                    "        'summary': summary,\n",
                    "        'history': history,\n",
                    "        'summary_path': str(summary_file),\n",
                    "        'history_path': str(history_file),\n",
                    "    })\n",
                    "\n",
                    "experiments = sorted(experiments, key=lambda x: (x['workers'], x['epochs']))\n",
                    "len(experiments)\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 6. Tabla resumen comparativa\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "rows = []\n",
                    "for exp in experiments:\n",
                    "    s = exp['summary']\n",
                    "    h = exp['history']\n",
                    "    rows.append({\n",
                    "        'Workers': s['workers'],\n",
                    "        'Épocas': s['epochs'],\n",
                    "        'Learning rate': s['learning_rate'],\n",
                    "        'Arquitectura': str(s['layer_dims']),\n",
                    "        'Muestras train': s['n_train'],\n",
                    "        'Train final': s['final_train_acc'],\n",
                    "        'Test final': s['final_test_acc'],\n",
                    "        'Gap train-test': s['final_train_acc'] - s['final_test_acc'],\n",
                    "        'Tiempo total (s)': s['total_time_sec'],\n",
                    "        'Tiempo promedio por época (s)': h['epoch_time'].mean() if len(h) else None,\n",
                    "        'Mejor test': h['test'].max() if len(h) else None,\n",
                    "        'Último costo': h['cost'].iloc[-1] if len(h) else None,\n",
                    "        'Puntos guardados': len(h),\n",
                    "    })\n",
                    "\n",
                    "summary_df = pd.DataFrame(rows)\n",
                    "summary_df = summary_df.sort_values(by=['Workers', 'Épocas']).reset_index(drop=True)\n",
                    "summary_df\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 7. Mejor configuración encontrada\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(summary_df) > 0:\n",
                    "    best_test_row = summary_df.sort_values(by='Test final', ascending=False).iloc[0]\n",
                    "    best_time_row = summary_df.sort_values(by='Tiempo total (s)', ascending=True).iloc[0]\n",
                    "\n",
                    "    print('Mejor accuracy de test:')\n",
                    "    print(best_test_row)\n",
                    "    print('\\nConfiguración más rápida:')\n",
                    "    print(best_time_row)\n",
                    "else:\n",
                    "    print('No hay experimentos disponibles.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 8. Accuracy final vs número de workers\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(summary_df) > 0:\n",
                    "    plt.figure(figsize=(9, 5))\n",
                    "    plt.plot(summary_df['Workers'], summary_df['Train final'], marker='o', label='Train final')\n",
                    "    plt.plot(summary_df['Workers'], summary_df['Test final'], marker='s', label='Test final')\n",
                    "    plt.title('Accuracy final vs número de workers')\n",
                    "    plt.xlabel('Workers')\n",
                    "    plt.ylabel('Accuracy')\n",
                    "    plt.grid(True)\n",
                    "    plt.legend()\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin datos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 9. Tiempo total vs número de workers\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(summary_df) > 0:\n",
                    "    plt.figure(figsize=(9, 5))\n",
                    "    plt.plot(summary_df['Workers'], summary_df['Tiempo total (s)'], marker='o')\n",
                    "    plt.title('Tiempo total vs número de workers')\n",
                    "    plt.xlabel('Workers')\n",
                    "    plt.ylabel('Tiempo total (s)')\n",
                    "    plt.grid(True)\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin datos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 10. Último costo registrado vs workers\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(summary_df) > 0:\n",
                    "    plt.figure(figsize=(9, 5))\n",
                    "    plt.plot(summary_df['Workers'], summary_df['Último costo'], marker='o')\n",
                    "    plt.title('Último costo registrado vs número de workers')\n",
                    "    plt.xlabel('Workers')\n",
                    "    plt.ylabel('Costo')\n",
                    "    plt.grid(True)\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin datos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 11. Evolución de accuracy por época\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(experiments) > 0:\n",
                    "    plt.figure(figsize=(10, 6))\n",
                    "    for exp in experiments:\n",
                    "        h = exp['history']\n",
                    "        plt.plot(h['epoch'], h['train'], marker='o', label=f\"Train W={exp['workers']} E={exp['epochs']}\")\n",
                    "    plt.title('Train accuracy por época')\n",
                    "    plt.xlabel('Época')\n",
                    "    plt.ylabel('Accuracy')\n",
                    "    plt.grid(True)\n",
                    "    plt.legend()\n",
                    "    plt.show()\n",
                    "\n",
                    "    plt.figure(figsize=(10, 6))\n",
                    "    for exp in experiments:\n",
                    "        h = exp['history']\n",
                    "        plt.plot(h['epoch'], h['test'], marker='s', label=f\"Test W={exp['workers']} E={exp['epochs']}\")\n",
                    "    plt.title('Test accuracy por época')\n",
                    "    plt.xlabel('Época')\n",
                    "    plt.ylabel('Accuracy')\n",
                    "    plt.grid(True)\n",
                    "    plt.legend()\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin experimentos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 12. Evolución del costo por época\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(experiments) > 0:\n",
                    "    plt.figure(figsize=(10, 6))\n",
                    "    for exp in experiments:\n",
                    "        h = exp['history']\n",
                    "        plt.plot(h['epoch'], h['cost'], marker='o', label=f\"W={exp['workers']} E={exp['epochs']}\")\n",
                    "    plt.title('Costo por época')\n",
                    "    plt.xlabel('Época')\n",
                    "    plt.ylabel('Costo')\n",
                    "    plt.grid(True)\n",
                    "    plt.legend()\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin experimentos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 13. Tiempo por época\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(experiments) > 0:\n",
                    "    plt.figure(figsize=(10, 6))\n",
                    "    for exp in experiments:\n",
                    "        h = exp['history']\n",
                    "        plt.plot(h['epoch'], h['epoch_time'], marker='o', label=f\"W={exp['workers']} E={exp['epochs']}\")\n",
                    "    plt.title('Tiempo por época')\n",
                    "    plt.xlabel('Época')\n",
                    "    plt.ylabel('Segundos')\n",
                    "    plt.grid(True)\n",
                    "    plt.legend()\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin experimentos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 14. Tiempo acumulado por experimento\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(experiments) > 0:\n",
                    "    plt.figure(figsize=(10, 6))\n",
                    "    for exp in experiments:\n",
                    "        h = exp['history']\n",
                    "        plt.plot(h['epoch'], h['total_time'], marker='o', label=f\"W={exp['workers']} E={exp['epochs']}\")\n",
                    "    plt.title('Tiempo acumulado')\n",
                    "    plt.xlabel('Época')\n",
                    "    plt.ylabel('Segundos')\n",
                    "    plt.grid(True)\n",
                    "    plt.legend()\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin experimentos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 15. Speedup y eficiencia\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(summary_df) > 0:\n",
                    "    base_idx = summary_df['Workers'].idxmin()\n",
                    "    base_time = summary_df.loc[base_idx, 'Tiempo total (s)']\n",
                    "    speedup_df = summary_df[['Workers', 'Tiempo total (s)']].copy()\n",
                    "    speedup_df['Speedup'] = base_time / speedup_df['Tiempo total (s)']\n",
                    "    speedup_df['Eficiencia'] = speedup_df['Speedup'] / speedup_df['Workers']\n",
                    "    speedup_df\n",
                    "\n",
                    "    plt.figure(figsize=(9, 5))\n",
                    "    plt.plot(speedup_df['Workers'], speedup_df['Speedup'], marker='o', label='Speedup')\n",
                    "    plt.plot(speedup_df['Workers'], speedup_df['Eficiencia'], marker='s', label='Eficiencia')\n",
                    "    plt.title('Speedup y eficiencia')\n",
                    "    plt.xlabel('Workers')\n",
                    "    plt.ylabel('Valor')\n",
                    "    plt.grid(True)\n",
                    "    plt.legend()\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('Sin datos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 16. Historial del experimento más reciente\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(experiments) > 0:\n",
                    "    last_exp = experiments[-1]\n",
                    "    print(f\"Último experimento cargado: workers={last_exp['workers']}, epochs={last_exp['epochs']}\")\n",
                    "    last_exp['history']\n",
                    "else:\n",
                    "    print('Sin experimentos.')\n"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 17. Conclusiones automáticas\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if len(summary_df) > 0:\n",
                    "    best_test_row = summary_df.sort_values(by='Test final', ascending=False).iloc[0]\n",
                    "    best_time_row = summary_df.sort_values(by='Tiempo total (s)', ascending=True).iloc[0]\n",
                    "\n",
                    "    print('Resumen automático del análisis')\n",
                    "    print('--------------------------------')\n",
                    "    print(f\"Mejor accuracy final de test: {best_test_row['Test final']:.4f} con {int(best_test_row['Workers'])} workers y {int(best_test_row['Épocas'])} épocas.\")\n",
                    "    print(f\"Configuración más rápida: {int(best_time_row['Workers'])} workers con tiempo total de {best_time_row['Tiempo total (s)']:.2f} s.\")\n",
                    "\n",
                    "    for _, row in summary_df.iterrows():\n",
                    "        gap = row['Gap train-test']\n",
                    "        if gap < 0.02:\n",
                    "            conclusion = 'buena generalización'\n",
                    "        elif gap < 0.05:\n",
                    "            conclusion = 'generalización aceptable'\n",
                    "        else:\n",
                    "            conclusion = 'posible sobreajuste'\n",
                    "\n",
                    "        print(\n",
                    "            f\"Workers={int(row['Workers'])}, Épocas={int(row['Épocas'])}: \"\n",
                    "            f\"Train={row['Train final']:.4f}, Test={row['Test final']:.4f}, \"\n",
                    "            f\"Gap={gap:.4f}, Tiempo={row['Tiempo total (s)']:.2f}s -> {conclusion}\"\n",
                    "        )\n",
                    "else:\n",
                    "    print('No hay resultados para analizar.')\n"
                ],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.x",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

    print(f"  📓 Notebook comparativo generado: {nb_path}")


# ==========================================================
# 8. GUARDADO DE RESULTADOS
# ==========================================================
def save_results(
    history: List[Dict],
    params: Dict[str, np.ndarray],
    n_workers: int,
    epochs: int,
    final_train_acc: float,
    final_test_acc: float,
    total_time: float,
) -> None:
    os.makedirs("results", exist_ok=True)

    csv_path = f"results/history_w{n_workers}_e{epochs}.csv"
    json_path = f"results/summary_w{n_workers}_e{epochs}.json"
    npz_path = f"results/params_socket_w{n_workers}_e{epochs}.npz"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "cost",
                "train",
                "test",
                "epoch_time",
                "total_time",
            ],
        )
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "workers": n_workers,
        "epochs": epochs,
        "learning_rate": ALPHA,
        "layer_dims": LAYER_DIMS,
        "seed": SEED,
        "n_train": N_TRAIN,
        "print_every": PRINT_EVERY,
        "final_train_acc": float(final_train_acc),
        "final_test_acc": float(final_test_acc),
        "total_time_sec": float(total_time),
        "history_points": len(history),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    np.savez(npz_path, **params)

    print(f"  💾 {csv_path}")
    print(f"  💾 {json_path}")
    print(f"  💾 {npz_path}")

    generate_notebook(server_ip=SERVER_IP_FOR_NOTEBOOK, port=PORT)


# ==========================================================
# 9. BUCLE PRINCIPAL DE ENTRENAMIENTO
# ==========================================================
def train(n_workers: int, epochs: int, port: int = PORT):
    L = len(LAYER_DIMS) - 1

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  Servidor — Entrenamiento Distribuido vía Sockets       ║")
    print(f"║  Workers: {n_workers:<4}  Épocas: {epochs:<5}  LR: {ALPHA:<8}      ║")
    print("╚══════════════════════════════════════════════════════════╝")

    X_train, Y_train, X_test, Y_test = load_mnist()

    batches = stratified_split_workers(
        X_train,
        Y_train,
        n_workers=n_workers,
        seed=SEED,
    )
    print_distribution(batches, label=f"n_workers={n_workers}")

    params = init_params()

    worker_sockets, _ = accept_workers(n_workers, port=port)

    try:
        print("  Enviando datos a workers...")
        for wid, (sock, (X_w, Y_w)) in enumerate(zip(worker_sockets, batches)):
            msg = recv_msg(sock)
            if msg.get("type") != "ready":
                raise RuntimeError(
                    f"Esperaba 'ready' del worker {wid}, recibí {msg.get('type')}"
                )

            send_msg(sock, {
                "type": "data",
                "worker_id": wid,
                "X": X_w,
                "Y": Y_w,
                "layer_dims": LAYER_DIMS,
                "alpha": ALPHA,
            })
            print(f"  → Worker {wid}: {X_w.shape[1]} ejemplos enviados")

        print(f"\n{'=' * 72}")
        print(f"  {'Época':>5}  {'Costo':>9}  {'Train':>8}  {'Test':>8}  {'t_ep':>8}  {'t_tot':>8}")
        print(f"  {'-' * 65}")

        t_start = time.time()
        history: List[Dict] = []

        for epoch in range(epochs):
            t_ep = time.time()

            send_to_all(worker_sockets, {
                "type": "params",
                "params": params,
                "epoch": epoch,
            })

            grad_msgs = recv_from_all(worker_sockets)

            for i, msg in enumerate(grad_msgs):
                if msg.get("type") != "grads":
                    raise RuntimeError(
                        f"Respuesta inesperada del worker {i}: {msg.get('type')}"
                    )

            avg_grads = average_gradients(grad_msgs, L)
            avg_cost = float(np.mean([m["cost"] for m in grad_msgs]))

            params = update_params(params, avg_grads, L)

            epoch_time = time.time() - t_ep
            total_time = time.time() - t_start

            tr = accuracy(X_train, Y_train, params, L)
            te = accuracy(X_test, Y_test, params, L)

            row = {
                "epoch": int(epoch),
                "cost": float(avg_cost),
                "train": float(tr),
                "test": float(te),
                "epoch_time": float(epoch_time),
                "total_time": float(total_time),
            }
            history.append(row)

            if epoch % PRINT_EVERY == 0 or epoch == epochs - 1:
                print(
                    f"  {epoch:5d}  {avg_cost:9.4f}  {tr:8.4f}  {te:8.4f}  "
                    f"{epoch_time:7.3f}s  {total_time:7.1f}s"
                )

        send_to_all(worker_sockets, {"type": "stop"})

        final_train = accuracy(X_train, Y_train, params, L)
        final_test = accuracy(X_test, Y_test, params, L)
        total = time.time() - t_start

        print(f"\n  ✓ Train final : {final_train * 100:.2f}%")
        print(f"  ✓ Test final  : {final_test * 100:.2f}%")
        print(f"  ⏱  Tiempo     : {total:.1f}s ({total / 60:.1f} min)")

        save_results(
            history=history,
            params=params,
            n_workers=n_workers,
            epochs=epochs,
            final_train_acc=final_train,
            final_test_acc=final_test,
            total_time=total,
        )

        return params, history

    finally:
        for sock in worker_sockets:
            try:
                sock.close()
            except Exception:
                pass


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Servidor de entrenamiento distribuido MNIST"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Número de workers a esperar (default: 2)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Épocas de entrenamiento (default: 200)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=PORT,
        help=f"Puerto TCP (default: {PORT})",
    )
    args = parser.parse_args()

    train(
        n_workers=args.workers,
        epochs=args.epochs,
        port=args.port,
    )