import sys
import json

import numpy as np


def evaluar(P_hat, P_GT):

    # Rutina externa: solo se usa despues del ensamblado, comparando P_hat con el ground truth
    P_hat = np.array(P_hat)
    P_GT = np.array(P_GT)

    R = P_GT.shape[0]
    C = P_GT.shape[1]

    # Exactitud de posicion: parches ubicados en su celda correcta
    correctos = 0
    for r in range(R):
        for c in range(C):
            if P_hat[r, c] == P_GT[r, c]:
                correctos += 1
    A_pos = correctos / (R * C)

    # Guardamos las adyacencias verdaderas (izquierda -> derecha y arriba -> abajo)
    horizontales = set()
    verticales = set()
    for r in range(R):
        for c in range(C - 1):
            horizontales.add((P_GT[r, c], P_GT[r, c + 1]))
    for r in range(R - 1):
        for c in range(C):
            verticales.add((P_GT[r, c], P_GT[r + 1, c]))

    # Contamos cuantas adyacencias verdaderas aparecen en la reconstruccion
    recuperadas = 0
    for r in range(R):
        for c in range(C - 1):
            if (P_hat[r, c], P_hat[r, c + 1]) in horizontales:
                recuperadas += 1
    for r in range(R - 1):
        for c in range(C):
            if (P_hat[r, c], P_hat[r + 1, c]) in verticales:
                recuperadas += 1

    N_adj = R * (C - 1) + (R - 1) * C
    A_adj = recuperadas / N_adj

    return A_pos, A_adj


if __name__ == "__main__":

    # Uso: python Evaluacion.py salida.json datos_gt.json
    # salida.json es el archivo que guarda main.py y datos_gt.json el que guarda el generador
    if len(sys.argv) != 3:
        print("Uso: python Evaluacion.py salida.json datos_gt.json")
        sys.exit(1)

    with open(sys.argv[1], encoding="utf-8") as f:
        salida = json.load(f)
    with open(sys.argv[2], encoding="utf-8") as f:
        gt = json.load(f)

    A_pos, A_adj = evaluar(salida["P_hat"], gt["P_GT"])

    print("Interleave estimado:", salida["d_est"], "| real:", gt["d_real"])
    print(f"A_pos = {A_pos:.4f}")
    print(f"A_adj = {A_adj:.4f}")
