import numpy as np
from skimage import data

from GeneradorProblema import randomizador_y_gt
from Ensamblador import ensamblador
from Evaluacion import evaluar


# Probamos el modo sin anclaje (bonus): el ensamblador recibe solo el mosaico, R y C.
casos = [
    ['rocket', data.rocket(), 5, 5],
    ['coffee', data.coffee(), 5, 6],
    ['astronaut', data.astronaut(), 6, 6],
    ['ihc', data.immunohistochemistry(), 7, 7],
    ['retina', data.retina(), 9, 9],
]

print(f'{"imagen":10s} {"R x C":6s} {"d":>2s} {"d_est":>5s} {"A_pos":>6s} {"A_adj":>6s} {"t [s]":>6s}')

perfectos = 0
total = 0
for i in range(len(casos)):
    nombre = casos[i][0]
    imagen = casos[i][1]
    R = casos[i][2]
    C = casos[i][3]

    for d in [0, 1, 3, 5]:

        mosaico, gt = randomizador_y_gt(imagen, R, C, d, 13)

        # No le pasamos el anclaje al ensamblador
        salida = ensamblador(mosaico, R, C)

        A_pos, A_adj = evaluar(salida['P_hat'], gt['P_GT'])
        assert salida['modo'] == 'sin anclaje'
        assert salida['imagen'].shape == mosaico.shape

        if A_pos == 1.0:
            perfectos += 1
        total += 1

        print(f'{nombre:10s} {R}x{C:<4d} {d:2d} {salida["d_est"]:5d} {A_pos:6.2f} {A_adj:6.2f} '
              f'{salida["tiempos"]["total"]:6.2f}')

print()
print(f'Reconstrucciones perfectas sin anclaje: {perfectos} de {total}')
