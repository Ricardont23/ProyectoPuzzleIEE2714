import os
import sys
import csv
import time
import tracemalloc

import numpy as np
from skimage import data, io, transform

from GeneradorProblema import randomizador_y_gt
from Ensamblador import ensamblador, preparar_imagen
from Evaluacion import evaluar


# Uso: python Benchmark.py               (todas las imagenes, d en {0, 1, 3, 5}, semillas 1 a 3, con anclaje)
#      python Benchmark.py --sin-ancla   (lo mismo, pero ensamblando sin anclaje)
#      python Benchmark.py --estres      (agrega un caso de 9x9 con parches de 512 px)


def cargar_casos():

    # Cada caso es [nombre, imagen, R, C] con parches entre 64 y 512 px
    casos = [
        ['rocket', data.rocket(), 5, 5],
        ['coffee', data.coffee(), 5, 6],
        ['astronaut', data.astronaut(), 6, 6],
        ['chelsea', data.chelsea(), 4, 5],
        ['ihc', data.immunohistochemistry(), 7, 7],
        ['hubble', data.hubble_deep_field(), 7, 8],
        ['retina', data.retina(), 9, 9],
        ['motorcycle', data.stereo_motorcycle()[0], 6, 9],
        ['cat', data.cat(), 4, 5],
    ]

    # Imagenes de scikit-learn, si esta instalado
    try:
        from sklearn.datasets import load_sample_image
        casos.append(['china', load_sample_image('china.jpg'), 5, 6])
        casos.append(['flower', load_sample_image('flower.jpg'), 6, 6])
    except ImportError:
        pass

    # Imagenes propias de la carpeta ImagenesPrueba
    propias = [
        ['Abell', 'ImagenesPrueba/Abell.jpg', 9, 9],
        ['AbelCortado', 'ImagenesPrueba/AbelCortado.png', 5, 8],
        ['24pieces', 'ImagenesPrueba/24pieces1_solved.png', 6, 9],
    ]
    for i in range(len(propias)):
        if os.path.exists(propias[i][1]):
            imagen = preparar_imagen(io.imread(propias[i][1]))
            casos.append([propias[i][0], imagen, propias[i][2], propias[i][3]])

    return casos


def correr_benchmark(casos, semillas=(1, 2, 3), usar_ancla=True):

    filas = []

    for i in range(len(casos)):
        nombre = casos[i][0]
        imagen = preparar_imagen(casos[i][1])
        R = casos[i][2]
        C = casos[i][3]

        for d in [0, 1, 3, 5]:
            for seed in semillas:

                mosaico, gt = randomizador_y_gt(imagen, R, C, d, seed)
                a = gt['anclaje_1_indexed']
                ancla = ((a['rs'], a['cs']), (a['rt'], a['ct']))
                if not usar_ancla:
                    ancla = None

                salida = ensamblador(mosaico, R, C, ancla)
                A_pos, A_adj = evaluar(salida['P_hat'], gt['P_GT'])

                filas.append([nombre, R, C, d, seed, salida['d_est'], A_pos, A_adj, salida['tiempos']['total']])

        print(f'{nombre} listo', flush=True)

    return filas


def resumir(filas):

    # Resumen por imagen
    nombres = []
    for i in range(len(filas)):
        if filas[i][0] not in nombres:
            nombres.append(filas[i][0])

    print()
    print(f'{"imagen":12s} {"perfectos":>10s} {"A_pos":>6s} {"A_adj":>6s} {"t medio [s]":>11s}')
    for nombre in nombres:
        sub = [f for f in filas if f[0] == nombre]
        perfectos = sum(1 for f in sub if f[6] == 1.0)
        print(f'{nombre:12s} {perfectos:>4d} de {len(sub):<3d} {np.mean([f[6] for f in sub]):6.3f} '
              f'{np.mean([f[7] for f in sub]):6.3f} {np.mean([f[8] for f in sub]):11.3f}')

    # Resumen por interleave
    print()
    for d in [0, 1, 3, 5]:
        sub = [f for f in filas if f[3] == d]
        perfectos = sum(1 for f in sub if f[6] == 1.0)
        d_ok = sum(1 for f in sub if f[5] == d)
        print(f'd = {d}: perfectos {perfectos} de {len(sub)}, interleave correcto {d_ok} de {len(sub)}')

    perfectos = sum(1 for f in filas if f[6] == 1.0)
    print()
    print(f'Total: {perfectos} reconstrucciones perfectas de {len(filas)}')
    print(f'Tiempo maximo por caso: {max(f[8] for f in filas):.2f} s')


def prueba_estres(usar_ancla=True):

    # 9 x 9 parches de 512 px (mas 5 px de interleave): el caso mas grande permitido
    imagen = transform.resize(data.astronaut(), (9 * 517, 9 * 517), order=1)
    imagen = (imagen * 255).astype(np.uint8)

    mosaico, gt = randomizador_y_gt(imagen, 9, 9, 5, 1)
    a = gt['anclaje_1_indexed']
    ancla = ((a['rs'], a['cs']), (a['rt'], a['ct']))
    if not usar_ancla:
        ancla = None

    # Medimos el tiempo sin tracemalloc, porque el seguimiento de memoria hace mas lento a Python
    t0 = time.perf_counter()
    salida = ensamblador(mosaico, 9, 9, ancla)
    tiempo = time.perf_counter() - t0

    # Luego medimos el pico de memoria en una segunda ejecucion
    tracemalloc.start()
    ensamblador(mosaico, 9, 9, ancla)
    actual, pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    A_pos, A_adj = evaluar(salida['P_hat'], gt['P_GT'])
    print()
    print(f'Estres 9x9 con parches de 512 px: A_pos = {A_pos:.3f}, tiempo = {tiempo:.2f} s, '
          f'memoria pico = {pico / 1e6:.0f} MB')


if __name__ == '__main__':

    usar_ancla = '--sin-ancla' not in sys.argv
    if usar_ancla:
        print('Modo con anclaje')
        archivo = 'resultados/benchmark.csv'
    else:
        print('Modo sin anclaje')
        archivo = 'resultados/benchmark_sin_ancla.csv'

    casos = cargar_casos()
    filas = correr_benchmark(casos, usar_ancla=usar_ancla)

    os.makedirs('resultados', exist_ok=True)
    with open(archivo, 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(['imagen', 'R', 'C', 'd', 'seed', 'd_est', 'A_pos', 'A_adj', 'tiempo_s'])
        for fila in filas:
            escritor.writerow(fila)

    resumir(filas)

    if '--estres' in sys.argv:
        prueba_estres(usar_ancla)
