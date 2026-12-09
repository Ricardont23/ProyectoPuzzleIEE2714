import os
import json

import numpy as np
from skimage import data, transform

from GeneradorProblema import randomizador_y_gt
from EstimadorExtractor import mascara_separacion
from Evaluacion import evaluar


# Carpeta aparte para que estas pruebas no se mezclen con los casos de desarrollo
CARPETA = 'GT JSON/pruebas'


# ============================================================
# Parte 1: reproducibilidad con la semilla
# ============================================================

def test_reproducibilidad():

    imagen = data.coffee()

    mosaico_a, gt_a = randomizador_y_gt(imagen, 5, 6, 3, 21, carpeta=CARPETA)
    mosaico_b, gt_b = randomizador_y_gt(imagen, 5, 6, 3, 21, carpeta=CARPETA)
    mosaico_c, gt_c = randomizador_y_gt(imagen, 5, 6, 3, 22, carpeta=CARPETA)

    # Con la misma semilla todo debe ser identico
    assert np.array_equal(mosaico_a, mosaico_b)
    assert gt_a['P_GT'] == gt_b['P_GT']
    assert gt_a['anclaje_1_indexed'] == gt_b['anclaje_1_indexed']

    # Con otra semilla la permutacion debe cambiar
    assert gt_a['P_GT'] != gt_c['P_GT']

    print('  Misma semilla, mismo mosaico y ground truth. Otra semilla, otra permutacion: OK')


# ============================================================
# Parte 2: rechazo de configuraciones invalidas
# ============================================================

def test_rechazo():

    grande = (transform.resize(data.astronaut(), (2400, 2400), order=1) * 255).astype(np.uint8)

    invalidos = [
        ['R menor que 4', data.coffee(), 3, 6, 1],
        ['C mayor que 9', data.coffee(), 5, 10, 1],
        ['d fuera de {0, 1, 3, 5}', data.coffee(), 5, 6, 2],
        ['parches de menos de 64 px', data.chelsea(), 5, 5, 0],
        ['parches de mas de 512 px', grande, 4, 4, 0],
        ['imagen en escala de grises', data.camera(), 5, 5, 0],
        ['imagen en punto flotante', data.coffee().astype(np.float64) / 255, 5, 6, 0],
    ]

    for i in range(len(invalidos)):
        nombre = invalidos[i][0]
        imagen = invalidos[i][1]
        R = invalidos[i][2]
        C = invalidos[i][3]
        d = invalidos[i][4]

        rechazado = False
        try:
            randomizador_y_gt(imagen, R, C, d, 1, carpeta=CARPETA)
        except ValueError:
            rechazado = True

        assert rechazado, nombre
        print(f'  Rechaza {nombre}: OK')


# ============================================================
# Parte 3: geometria del crop y de las franjas
# ============================================================

def test_geometria():

    imagen = data.rocket()
    H_0 = imagen.shape[0]
    W_0 = imagen.shape[1]
    R = 5
    C = 6

    for d in [0, 1, 3, 5]:

        mosaico, gt = randomizador_y_gt(imagen, R, C, d, 4, carpeta=CARPETA)

        s_h = H_0 // R
        s_w = W_0 // C

        # El mosaico mide exactamente R * s_h por C * s_w
        assert mosaico.shape == (R * s_h, C * s_w, 3)

        # Las franjas son exactamente cero
        masc_f = mascara_separacion(s_h, R, d)
        masc_c = mascara_separacion(s_w, C, d)
        assert mosaico[masc_f, :].max(initial=0) == 0
        assert mosaico[:, masc_c].max(initial=0) == 0

        # Cada franja interna mide d pixeles: q antes del parche y q + 1 despues
        q = d // 2
        if d > 0:
            assert masc_f[:q].all() and not masc_f[q]
            assert masc_f[s_h - q - 1:s_h].all() and not masc_f[s_h - q - 2]

        # El tamaño util del parche guardado en el ground truth es s - d
        assert gt['p_h'] == s_h - d
        assert gt['p_w'] == s_w - d

    print('  Tamano del mosaico, franjas en cero, q pixeles antes y q + 1 despues: OK')


# ============================================================
# Parte 4: consistencia del ground truth y del anclaje
# ============================================================

def test_ground_truth():

    R = 6
    C = 6

    for seed in [1, 2, 3, 4, 5]:

        mosaico, gt = randomizador_y_gt(data.astronaut(), R, C, 3, seed, carpeta=CARPETA)
        P_GT = np.array(gt['P_GT'])

        # P_GT es una permutacion de 1..N
        assert sorted(P_GT.flatten().tolist()) == list(range(1, R * C + 1))

        # El anclaje coincide con P_GT: el parche k = (rs - 1) * C + cs va en (rt, ct)
        a = gt['anclaje_1_indexed']
        k = (a['rs'] - 1) * C + a['cs']
        assert P_GT[a['rt'] - 1, a['ct'] - 1] == k

        # El archivo guardado tiene el mismo contenido que el diccionario devuelto
        ruta = os.path.join(CARPETA, f'datos_R{R}_C{C}_d3_seed{seed}.json')
        with open(ruta, encoding='utf-8') as f:
            guardado = json.load(f)
        assert guardado == gt

    print('  P_GT es una permutacion, el anclaje coincide con P_GT y el archivo guardado es correcto: OK')


# ============================================================
# Parte 5: metricas de evaluacion en casos conocidos
# ============================================================

def test_evaluacion():

    R = 5
    C = 5
    N_adj = R * (C - 1) + (R - 1) * C
    P_GT = np.arange(1, R * C + 1).reshape(R, C)

    # Reconstruccion perfecta
    A_pos, A_adj = evaluar(P_GT, P_GT)
    assert A_pos == 1.0 and A_adj == 1.0

    # Corrimiento ciclico de una columna: ninguna pieza en su celda, pero casi todas las uniones correctas
    corrida = np.roll(P_GT, 1, axis=1)
    A_pos, A_adj = evaluar(corrida, P_GT)
    assert A_pos == 0.0
    assert abs(A_adj - (R * (C - 2) + (R - 1) * C) / N_adj) < 1e-12

    # Intercambio de dos piezas interiores no vecinas: se pierden 2 posiciones y 8 uniones
    cambiada = P_GT.copy()
    cambiada[1, 1], cambiada[3, 3] = cambiada[3, 3], cambiada[1, 1]
    A_pos, A_adj = evaluar(cambiada, P_GT)
    assert abs(A_pos - (R * C - 2) / (R * C)) < 1e-12
    assert abs(A_adj - (N_adj - 8) / N_adj) < 1e-12

    print('  A_pos y A_adj correctos en casos conocidos (perfecto, corrimiento e intercambio): OK')


print('Parte 1: reproducibilidad')
test_reproducibilidad()
print()
print('Parte 2: rechazo de configuraciones invalidas')
test_rechazo()
print()
print('Parte 3: geometria')
test_geometria()
print()
print('Parte 4: ground truth y anclaje')
test_ground_truth()
print()
print('Parte 5: evaluacion')
test_evaluacion()
