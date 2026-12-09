import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import data

from GeneradorProblema import randomizador_y_gt
from EstimadorExtractor import mascara_separacion, estimar_interleave, extraer_parches
from Ensamblador import ensamblador
from Interpolador import interpolar_franjas, visualizar_reconstruccion
from Evaluacion import evaluar


# Carpetas que usan el generador y este test
os.makedirs('GT JSON', exist_ok=True)
os.makedirs('resultados', exist_ok=True)


# ============================================================
# Parte 1: pruebas del interpolador por si solo
# ============================================================

def mosaico_sin_permutar(imagen, R, C, d):

    # Ponemos en cero las franjas de la imagen sin desordenar los parches
    H = imagen.shape[0]
    W = imagen.shape[1]
    s_h = H // R
    s_w = W // C

    masc_f = mascara_separacion(s_h, R, d)
    masc_c = mascara_separacion(s_w, C, d)

    mosaico = imagen[:R * s_h, :C * s_w].copy()
    mosaico[masc_f, :] = 0
    mosaico[:, masc_c] = 0

    return mosaico, masc_f, masc_c


def test_rampa_lineal():

    # En una imagen que varia linealmente en x e y, la interpolacion lineal/bilineal
    # debe recuperar las franjas internas (salvo el redondeo a 8 bits)
    R = 5
    C = 6
    H = 425
    W = 600

    y = np.arange(H)[:, None]
    x = np.arange(W)[None, :]
    canal = 40 + 0.15 * x + 0.2 * y
    imagen = np.stack([canal, canal * 0.8, canal * 0.6], axis=2)
    imagen = np.rint(imagen).astype(np.uint8)

    for d in [1, 3, 5]:

        mosaico, masc_f, masc_c = mosaico_sin_permutar(imagen, R, C, d)
        interpolada = interpolar_franjas(mosaico, R, C, d)

        # Solo comparamos franjas internas (el borde externo usa extension del valor de borde)
        q = d // 2
        interna_f = masc_f.copy()
        interna_f[:q] = False
        interna_f[-(q + 1):] = False
        interna_c = masc_c.copy()
        interna_c[:q] = False
        interna_c[-(q + 1):] = False

        # Filas y columnas de franja que estan en el borde externo de la imagen
        borde_f = masc_f & ~interna_f
        borde_c = masc_c & ~interna_c

        franjas = np.zeros((H, W), dtype=bool)
        franjas[interna_f, :] = True
        franjas[:, interna_c] = True
        # Quitamos el borde externo para no mezclarlo con la extension del valor de borde
        franjas[borde_f, :] = False
        franjas[:, borde_c] = False

        error = np.abs(interpolada.astype(int) - imagen.astype(int))[franjas].max()
        print(f'  Rampa lineal d={d}: error maximo en franjas internas = {error} niveles')
        assert error <= 1


def test_propiedades(imagen, R, C):

    for d in [0, 1, 3, 5]:

        mosaico, masc_f, masc_c = mosaico_sin_permutar(imagen, R, C, d)
        interpolada = interpolar_franjas(mosaico, R, C, d)

        # Mismas dimensiones y tipo que la entrada
        assert interpolada.shape == mosaico.shape
        assert interpolada.dtype == np.uint8

        # Los pixeles que no son franja no se modifican
        validos = (~masc_f)[:, None] & (~masc_c)[None, :]
        assert np.array_equal(interpolada[validos], mosaico[validos])

        # No quedan pixeles completamente negros en las franjas (la imagen original no tiene ceros)
        franjas = ~validos
        if d > 0:
            negros = (interpolada[franjas].max(axis=1) == 0).sum()
            assert negros == 0

        # Con d = 0 la salida es identica a la entrada
        if d == 0:
            assert np.array_equal(interpolada, mosaico)

    print('  Dimensiones, tipo, pixeles validos intactos y franjas sin ceros: OK')


print('Parte 1: pruebas del interpolador')
test_rampa_lineal()
test_propiedades(data.rocket(), 5, 5)
print()


# ============================================================
# Parte 2: estimador robusto ante bloques negros dentro de la imagen
# ============================================================

def imagen_con_negros(imagen):

    # Agregamos una fila completa, una columna completa y un bloque grande en negro puro
    adversa = imagen.copy()
    H = adversa.shape[0]
    W = adversa.shape[1]
    adversa[H // 3, :] = 0
    adversa[:, W // 2] = 0
    adversa[H // 2:H // 2 + 120, W // 5:W // 5 + 200] = 0
    return adversa


print('Parte 2: estimador del interleave con contenido negro')
adversa = imagen_con_negros(data.astronaut())
for d in [0, 1, 3, 5]:
    mosaico, gt = randomizador_y_gt(adversa, 6, 6, d, 7)
    d_est, diagnostico = estimar_interleave(mosaico, 6, 6)
    print(f'  d real = {d}, d estimado = {d_est}, diagnostico = {diagnostico}')
    assert d_est == d
print()


# ============================================================
# Parte 3: flujo completo (generador -> ensamblador -> interpolacion -> evaluacion)
# ============================================================

def flujo_completo(imagen, R, C, d, seed):

    mosaico, gt = randomizador_y_gt(imagen, R, C, d, seed)

    # El ensamblador solo recibe el mosaico, R, C y el anclaje
    a = gt['anclaje_1_indexed']
    ancla = ((a['rs'], a['cs']), (a['rt'], a['ct']))

    salida = ensamblador(mosaico, R, C, ancla)

    # Recien ahora usamos el ground truth
    A_pos, A_adj = evaluar(salida['P_hat'], gt['P_GT'])

    assert salida['interpolada'].shape == mosaico.shape

    return {
        'mosaico': mosaico,
        'reconstruida': salida['imagen'],
        'interpolada': salida['interpolada'],
        'd_est': salida['d_est'],
        'A_pos': A_pos,
        'A_adj': A_adj,
        't_ensamblado': salida['tiempos']['total'] - salida['tiempos']['reconstruccion_e_interpolacion'],
        't_interpolacion': salida['tiempos']['reconstruccion_e_interpolacion'],
    }


# Imagen y grilla de cada caso (parches entre 64 y 512 px, R y C entre 4 y 9)
casos = [
    ['rocket', data.rocket(), 5, 5],
    ['coffee', data.coffee(), 5, 6],
    ['astronaut', data.astronaut(), 6, 6],
    ['chelsea', data.chelsea(), 4, 5],
    ['ihc', data.immunohistochemistry(), 7, 7],
    ['hubble', data.hubble_deep_field(), 7, 8],
    ['retina', data.retina(), 9, 9],
]

print('Parte 3: flujo completo')
print(f'  {"imagen":10s} {"R x C":6s} {"d":>2s} {"d_est":>5s} {"A_pos":>6s} {"A_adj":>6s} {"t_ens [s]":>9s} {"t_interp [s]":>12s}')

filas = []
for i in range(len(casos)):
    nombre = casos[i][0]
    imagen = casos[i][1]
    R = casos[i][2]
    C = casos[i][3]

    for d in [0, 1, 3, 5]:
        res = flujo_completo(imagen, R, C, d, seed=13)
        filas.append([nombre, R, C, d, res['d_est'], res['A_pos'], res['A_adj'], res['t_ensamblado'], res['t_interpolacion']])
        print(f'  {nombre:10s} {R}x{C:<4d} {d:2d} {res["d_est"]:5d} {res["A_pos"]:6.2f} {res["A_adj"]:6.2f} '
              f'{res["t_ensamblado"]:9.2f} {res["t_interpolacion"]:12.3f}')

        # Guardamos la visualizacion de cada caso
        fig = visualizar_reconstruccion(res['mosaico'], res['reconstruida'], res['interpolada'],
                                        titulo=f'{nombre}, {R}x{C}, d = {d}: A_pos = {res["A_pos"]:.2f}, A_adj = {res["A_adj"]:.2f}',
                                        ruta=f'resultados/interpolacion_{nombre}_d{d}.png')
        plt.close(fig)

# Resumen global
perfectos = 0
for i in range(len(filas)):
    if filas[i][5] == 1.0:
        perfectos += 1
d_correctos = 0
for i in range(len(filas)):
    if filas[i][3] == filas[i][4]:
        d_correctos += 1

print()
print(f'  Interleave estimado correctamente: {d_correctos} de {len(filas)}')
print(f'  Reconstrucciones perfectas (A_pos = 1): {perfectos} de {len(filas)}')
