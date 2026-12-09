import os
import csv
import math
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import data, transform

from GeneradorProblema import randomizador_y_gt
from EstimadorExtractor import mascara_separacion, estimar_interleave, extraer_parches
from FuncionCosto import calcular_matrices_compatibilidad
from EnsambadorBF import ensamblar_best_first, refinar_intercambios
from Ensamblador import ensamblador
from Benchmark import cargar_casos
from Evaluacion import evaluar


# Uso: python Experimentos.py
# Genera en resultados/figuras/ las figuras y tablas para el informe:
#   fig_ablacion.png      tasa de exito por interleave al agregar cada parte del metodo
#   fig_por_imagen.png    reconstrucciones perfectas por imagen, con y sin anclaje
#   fig_tiempos.png       tiempo de ejecucion segun el numero de parches
#   fig_ejemplos.png      un caso resuelto y un caso de falla
#   tabla_ablacion.csv    resumen numerico de la ablacion
#   tabla_estimador.csv   aciertos del estimador del interleave con contenido negro agregado

CARPETA = 'resultados/figuras'
CARPETA_GT = 'GT JSON/experimentos'
SEMILLAS = [1, 2, 3]
VALORES_D = [0, 1, 3, 5]

# Estilo comun de las figuras (ancho de texto de un informe A4, unos 16 cm)
plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'legend.frameon': False, 'axes.titlelocation': 'left',
})
AZUL = '#2a78d6'
NARANJO = '#eb6834'
GRIS = '#9a9a9a'
ASTRONOMICAS = ['hubble', 'Abell', 'AbelCortado']

ETAPAS = [
    ['interleave_y_extraccion', 'Estimar d y extraer', '#9a9a9a', 'la estimación de d y extracción'],
    ['costos', 'Costos', '#0072B2', 'el cálculo de costos'],
    ['ensamblaje', 'Ensamblaje', '#E69F00', 'el ensamblaje'],
    ['refinamiento', 'Refinamiento', '#009E73', 'el refinamiento'],
    ['reconstruccion_e_interpolacion', 'Reconstruir e interpolar', '#CC79A7', 'la reconstrucción'],
]


# ============================================================
# Ablacion: agregamos una parte del metodo a la vez
# ============================================================

# Cada variante es [nombre corto, parametros del costo, refinar]
VARIANTES = [
    ['Base', dict(p=1.0, sigma=0, extrapolar_al_centro=False, termino_directo=False), False],
    ['+ refinamiento (final)', dict(p=0.5, sigma=1.0, extrapolar_al_centro=True, termino_directo=True), True],
]


def generar_casos(casos):

    # Generamos una sola vez todos los mosaicos (imagen x d x semilla) y extraemos sus parches
    lista = []
    for i in range(len(casos)):
        nombre = casos[i][0]
        imagen = casos[i][1]
        R = casos[i][2]
        C = casos[i][3]
        for d in VALORES_D:
            for seed in SEMILLAS:
                mosaico, gt = randomizador_y_gt(imagen, R, C, d, seed, carpeta=CARPETA_GT)
                d_est, diagnostico = estimar_interleave(mosaico, R, C)
                parches = extraer_parches(mosaico, R, C, d_est)
                lista.append({'nombre': nombre, 'R': R, 'C': C, 'd': d, 'seed': seed, 'd_est': d_est,
                              'mosaico': mosaico, 'parches': parches, 'gt': gt})
    return lista


def correr_variante(lista, parametros, refinar):

    # Ensamblamos todos los casos con una variante del costo (siempre con anclaje y beta = 0.9)
    filas = []
    for caso in lista:
        R = caso['R']
        C = caso['C']
        a = caso['gt']['anclaje_1_indexed']
        k_ancla = (a['rs'] - 1) * C + a['cs']

        costo_h, costo_v, D_LR, D_TB = calcular_matrices_compatibilidad(caso['parches'], caso['d_est'], **parametros)
        P_hat = ensamblar_best_first(R, C, k_ancla, a['rt'], a['ct'], costo_h, costo_v)
        if refinar:
            P_hat = refinar_intercambios(P_hat, a['rt'], a['ct'], D_LR, D_TB)

        A_pos, A_adj = evaluar(P_hat, caso['gt']['P_GT'])
        filas.append([caso['nombre'], caso['d'], A_pos, A_adj])
    return filas

def correr_ensamblador(lista, usar_ancla):

    # Ensamblamos todos los casos con la funcion ensamblador (con o sin anclaje) y guardamos,
    # ademas de las metricas, el numero de parches y el tiempo de cada etapa
    filas = []
    for caso in lista:
        a = caso['gt']['anclaje_1_indexed']
        ancla = ((a['rs'], a['cs']), (a['rt'], a['ct']))
        if not usar_ancla:
            ancla = None

        salida = ensamblador(caso['mosaico'], caso['R'], caso['C'], ancla)
        A_pos, A_adj = evaluar(salida['P_hat'], caso['gt']['P_GT'])

        tiempos = []
        for etapa in ETAPAS:
            tiempos.append(salida['tiempos'][etapa[0]])

        filas.append([caso['nombre'], caso['d'], A_pos, A_adj, caso['R'] * caso['C'],
                      salida['tiempos']['total']] + tiempos)
    return filas


def correr_sin_ancla(lista):

    filas = []
    for caso in lista:
        salida = ensamblador(caso['mosaico'], caso['R'], caso['C'])
        A_pos, A_adj = evaluar(salida['P_hat'], caso['gt']['P_GT'])
        filas.append([caso['nombre'], caso['d'], A_pos, A_adj])
    return filas


def porcentaje_perfectos_por_d(filas):

    porcentajes = []
    for d in VALORES_D:
        sub = [f for f in filas if f[1] == d]
        perfectos = sum(1 for f in sub if f[2] == 1.0)
        porcentajes.append(100 * perfectos / len(sub))
    return porcentajes


def figura_ablacion(resultados, n_casos_por_d):

    fig, ax = plt.subplots(figsize=(5.6, 2.8))

    for i in range(len(VARIANTES)):
        nombre = VARIANTES[i][0]
        porcentajes = porcentaje_perfectos_por_d(resultados[i])

        # La variante final va destacada y las demas en gris
        if i == len(VARIANTES) - 1:
            color = AZUL
            grosor = 2.2
        else:
            color = GRIS
            grosor = 1.0

        ax.plot(VALORES_D, porcentajes, marker='o', markersize=3.5, color=color, linewidth=grosor)
        ax.text(5.15, porcentajes[-1], nombre, color=color, fontsize=8, va='center')

    ax.set_xticks(VALORES_D)
    ax.set_xlim(-0.3, 5.3)
    ax.set_ylim(0, 105)
    ax.set_xlabel('Interleave real d (píxeles)')
    ax.set_ylabel(f'Perfectas (% de {n_casos_por_d} casos)')
    final_d5 = porcentaje_perfectos_por_d(resultados[-1])[-1]
    base_d5 = porcentaje_perfectos_por_d(resultados[0])[-1]
    ax.set_title(f'Con d = 5 el método final resuelve {final_d5:.0f} % de los casos y el costo base '
                 f'{base_d5:.0f} % (con anclaje)')

    # Separamos las etiquetas que quedan muy juntas en d = 5
    textos = [t for t in ax.texts]
    textos.sort(key=lambda t: t.get_position()[1])
    for i in range(1, len(textos)):
        y_anterior = textos[i - 1].get_position()[1]
        x, y = textos[i].get_position()
        if y - y_anterior < 8:
            textos[i].set_position((x, y_anterior + 8))

    return fig


def figura_por_imagen(filas_con, filas_sin):

    # Ordenamos las imagenes de mas a menos reconstrucciones perfectas con anclaje
    nombres = []
    for f in filas_con:
        if f[0] not in nombres:
            nombres.append(f[0])

    perfectos_con = []
    perfectos_sin = []
    for nombre in nombres:
        perfectos_con.append(sum(1 for f in filas_con if f[0] == nombre and f[2] == 1.0))
        perfectos_sin.append(sum(1 for f in filas_sin if f[0] == nombre and f[2] == 1.0))

    orden = np.argsort(np.array(perfectos_con) + 0.01 * np.array(perfectos_sin))
    total = len(SEMILLAS) * len(VALORES_D)

    # Contamos cuantas fallas con anclaje vienen de imagenes astronomicas
    fallas = 0
    fallas_astro = 0
    for i in range(len(nombres)):
        fallas += total - perfectos_con[i]
        if nombres[i] in ASTRONOMICAS:
            fallas_astro += total - perfectos_con[i]

    # Cada imagen tiene dos marcas levemente desplazadas en altura, para que no se tapen cuando coinciden
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(nombres))
    ax.scatter([perfectos_con[k] for k in orden], y + 0.17, color=AZUL, s=20, zorder=3, label='Con anclaje')
    ax.scatter([perfectos_sin[k] for k in orden], y - 0.17, color=NARANJO, marker='s', s=18, zorder=3,
               label='Sin anclaje (bonus)')

    ax.set_yticks(y)
    ax.set_yticklabels([nombres[k] for k in orden])
    ax.set_xlim(-0.6, total + 0.6)
    ax.set_xticks(range(0, total + 1, 2))
    ax.set_xlabel(f'Reconstrucciones perfectas (de {total} casos por imagen)')
    ax.set_title(f'Las imágenes astronómicas concentran {fallas_astro} de las {fallas} fallas con anclaje')
    ax.legend(loc='lower right')
    ax.set_ylim(-0.7, len(nombres) - 0.3)
    return fig

# ============================================================
# Tiempos por etapa en los mismos casos del benchmark
# ============================================================

def promedio_etapas_por_N(filas):

    # Para cada numero de parches N calculamos el tiempo medio de cada etapa
    N_valores = sorted(set(f[4] for f in filas))
    medias = np.zeros((len(N_valores), len(ETAPAS)))
    for a in range(len(N_valores)):
        sub = [f for f in filas if f[4] == N_valores[a]]
        for b in range(len(ETAPAS)):
            medias[a, b] = np.mean([f[6 + b] for f in sub])
    return N_valores, medias


def figura_tiempos(filas_con, filas_sin):

    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.5))
    modos = [['Con anclaje', filas_con], ['Sin anclaje', filas_sin]]

    for m in range(2):
        nombre_modo = modos[m][0]
        filas = modos[m][1]
        N_valores, medias = promedio_etapas_por_N(filas)
        x = np.arange(len(N_valores))

        # Barras apiladas: cada color es una etapa
        base = np.zeros(len(N_valores))
        for b in range(len(ETAPAS)):
            ax[m].bar(x, medias[:, b], bottom=base, color=ETAPAS[b][2], width=0.7, label=ETAPAS[b][1])
            base = base + medias[:, b]

        # Etapa que mas tiempo ocupa en promedio en este modo
        totales_etapa = []
        for b in range(len(ETAPAS)):
            totales_etapa.append(np.mean([f[6 + b] for f in filas]))
        mayor = int(np.argmax(totales_etapa))
        fraccion = totales_etapa[mayor] / np.mean([f[5] for f in filas])

        ax[m].set_xticks(x)
        ax[m].set_xticklabels([str(N) for N in N_valores])
        ax[m].set_xlabel('Número de parches N')
        ax[m].set_ylabel('Tiempo medio (s)')
        ax[m].set_title(f'{nombre_modo}, {ETAPAS[mayor][3]} es la etapa\n'
                        f'más larga ({100 * fraccion:.0f} % del tiempo total)')
        ax[m].margins(x=0.02)

    ax[0].legend(loc='upper left', fontsize=7, handlelength=1, labelspacing=0.3)
    plt.tight_layout()
    return fig


def guardar_tiempos(filas_con, filas_sin):

    # Guardamos el tiempo de cada etapa de cada caso, en ambos modos
    with open(os.path.join(CARPETA, 'tabla_tiempos.csv'), 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(['modo', 'imagen', 'd', 'N', 'total_s'] + [e[0] + '_s' for e in ETAPAS])
        modos = [['con anclaje', filas_con], ['sin anclaje', filas_sin]]
        for m in range(2):
            for fila in modos[m][1]:
                escritor.writerow([modos[m][0], fila[0], fila[1], fila[4]] + [round(v, 5) for v in fila[5:]])

    # Resumen por interleave y por modo
    for m in range(2):
        nombre_modo = ['Con anclaje', 'Sin anclaje'][m]
        filas = [filas_con, filas_sin][m]
        print(f'  {nombre_modo}: medio {np.mean([f[5] for f in filas]):.3f} s, maximo {max(f[5] for f in filas):.2f} s')
        for d in VALORES_D:
            sub = [f for f in filas if f[1] == d]
            print(f'    d = {d}: tiempo medio {np.mean([f[5] for f in sub]):.3f} s, '
                  f'perfectos {sum(1 for f in sub if f[2] == 1.0)} de {len(sub)}')



# ============================================================
# Ejemplos cualitativos
# ============================================================

def figura_ejemplos(casos):

    # Buscamos las imagenes por nombre dentro de la lista de casos
    por_nombre = {}
    for i in range(len(casos)):
        por_nombre[casos[i][0]] = casos[i]

    ejemplos = [['ihc', 5, 2], ['AbelCortado', 3, 1]]

    fig, ax = plt.subplots(2, 3, figsize=(6.4, 3.3))
    for fila in range(2):
        nombre = ejemplos[fila][0]
        d = ejemplos[fila][1]
        seed = ejemplos[fila][2]
        imagen = por_nombre[nombre][1]
        R = por_nombre[nombre][2]
        C = por_nombre[nombre][3]

        mosaico, gt = randomizador_y_gt(imagen, R, C, d, seed, carpeta=CARPETA_GT)
        a = gt['anclaje_1_indexed']
        salida = ensamblador(mosaico, R, C, ((a['rs'], a['cs']), (a['rt'], a['ct'])))
        A_pos, A_adj = evaluar(salida['P_hat'], gt['P_GT'])

        paneles = [mosaico, salida['imagen'], salida['interpolada']]
        titulos = [f'{nombre}, {R}x{C}, d = {d}', f'Reconstrucción (A_pos = {A_pos:.2f})', 'Franjas interpoladas']
        for col in range(3):
            ax[fila, col].imshow(paneles[col])
            ax[fila, col].set_title(titulos[col], fontsize=8)
            ax[fila, col].axis('off')

    plt.tight_layout()
    return fig

# ============================================================
# Robustez del estimador del interleave
# ============================================================

def robustez_estimador(casos):

    rng = np.random.default_rng(0)
    conteo = {'normal': [0, 0]}

    for i in range(len(casos)):
        imagen = casos[i][1]
        R = casos[i][2]
        C = casos[i][3]
        for d in VALORES_D:
            for seed in SEMILLAS:
                variantes = [['normal', imagen]]
                for j in range(len(variantes)):
                    mosaico, gt = randomizador_y_gt(variantes[j][1], R, C, d, seed, carpeta=CARPETA_GT)
                    d_est, diagnostico = estimar_interleave(mosaico, R, C)
                    conteo[variantes[j][0]][0] += int(d_est == d)
                    conteo[variantes[j][0]][1] += 1
    return conteo


# ============================================================
# Programa principal
# ============================================================

if __name__ == '__main__':

    os.makedirs(CARPETA, exist_ok=True)
    casos = cargar_casos()

    print('Generando casos...', flush=True)
    lista = generar_casos(casos)
    n_casos_por_d = len(lista) // len(VALORES_D)

    # Ablacion
    resultados = []
    for i in range(len(VARIANTES)):
        print('Variante', VARIANTES[i][0], flush=True)
        resultados.append(correr_variante(lista, VARIANTES[i][1], VARIANTES[i][2]))
    print('Sin anclaje', flush=True)
    filas_sin = correr_ensamblador(lista, usar_ancla=False)

    with open(os.path.join(CARPETA, 'tabla_ablacion.csv'), 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(['variante', 'perfectos', 'casos', 'A_pos_medio', 'A_adj_medio',
                           'perfectos_d0', 'perfectos_d1', 'perfectos_d3', 'perfectos_d5'])
        nombres = [v[0] for v in VARIANTES] + ['Final sin anclaje']
        todas = resultados + [filas_sin]
        for i in range(len(todas)):
            filas = todas[i]
            por_d = [sum(1 for x in filas if x[1] == d and x[2] == 1.0) for d in VALORES_D]
            fila = [nombres[i], sum(1 for x in filas if x[2] == 1.0), len(filas),
                    round(float(np.mean([x[2] for x in filas])), 4), round(float(np.mean([x[3] for x in filas])), 4)]
            escritor.writerow(fila + por_d)
            print(f'  {nombres[i]:24s} perfectos {fila[1]} de {fila[2]}, por d {por_d}, A_pos medio {fila[3]:.3f}')

    fig = figura_ablacion(resultados, n_casos_por_d)
    fig.savefig(os.path.join(CARPETA, 'fig_ablacion.png'))
    plt.close(fig)

    fig = figura_por_imagen(resultados[-1], filas_sin)
    fig.savefig(os.path.join(CARPETA, 'fig_por_imagen.png'))
    plt.close(fig)

    # Tiempos
    print('Midiendo tiempos con anclaje...', flush=True)
    filas_con = correr_ensamblador(lista, usar_ancla=True)
    guardar_tiempos(filas_con, filas_sin)
    fig = figura_tiempos(filas_con, filas_sin)
    fig.savefig(os.path.join(CARPETA, 'fig_tiempos.png'))
    plt.close(fig)


    # Ejemplos
    fig = figura_ejemplos(casos)
    fig.savefig(os.path.join(CARPETA, 'fig_ejemplos.png'))
    plt.close(fig)

    # Estimador
    print('Probando el estimador del interleave...', flush=True)
    conteo = robustez_estimador(casos)
    with open(os.path.join(CARPETA, 'tabla_estimador.csv'), 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(['conjunto', 'aciertos', 'casos'])
        for nombre in conteo:
            escritor.writerow([nombre, conteo[nombre][0], conteo[nombre][1]])
            print(f'  {nombre:18s} {conteo[nombre][0]} de {conteo[nombre][1]}')

    print('Figuras y tablas guardadas en', CARPETA)
