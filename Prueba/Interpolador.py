import sys

import numpy as np
import matplotlib.pyplot as plt
from skimage import io

from EstimadorExtractor import mascara_separacion


def vecinos_validos(mascara):

    # Para cada posicion buscamos el indice valido mas cercano hacia atras y hacia adelante.
    # Las posiciones validas son las que NO pertenecen a una franja (mascara == False).
    n = len(mascara)

    anterior = np.full(n, -1, dtype=int)
    siguiente = np.full(n, -1, dtype=int)

    # Recorremos de izquierda a derecha guardando el ultimo indice valido visto
    ultimo = -1
    for i in range(n):
        if not mascara[i]:
            ultimo = i
        anterior[i] = ultimo

    # Recorremos de derecha a izquierda guardando el ultimo indice valido visto
    ultimo = -1
    for i in range(n - 1, -1, -1):
        if not mascara[i]:
            ultimo = i
        siguiente[i] = ultimo

    return anterior, siguiente


def interpolar_eje(imagen, mascara, eje):

    # Rellenamos las franjas de un solo eje con interpolacion lineal entre los bordes validos.
    # eje = 1 rellena las franjas verticales (columnas) y eje = 0 las horizontales (filas).
    # Escribimos directamente sobre la imagen: solo leemos posiciones validas, que nunca se modifican,
    # asi que no necesitamos una copia (importante con imagenes grandes).
    salida = imagen

    anterior, siguiente = vecinos_validos(mascara)

    for i in range(len(mascara)):

        # Solo modificamos las posiciones que pertenecen a una franja
        if not mascara[i]:
            continue

        a = anterior[i]
        b = siguiente[i]

        # Franja interna: interpolamos linealmente entre los dos bordes
        if a >= 0 and b >= 0:
            t = (i - a) / (b - a)
            if eje == 1:
                salida[:, i] = (1 - t) * imagen[:, a] + t * imagen[:, b]
            else:
                salida[i, :] = (1 - t) * imagen[a, :] + t * imagen[b, :]

        # Borde externo superior o izquierdo: extendemos el primer valor valido
        elif b >= 0:
            if eje == 1:
                salida[:, i] = imagen[:, b]
            else:
                salida[i, :] = imagen[b, :]

        # Borde externo inferior o derecho: extendemos el ultimo valor valido
        elif a >= 0:
            if eje == 1:
                salida[:, i] = imagen[:, a]
            else:
                salida[i, :] = imagen[a, :]

    return salida


def interpolar_franjas(imagen, R, C, d):

    # Sin interleave no hay franjas que rellenar
    if d == 0:
        return imagen.copy()

    H = imagen.shape[0]
    W = imagen.shape[1]

    s_h = H // R
    s_w = W // C

    # Trabajamos en flotante para no perder precision al interpolar
    salida = imagen.astype(np.float32)

    # Mascaras de las franjas en filas y columnas (True = pixel de separacion)
    masc_f = mascara_separacion(s_h, R, d)
    masc_c = mascara_separacion(s_w, C, d)

    # Zona de la grilla (por si la imagen tiene pixeles sobrantes fuera de R*s_h x C*s_w).
    # Es una vista de salida, asi que lo que escribimos en grilla queda en salida.
    grilla = salida[:R * s_h, :C * s_w]

    # Paso 1: rellenamos las franjas verticales de forma lineal en x
    interpolar_eje(grilla, masc_c, eje=1)

    # Paso 2: rellenamos las franjas horizontales de forma lineal en y.
    # Como en el paso 1 ya rellenamos las columnas, en los cruces queda una interpolacion bilineal.
    interpolar_eje(grilla, masc_f, eje=0)

    # Volvemos a 8 bits con redondeo (en el mismo arreglo para no duplicar memoria)
    np.rint(salida, out=salida)
    np.clip(salida, 0, 255, out=salida)
    return salida.astype(np.uint8)


def visualizar_reconstruccion(mosaico, reconstruida, interpolada, titulo=None, ruta=None):

    # Mostramos lado a lado el mosaico, la reconstruccion y la version interpolada
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].imshow(mosaico)
    ax[0].set_title('Mosaico de entrada')

    ax[1].imshow(reconstruida)
    ax[1].set_title('Reconstrucción')

    ax[2].imshow(interpolada)
    ax[2].set_title('Reconstrucción con franjas interpoladas')

    for i in range(3):
        ax[i].axis('off')

    if titulo is not None:
        fig.suptitle(titulo)

    plt.tight_layout()

    if ruta is not None:
        plt.savefig(ruta, dpi=200, bbox_inches='tight')

    return fig


if __name__ == "__main__":

    # Uso: python Interpolador.py reconstruida.png R C d salida.png
    if len(sys.argv) != 6:
        print("Uso: python Interpolador.py reconstruida.png R C d salida.png")
        sys.exit(1)

    imagen = io.imread(sys.argv[1])[:, :, :3]
    R = int(sys.argv[2])
    C = int(sys.argv[3])
    d = int(sys.argv[4])

    interpolada = interpolar_franjas(imagen, R, C, d)
    io.imsave(sys.argv[5], interpolada, check_contrast=False)
    print("Imagen interpolada guardada en", sys.argv[5])
