import numpy as np

def mascara_separacion(s: int, n: int, d: int):

    k = np.arange(n * s) % s
    if d == 0:
        return np.zeros(n * s, dtype=bool)
    q = d // 2
    return (k < q) | (k >= s - q -1)



def estimar_interleave(mosaico, R, C):

    H = mosaico.shape[0]
    W = mosaico.shape[1]

    s_h = H // R
    s_w = W // C
    
    # Identificamos los pixeles que no son negros
    no_nulo = mosaico[:R * s_h, :C * s_w].max(axis=2) > 0
    # Contamos los pixeles no nulos por fila y columna
    por_fila = no_nulo.sum(axis=1)
    por_columna = no_nulo.sum(axis=0)

    diagnostico = []

    # Mascara inicial para d = 0
    previa_f = mascara_separacion(s_h, R, 0)
    previa_c = mascara_separacion(s_w, C, 0)

    # Evaluamos los posibles valores de interleave
    for d in [1, 3, 5]:

        masc_f = mascara_separacion(s_h, R, d)
        masc_c = mascara_separacion(s_w, C, d)

        nuevas_f = masc_f & ~previa_f
        nuevas_c = masc_c & ~previa_c

        # Contamos los pixeles no nulos en las nuevas posiciones
        conteo = int(por_fila[nuevas_f].sum() + por_columna[nuevas_c].sum())
        diagnostico.append(conteo)

        previa_f = masc_f
        previa_c = masc_c
    # Estimamos el interleave
    candidatos = [1, 3, 5]
    d_est = 0
    for i in range(len(candidatos)):
        if diagnostico[i] > 0:
            break
        d_est = candidatos[i]

    return d_est, diagnostico


def extraer_parches(mosaico, R, C, d):

    H = mosaico.shape[0]
    W = mosaico.shape[1]

    s_h = H // R
    s_w = W // C

    # Calculamos los pixeles negros antes del parche y el tamaño util
    q = d // 2
    p_h = s_h - d
    p_w = s_w - d

    # Creamos el arreglo donde guardamos los parches
    parches = np.empty((R * C, p_h, p_w, 3), dtype=mosaico.dtype)

    # Recorremos la grilla de izquierda a derecha y de arriba hacia abajo
    for r in range(R):
        for c in range(C):

            # Indice del parche en el orden de la grilla
            m = r * C + c

            # Esquina superior izquierda del parche util
            fila = r * s_h + q
            columna = c * s_w + q

            parches[m] = mosaico[fila:fila + p_h, columna:columna + p_w]

    return parches


