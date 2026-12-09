import numpy as np
from skimage.color import rgb2lab
from scipy.ndimage import gaussian_filter1d


def bordes_lab(parches):

    # Convertimos a CIELAB solo las dos filas o columnas de cada borde, que son las unicas que usa el costo.
    # Cada borde queda con forma (N, 2, largo, 3): el indice 0 es el pixel del borde y el 1 el siguiente hacia adentro.
    parches = np.asarray(parches)

    derecha = parches[:, :, [-1, -2], :].transpose(0, 2, 1, 3)
    izquierda = parches[:, :, [0, 1], :].transpose(0, 2, 1, 3)
    abajo = parches[:, [-1, -2], :, :]
    arriba = parches[:, [0, 1], :, :]

    bordes = []
    for borde in [derecha, izquierda, abajo, arriba]:
        bordes.append(rgb2lab(borde.astype(np.float64) / 255.0))

    return bordes[0], bordes[1], bordes[2], bordes[3]


def aplicar_ratio_y_best_buddies(D: np.ndarray, beta: float, eps: float = 1e-6) -> np.ndarray:

    N = D.shape[0]

    # Etapa 2B: Ratio Test por fila y por columna
    R_fila = np.full_like(D, np.inf)
    R_col = np.full_like(D, np.inf)

    for i in range(N):
        idx_orden = np.argsort(D[i])
        b0, b1 = idx_orden[0], idx_orden[1]
        mejor, segundo = D[i, b0], D[i, b1]
        for j in range(N):
            if i == j:
                continue
            denom = segundo if j == b0 else mejor
            R_fila[i, j] = (D[i, j] + eps) / (denom + eps)

    for j in range(N):
        idx_orden = np.argsort(D[:, j])
        b0, b1 = idx_orden[0], idx_orden[1]
        mejor, segundo = D[b0, j], D[b1, j]
        for i in range(N):
            if i == j:
                continue
            denom = segundo if i == b0 else mejor
            R_col[i, j] = (D[i, j] + eps) / (denom + eps)

    C_final = 0.5 * (R_fila + R_col)

    # Etapa 2C: Detección de Best-Buddies mutuos sobre D y bonificación beta
    mejor_por_fila = np.argmin(D, axis=1)  # Para cada i, su mejor vecino j (der/abajo)
    mejor_por_col = np.argmin(D, axis=0)   # Para cada j, su mejor vecino i (izq/arriba)

    for i in range(N):
        j = mejor_por_fila[i]
        if mejor_por_col[j] == i and i != j:
            C_final[i, j] *= beta

    return C_final


def calcular_matrices_compatibilidad(parches_rgb, d: int, beta: float = 0.9, p: float = 0.5,
                                     sigma: float = 1.0, extrapolar_al_centro: bool = True,
                                     termino_directo: bool = True, eps: float = 1e-6):

    # Los valores por defecto son la configuracion del ensamblador. Los demas valores de p, sigma,
    # extrapolar_al_centro y termino_directo solo se usan en Experimentos.py para comparar variantes.
    N = len(parches_rgb)

    # Etapa 1: bordes de cada parche en CIELAB
    derecha, izquierda, abajo, arriba = bordes_lab(parches_rgb)

    # Distancia de extrapolacion: hasta el centro de la franja (h) o hasta el borde del vecino (d + 1)
    h = (d + 1) / 2
    paso = d + 1

    def valor_y_gradiente(borde):
        valor = borde[:, 0]
        gradiente = borde[:, 0] - borde[:, 1]
        # Suavizamos a lo largo del borde para que el ruido no domine la extrapolacion
        if sigma > 0:
            valor = gaussian_filter1d(valor, sigma, axis=1)
            gradiente = gaussian_filter1d(gradiente, sigma, axis=1)
        return valor, gradiente

    def disimilitud(lado_i, lado_j):
        # lado_i es el borde derecho (o inferior) del parche i y lado_j el izquierdo (o superior) del parche j
        valor_i, grad_i = valor_y_gradiente(lado_i)
        valor_j, grad_j = valor_y_gradiente(lado_j)

        D = np.full((N, N), np.inf, dtype=np.float64)
        for i in range(N):
            # Comparamos el parche i con todos los parches j a la vez
            if extrapolar_al_centro:
                # Extrapolamos ambos bordes hasta el centro de la franja y comparamos las predicciones
                error = np.abs((valor_i[i] + h * grad_i[i]) - (valor_j + h * grad_j)) ** p
            else:
                # Extrapolamos cada borde hasta el borde del otro parche (en ambos sentidos)
                error = np.abs(valor_i[i] + paso * grad_i[i] - valor_j) ** p
                error = error + np.abs(valor_j + paso * grad_j - valor_i[i]) ** p
            if termino_directo:
                # Sumamos la diferencia directa entre los dos bordes
                error = error + np.abs(valor_i[i] - valor_j) ** p
            D[i] = np.mean(error, axis=(1, 2))
            D[i, i] = np.inf
        return D

    # Etapa 2A: matrices brutas D_LR (i a la izquierda de j) y D_TB (i arriba de j)
    D_LR = disimilitud(derecha, izquierda)
    D_TB = disimilitud(abajo, arriba)

    # Etapas 2B y 2C: ratio test y best buddies
    C_LR_final = aplicar_ratio_y_best_buddies(D_LR, beta, eps)
    C_TB_final = aplicar_ratio_y_best_buddies(D_TB, beta, eps)

    # Devolvemos los costos normalizados (para ensamblar) y los brutos (para refinar)
    return C_LR_final, C_TB_final, D_LR, D_TB
