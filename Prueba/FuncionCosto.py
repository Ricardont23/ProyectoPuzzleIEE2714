import numpy as np
from skimage.color import rgb2lab


def calcular_matrices_compatibilidad(parches_rgb: list[np.ndarray], d: int, beta: float = 0.6, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:

    N = len(parches_rgb)

    # Etapa 1: Conversión a CIELAB (acepta uint8 [0, 255] o float [0, 1])
    parches_lab = [
        rgb2lab(p.astype(np.float64) / 255.0 if np.issubdtype(p.dtype, np.integer) else p.astype(np.float64))
        for p in parches_rgb
    ]

    # Etapa 2A: Matrices brutas D_LR y D_TB por extrapolación lineal
    D_LR = np.full((N, N), np.inf, dtype=np.float64)
    D_TB = np.full((N, N), np.inf, dtype=np.float64)
    paso = d + 1

    for i in range(N):
        Pi = parches_lab[i]
        R0_i, G_R_i = Pi[:, -1, :], Pi[:, -1, :] - Pi[:, -2, :]
        B0_i, G_B_i = Pi[-1, :, :], Pi[-1, :, :] - Pi[-2, :, :]

        pred_L_desde_i = R0_i + paso * G_R_i  # Predicción hacia borde izquierdo de j
        pred_T_desde_i = B0_i + paso * G_B_i  # Predicción hacia borde superior de j

        for j in range(N):
            if i == j:
                continue
            Pj = parches_lab[j]

            # Horizontal: i (izquierda) -> j (derecha)
            L0_j, G_L_j = Pj[:, 0, :], Pj[:, 0, :] - Pj[:, 1, :]
            pred_R_desde_j = L0_j + paso * G_L_j
            D_LR[i, j] = np.mean(
                np.abs(pred_L_desde_i - L0_j) + np.abs(pred_R_desde_j - R0_i)
            )

            # Vertical: i (arriba) -> j (abajo)
            T0_j, G_T_j = Pj[0, :, :], Pj[0, :, :] - Pj[1, :, :]
            pred_B_desde_j = T0_j + paso * G_T_j
            D_TB[i, j] = np.mean(
                np.abs(pred_T_desde_i - T0_j) + np.abs(pred_B_desde_j - B0_i)
            )

    def aplicar_ratio_y_best_buddies(D: np.ndarray) -> np.ndarray:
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

    C_LR_final = aplicar_ratio_y_best_buddies(D_LR)
    C_TB_final = aplicar_ratio_y_best_buddies(D_TB)
    return C_LR_final, C_TB_final