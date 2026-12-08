import numpy as np

def ensamblar_best_first(R: int, C: int, k_anclaje: int, r_t: int, c_t: int, C_LR: np.ndarray, C_TB: np.ndarray) -> np.ndarray:


    #Traducción: indexación-1 (Recomendada por enunciado) -> indexación-0 (Para slicing)
    k_ancla_0 = k_anclaje - 1
    r_t0 = r_t - 1
    c_t0 = c_t - 1

    N = R * C
    grilla = np.full((R, C), -1, dtype=int)
    grilla[r_t0, c_t0] = k_ancla_0

    libres = set(range(N)) - {k_ancla_0}
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    frontera = {
        (r_t0 + dr, c_t0 + dc)
        for dr, dc in dirs
        if 0 <= r_t0 + dr < R and 0 <= c_t0 + dc < C
    }


    while libres:
        mejor_costo = np.inf
        mejor_asignacion = None


        for (r, c) in frontera:
            for k in libres:
                suma, n_vec = 0.0, 0
                if r - 1 >= 0 and grilla[r - 1, c] != -1:      # Si hay Vecino arriba
                    suma += C_TB[grilla[r - 1, c], k]
                    n_vec += 1
                if r + 1 < R and grilla[r + 1, c] != -1:       # Si hay Vecino abajo
                    suma += C_TB[k, grilla[r + 1, c]]
                    n_vec += 1
                if c - 1 >= 0 and grilla[r, c - 1] != -1:      # Si hay Vecino izquierda
                    suma += C_LR[grilla[r, c - 1], k]
                    n_vec += 1
                if c + 1 < C and grilla[r, c + 1] != -1:       # Si hay Vecino derecha
                    suma += C_LR[k, grilla[r, c + 1]]
                    n_vec += 1

                costo_prom = suma / n_vec
                if costo_prom < mejor_costo:
                    mejor_costo = costo_prom
                    mejor_asignacion = (r, c, k)

        r_best, c_best, k_best = mejor_asignacion
        grilla[r_best, c_best] = k_best
        libres.remove(k_best)
        frontera.remove((r_best, c_best))

        for dr, dc in dirs:
            nr, nc = r_best + dr, c_best + dc
            if 0 <= nr < R and 0 <= nc < C and grilla[nr, nc] == -1:
                frontera.add((nr, nc))

    return grilla + 1  # Volver a convención (indexacion-1) para P_hat



def reconstruir_imagen(parches: np.ndarray, P_hat: np.ndarray, mosaico_shape: tuple, d: int) -> np.ndarray:

 
    H, W = mosaico_shape[:2]
    R, C = P_hat.shape
    s_h = H // R
    s_w = W // C
    q = d // 2
    p_h = s_h - d
    p_w = s_w - d

    reconstruida = np.zeros((H, W, 3), dtype=parches.dtype)

    for r in range(R):
        for c in range(C):
            k_0idx = int(P_hat[r, c]) - 1
            fila = r * s_h + q
            columna = c * s_w + q
            reconstruida[fila:fila + p_h, columna:columna + p_w] = parches[k_0idx]

    return reconstruida