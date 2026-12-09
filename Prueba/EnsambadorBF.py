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



def costo_total(grilla, D_LR, D_TB):

    # Sumamos el costo de todas las uniones horizontales y verticales de la grilla (indices base 0)
    R = grilla.shape[0]
    C = grilla.shape[1]

    total = 0.0
    for r in range(R):
        for c in range(C - 1):
            total += D_LR[grilla[r, c], grilla[r, c + 1]]
    for r in range(R - 1):
        for c in range(C):
            total += D_TB[grilla[r, c], grilla[r + 1, c]]

    return total


def costo_local(grilla, r, c, D_LR, D_TB):

    # Costo de las uniones de la celda (r, c) con sus vecinos
    R = grilla.shape[0]
    C = grilla.shape[1]
    k = grilla[r, c]

    suma = 0.0
    if r - 1 >= 0:
        suma += D_TB[grilla[r - 1, c], k]
    if r + 1 < R:
        suma += D_TB[k, grilla[r + 1, c]]
    if c - 1 >= 0:
        suma += D_LR[grilla[r, c - 1], k]
    if c + 1 < C:
        suma += D_LR[k, grilla[r, c + 1]]

    return suma


def refinar_intercambios(P_hat: np.ndarray, r_t: int, c_t: int, D_LR: np.ndarray, D_TB: np.ndarray,
                         max_iter: int = 20) -> np.ndarray:

    # Probamos intercambiar cada par de parches (salvo el ancla) y aceptamos el cambio si baja el costo total.
    # Usamos los costos brutos D porque son comparables entre uniones distintas.
    grilla = P_hat.copy() - 1
    R = grilla.shape[0]
    C = grilla.shape[1]

    # Reemplazamos los infinitos de la diagonal por un valor grande para poder sumar
    D_LR = np.where(np.isfinite(D_LR), D_LR, 1e6)
    D_TB = np.where(np.isfinite(D_TB), D_TB, 1e6)

    # Lista de celdas que se pueden mover (el ancla queda fija en (r_t, c_t), base 1).
    # Si r_t es None no hay ancla y todas las celdas se pueden mover.
    celdas = []
    for r in range(R):
        for c in range(C):
            if r_t is None or (r, c) != (r_t - 1, c_t - 1):
                celdas.append((r, c))

    for iteracion in range(max_iter):

        mejoro = False

        for a in range(len(celdas)):
            for b in range(a + 1, len(celdas)):

                r1, c1 = celdas[a]
                r2, c2 = celdas[b]

                # Si las celdas son vecinas comparten una union, asi que usamos el costo total
                vecinas = abs(r1 - r2) + abs(c1 - c2) == 1

                if vecinas:
                    antes = costo_total(grilla, D_LR, D_TB)
                else:
                    antes = costo_local(grilla, r1, c1, D_LR, D_TB) + costo_local(grilla, r2, c2, D_LR, D_TB)

                grilla[r1, c1], grilla[r2, c2] = grilla[r2, c2], grilla[r1, c1]

                if vecinas:
                    despues = costo_total(grilla, D_LR, D_TB)
                else:
                    despues = costo_local(grilla, r1, c1, D_LR, D_TB) + costo_local(grilla, r2, c2, D_LR, D_TB)

                if despues < antes - 1e-9:
                    mejoro = True
                else:
                    # Deshacemos el intercambio
                    grilla[r1, c1], grilla[r2, c2] = grilla[r2, c2], grilla[r1, c1]

        if not mejoro:
            break

    return grilla + 1



def crecer_desde_semilla(k_semilla: int, R: int, C: int, C_LR: np.ndarray, C_TB: np.ndarray) -> np.ndarray:

    # Modo sin ancla: no sabemos donde va ningun parche, asi que ponemos la semilla al centro de un lienzo
    # de (2R-1) x (2C-1). Asi la imagen puede crecer hacia cualquier lado, pero la caja ocupada nunca
    # puede superar R x C. Al final recortamos esa caja y obtenemos la grilla (indices base 0).
    H = 2 * R - 1
    W = 2 * C - 1
    lienzo = np.full((H, W), -1, dtype=int)

    fila_min = R - 1
    fila_max = R - 1
    col_min = C - 1
    col_max = C - 1
    lienzo[R - 1, C - 1] = k_semilla

    libres = np.ones(R * C, dtype=bool)
    libres[k_semilla] = False

    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    frontera = set()
    for dr, dc in dirs:
        frontera.add((R - 1 + dr, C - 1 + dc))

    for paso in range(R * C - 1):

        ids_libres = np.flatnonzero(libres)
        mejor_costo = np.inf
        mejor_asignacion = None

        for (r, c) in frontera:

            # Descartamos las celdas que harian que la caja ocupada sea mas grande que R x C
            if max(fila_max, r) - min(fila_min, r) >= R:
                continue
            if max(col_max, c) - min(col_min, c) >= C:
                continue

            # Costo promedio de cada parche libre en esta celda (todos los parches a la vez)
            suma = np.zeros(len(ids_libres))
            n_vec = 0
            if r - 1 >= 0 and lienzo[r - 1, c] != -1:      # Vecino arriba
                suma += C_TB[lienzo[r - 1, c], ids_libres]
                n_vec += 1
            if r + 1 < H and lienzo[r + 1, c] != -1:       # Vecino abajo
                suma += C_TB[ids_libres, lienzo[r + 1, c]]
                n_vec += 1
            if c - 1 >= 0 and lienzo[r, c - 1] != -1:      # Vecino izquierda
                suma += C_LR[lienzo[r, c - 1], ids_libres]
                n_vec += 1
            if c + 1 < W and lienzo[r, c + 1] != -1:       # Vecino derecha
                suma += C_LR[ids_libres, lienzo[r, c + 1]]
                n_vec += 1

            costo_prom = suma / n_vec
            i = int(np.argmin(costo_prom))
            if costo_prom[i] < mejor_costo:
                mejor_costo = costo_prom[i]
                mejor_asignacion = (r, c, int(ids_libres[i]))

        r_best, c_best, k_best = mejor_asignacion
        lienzo[r_best, c_best] = k_best
        libres[k_best] = False
        frontera.discard((r_best, c_best))

        # Actualizamos la caja ocupada
        fila_min = min(fila_min, r_best)
        fila_max = max(fila_max, r_best)
        col_min = min(col_min, c_best)
        col_max = max(col_max, c_best)

        for dr, dc in dirs:
            nr, nc = r_best + dr, c_best + dc
            if 0 <= nr < H and 0 <= nc < W and lienzo[nr, nc] == -1:
                frontera.add((nr, nc))

    return lienzo[fila_min:fila_min + R, col_min:col_min + C].copy()


def mejor_corrimiento(grilla: np.ndarray, D_LR: np.ndarray, D_TB: np.ndarray):

    # Probamos todos los corrimientos ciclicos de filas y columnas y nos quedamos con el de menor costo.
    # Esto corrige el caso en que la imagen quedo bien armada pero "partida" en el lugar equivocado
    # (por ejemplo, la ultima columna verdadera quedo a la izquierda de la primera).
    R = grilla.shape[0]
    C = grilla.shape[1]

    mejor = grilla
    mejor_costo = costo_total(grilla, D_LR, D_TB)

    for dr in range(R):
        for dc in range(C):
            candidata = np.roll(grilla, (dr, dc), axis=(0, 1))
            costo = costo_total(candidata, D_LR, D_TB)
            if costo < mejor_costo - 1e-9:
                mejor_costo = costo
                mejor = candidata

    return mejor, mejor_costo


def ensamblar_sin_ancla(R: int, C: int, C_LR: np.ndarray, C_TB: np.ndarray, D_LR: np.ndarray, D_TB: np.ndarray,
                        n_refinar: int = 3, refinar: bool = True) -> np.ndarray:

    # Bonus: ensamblado sin anclaje. Crecemos una solucion desde cada parche como semilla, corregimos el
    # corrimiento ciclico y elegimos la de menor costo total. Solo refinamos las n_refinar mejores candidatas.
    #
    # Para elegir el corrimiento y la candidata usamos los costos normalizados (ratio test y best buddies) y no
    # los brutos. Con los brutos, una union correcta pero de alto contraste (por ejemplo el borde de un objeto)
    # cuesta mas que juntar dos bordes negros, y el corrimiento terminaba cortando la imagen en el lugar equivocado.
    # El refinamiento por intercambios sigue usando los costos brutos, igual que en el modo con anclaje.
    C_LR_finito = np.where(np.isfinite(C_LR), C_LR, 1e6)
    C_TB_finito = np.where(np.isfinite(C_TB), C_TB, 1e6)

    candidatas = []
    for k in range(R * C):
        grilla = crecer_desde_semilla(k, R, C, C_LR, C_TB)
        grilla, costo = mejor_corrimiento(grilla, C_LR_finito, C_TB_finito)
        candidatas.append([costo, k, grilla])

    # Ordenamos las candidatas de menor a mayor costo
    candidatas.sort(key=lambda x: x[0])

    if not refinar:
        return candidatas[0][2] + 1

    mejor_grilla = None
    mejor_costo = np.inf
    for i in range(min(n_refinar, len(candidatas))):
        grilla = candidatas[i][2]

        # Refinamos sin celdas fijas y volvemos a revisar el corrimiento
        grilla = refinar_intercambios(grilla + 1, None, None, D_LR, D_TB) - 1
        grilla, costo = mejor_corrimiento(grilla, C_LR_finito, C_TB_finito)

        if costo < mejor_costo:
            mejor_costo = costo
            mejor_grilla = grilla

    return mejor_grilla + 1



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