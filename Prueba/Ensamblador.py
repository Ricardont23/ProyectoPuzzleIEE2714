import time
import numpy as np

from EstimadorExtractor import estimar_interleave, extraer_parches
from FuncionCosto import calcular_matrices_compatibilidad
from EnsambadorBF import ensamblar_best_first, refinar_intercambios, ensamblar_sin_ancla, reconstruir_imagen
from Interpolador import interpolar_franjas


def preparar_imagen(imagen):

    # Aceptamos imagenes en escala de grises o con canal alfa y las dejamos como RGB de 8 bits
    imagen = np.asarray(imagen)
    if imagen.ndim == 2:
        imagen = np.stack([imagen, imagen, imagen], axis=2)
    imagen = imagen[:, :, :3]
    return np.ascontiguousarray(imagen).astype(np.uint8)


def ensamblador(mosaico, R, C, ancla=None, beta=0.9, refinar=True):

    # ancla = ((r_s, c_s), (r_t, c_t)) en base 1, igual que el enunciado.
    # Con ancla = None usamos el modo sin anclaje (bonus).
    if ancla is not None:
        r_s = ancla[0][0]
        c_s = ancla[0][1]
        r_t = ancla[1][0]
        c_t = ancla[1][1]

        # Identificador del parche ancla en la grilla de entrada
        k_ancla = (r_s - 1) * C + c_s

    mosaico = preparar_imagen(mosaico)

    tiempos = {}
    t_inicio = time.perf_counter()

    # 1. Estimamos el interleave y extraemos los parches
    t = time.perf_counter()
    d_est, diagnostico = estimar_interleave(mosaico, R, C)
    parches = extraer_parches(mosaico, R, C, d_est)
    tiempos['interleave_y_extraccion'] = time.perf_counter() - t

    # 2. Calculamos las matrices de compatibilidad
    t = time.perf_counter()
    costo_h, costo_v, D_LR, D_TB = calcular_matrices_compatibilidad(parches, d_est, beta=beta)
    tiempos['costos'] = time.perf_counter() - t

    # 3. Ensamblamos desde el anclaje, o desde todas las semillas si no hay anclaje
    t = time.perf_counter()
    if ancla is not None:
        P_hat = ensamblar_best_first(R, C, k_ancla, r_t, c_t, costo_h, costo_v)
    else:
        P_hat = ensamblar_sin_ancla(R, C, costo_h, costo_v, D_LR, D_TB, refinar=refinar)
    tiempos['ensamblaje'] = time.perf_counter() - t

    # 4. Refinamos intercambiando pares de parches mientras baje el costo total
    #    (en el modo sin anclaje el refinamiento ya va incluido en el paso 3)
    t = time.perf_counter()
    if refinar and ancla is not None:
        P_hat = refinar_intercambios(P_hat, r_t, c_t, D_LR, D_TB)
    tiempos['refinamiento'] = time.perf_counter() - t

    # 5. Armamos la imagen de salida y la version interpolada
    t = time.perf_counter()
    reconstruida = reconstruir_imagen(parches, P_hat, mosaico.shape, d_est)
    interpolada = interpolar_franjas(reconstruida, R, C, d_est)
    tiempos['reconstruccion_e_interpolacion'] = time.perf_counter() - t

    tiempos['total'] = time.perf_counter() - t_inicio

    return {
        'imagen': reconstruida,
        'interpolada': interpolada,
        'P_hat': P_hat,
        'd_est': d_est,
        'tiempos': tiempos,
        'diagnostico_interleave': diagnostico,
        'modo': 'con anclaje' if ancla is not None else 'sin anclaje',
    }
