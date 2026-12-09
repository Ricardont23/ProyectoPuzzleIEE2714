import os
import sys
import json

import numpy as np
from skimage import io


def randomizador_y_gt(imagen: np.ndarray, R: int, C: int, d: int, seed: int, carpeta: str = "GT JSON"):

    if imagen.ndim != 3 or imagen.shape[2] != 3 or imagen.dtype != np.uint8:
        raise ValueError("La imagen debe ser RGB de 3 canales y 8 bits (uint8).")
    
    if not (4 <= R <= 9 and 4 <= C <= 9):
        raise ValueError(f"R y C deben estar entre 4 y 9 (recibido: {R}x{C}).")
    
    if d not in {0, 1, 3, 5}:
        raise ValueError(f"El interleave d debe pertenecer a {{0, 1, 3, 5}} (recibido: {d}).")

    H_0, W_0 = imagen.shape[:2]

    s_h = H_0 // R
    s_w = W_0 // C 

    p_h = s_h - d  
    p_w = s_w - d

    if not (64 <= p_h <= 512 and 64 <= p_w <= 512):
            raise ValueError(f'Configuración rechazada: parches de {p_h} x {p_w} px fuera de [64, 512].')

    H = R * s_h
    W = C * s_w
    inicio_y = (H_0 - H) // 2
    inicio_x = (W_0 - W) // 2
    img_crop = imagen[inicio_y : inicio_y + H, inicio_x : inicio_x + W]


    q = d // 2

    parches_originales = []
    for r_t in range(R):
        for c_t in range(C):

            y_celda = r_t * s_h
            x_celda = c_t * s_w

            y_parche = y_celda + q
            x_parche = x_celda + q

            parche = img_crop[y_parche : y_parche + p_h, x_parche : x_parche + p_w].copy()
            parches_originales.append(parche)

    N = R * C
    rng = np.random.default_rng(seed)

    perm = rng.permutation(N)

    mosaico = np.zeros((H, W, 3), dtype=np.uint8)

    P_GT = np.zeros((R, C), dtype=int)

    for idx_s in range(N):

        r_s = idx_s // C
        c_s = idx_s % C

        idx_t = int(perm[idx_s])
        r_t = idx_t // C
        c_t = idx_t % C

        y_celda = r_s * s_h
        x_celda = c_s * s_w
        mosaico[y_celda + q : y_celda + q + p_h, x_celda + q : x_celda + q + p_w] = parches_originales[idx_t]

        k_id = idx_s + 1

        P_GT[r_t, c_t] = k_id


    idx_ancla_s = int(rng.integers(0, N))
    idx_ancla_t = int(perm[idx_ancla_s])

    rs_ancla, cs_ancla = (idx_ancla_s // C) + 1, (idx_ancla_s % C) + 1
    rt_ancla, ct_ancla = (idx_ancla_t // C) + 1, (idx_ancla_t % C) + 1

    ground_truth_data = {
        "R": R,
        "C": C,
        "d_real": d,
        "semilla": seed,
        "p_h": p_h,
        "p_w": p_w,
        "anclaje_1_indexed": {
            "rs": rs_ancla, "cs": cs_ancla,
            "rt": rt_ancla, "ct": ct_ancla
        },
        "P_GT": P_GT.tolist()
    }

    # Guardamos el ground truth con un nombre distinto para cada caso
    os.makedirs(carpeta, exist_ok=True)
    nombre_archivo = os.path.join(carpeta, f"datos_R{R}_C{C}_d{d}_seed{seed}.json")

    with open(nombre_archivo, "w", encoding="utf-8") as f:
        json.dump(ground_truth_data, f, indent=4)

    return mosaico, ground_truth_data


if __name__ == "__main__":

    # Uso: python GeneradorProblema.py imagen.png R C d seed
    # Guarda el mosaico y el anclaje en casos/ (lo que ve el ensamblador) y el ground truth en GT JSON/
    if len(sys.argv) != 6:
        print("Uso: python GeneradorProblema.py imagen.png R C d seed")
        sys.exit(1)

    ruta = sys.argv[1]
    R = int(sys.argv[2])
    C = int(sys.argv[3])
    d = int(sys.argv[4])
    seed = int(sys.argv[5])

    # Leemos la imagen y nos quedamos con los tres canales RGB
    imagen = io.imread(ruta)
    if imagen.ndim == 2:
        imagen = np.stack([imagen, imagen, imagen], axis=2)
    imagen = np.ascontiguousarray(imagen[:, :, :3]).astype(np.uint8)

    mosaico, gt = randomizador_y_gt(imagen, R, C, d, seed)

    os.makedirs("casos", exist_ok=True)
    nombre = f"R{R}_C{C}_d{d}_seed{seed}"
    io.imsave(os.path.join("casos", f"mosaico_{nombre}.png"), mosaico, check_contrast=False)

    # El anclaje se guarda aparte porque es lo unico de la solucion que puede recibir el ensamblador
    ancla = gt["anclaje_1_indexed"]
    with open(os.path.join("casos", f"ancla_{nombre}.json"), "w", encoding="utf-8") as f:
        json.dump(ancla, f, indent=4)

    print("Mosaico:", os.path.join("casos", f"mosaico_{nombre}.png"))
    print("Anclaje (rs, cs) -> (rt, ct):", (ancla["rs"], ancla["cs"]), "->", (ancla["rt"], ancla["ct"]))
    print("Ground truth:", os.path.join("GT JSON", f"datos_{nombre}.json"))


