import os
import sys
import json

import numpy as np
import matplotlib.pyplot as plt
from skimage import io

from Ensamblador import ensamblador, preparar_imagen
from Interpolador import visualizar_reconstruccion


# Uso con anclaje: python main.py mosaico.png R C rs cs rt ct
# Uso sin anclaje (bonus): python main.py mosaico.png R C
# El anclaje va en base 1: el parche en la posicion (rs, cs) del mosaico va en la posicion (rt, ct).


if len(sys.argv) not in (4, 8):
    print("Uso con anclaje: python main.py mosaico.png R C rs cs rt ct")
    print("Uso sin anclaje: python main.py mosaico.png R C")
    sys.exit(1)

ruta = sys.argv[1]
R = int(sys.argv[2])
C = int(sys.argv[3])

mosaico = io.imread(ruta)

if len(sys.argv) == 8:
    r_s = int(sys.argv[4])
    c_s = int(sys.argv[5])
    r_t = int(sys.argv[6])
    c_t = int(sys.argv[7])
    ancla = ((r_s, c_s), (r_t, c_t))
else:
    ancla = None

resultado = ensamblador(mosaico, R, C, ancla)

print("Modo:", resultado['modo'])
print("Interleave estimado:", resultado['d_est'])
print("Diagnostico [d=1, d=3, d=5]:", resultado['diagnostico_interleave'])
print("P_hat:")
print(resultado['P_hat'])
for etapa in resultado['tiempos']:
    print(f"Tiempo {etapa}: {resultado['tiempos'][etapa] * 1000:.1f} ms")

# Guardamos las salidas en resultados/
os.makedirs("resultados", exist_ok=True)
nombre = os.path.splitext(os.path.basename(ruta))[0]

io.imsave(os.path.join("resultados", f"{nombre}_reconstruida.png"), resultado['imagen'], check_contrast=False)
io.imsave(os.path.join("resultados", f"{nombre}_interpolada.png"), resultado['interpolada'], check_contrast=False)

salida = {
    "R": R,
    "C": C,
    "modo": resultado['modo'],
    "anclaje_1_indexed": None if ancla is None else {"rs": r_s, "cs": c_s, "rt": r_t, "ct": c_t},
    "d_est": resultado['d_est'],
    "diagnostico_interleave": resultado['diagnostico_interleave'],
    "tiempos_s": resultado['tiempos'],
    "P_hat": np.array(resultado['P_hat']).tolist(),
}
with open(os.path.join("resultados", f"{nombre}_salida.json"), "w", encoding="utf-8") as f:
    json.dump(salida, f, indent=4)

fig = visualizar_reconstruccion(preparar_imagen(mosaico), resultado['imagen'], resultado['interpolada'],
                                titulo=f"{nombre}: {R}x{C}, d estimado = {resultado['d_est']}",
                                ruta=os.path.join("resultados", f"{nombre}_visualizacion.png"))

print("Salidas guardadas en resultados/ con el prefijo", nombre)
plt.show()
