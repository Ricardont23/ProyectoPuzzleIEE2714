import numpy as np
import matplotlib.pyplot as plt
from skimage import color, data, io
import cv2


from GeneradorProblema import randomizador_y_gt
from EstimadorExtractor import estimar_interleave, extraer_parches
from EnsambadorBF import ensamblar_best_first, reconstruir_imagen
from FuncionCosto import calcular_matrices_compatibilidad

#Cargar Imagenes
imagen_entrada = cv2.imread("ImagenesPrueba/AbelCortado.png")   
imagen_entrada_rgb = cv2.cvtColor(imagen_entrada, cv2.COLOR_BGR2RGB)
astro, cafe, hubble, chemistry, retina = data.astronaut(), data.coffee(), data.hubble_deep_field(), data.immunohistochemistry(), data.retina()

#Parametros de ajuste
R, C = 7, 7 
d = 5
seed = 23

#Anclaje
r_s, c_s = 4, 7
r_t, c_t = 1, 2

parche_anclaje = (r_s-1)*C + c_s           #convención 1...R y 1...C


mosaico, gt = randomizador_y_gt(chemistry, R, C, d, seed)
d_est, diagnostico = estimar_interleave(mosaico, R, C)

print(f"Estimacion de interleave {d_est} | Interleave real: {d}")

parches = extraer_parches(mosaico, R, C, d_est)

costo_h, costo_v = calcular_matrices_compatibilidad(parches, d_est, beta=0.8)

#Según el gt, en la posición (r_t = 1, c_t = 1) va el parche n° (4)*5 + 2 = 22, que corresponde a el "primer bloque"
p_hat = ensamblar_best_first(R, C, parche_anclaje, r_t, c_t, costo_h, costo_v)
imagen = reconstruir_imagen(parches, p_hat, mosaico.shape, d_est)

print(gt['P_GT'])
print(p_hat)

fig, ax = plt.subplots(2, 2)

ax[0][0].imshow(chemistry)
ax[0][1].imshow(mosaico)
ax[1][0].imshow(p_hat)
ax[1][1].imshow(imagen)

plt.show()