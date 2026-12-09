# ProyectoPuzzleIEE2714

Reconstrucción automática de mosaicos de parches permutados y separados por franjas negras de ancho desconocido
(Proyecto IEE2714 - Fundamentos de Procesamiento de Imágenes).

El ensamblador recibe solo la imagen mosaico, el número de filas `R`, el número de columnas `C` y un anclaje
`(rs, cs) -> (rt, ct)`. Con eso estima el interleave `d`, ordena los parches y entrega la imagen reconstruida,
la matriz de orden `P_hat`, el interleave estimado, los tiempos de cada etapa y el diagnóstico del estimador.
No usa machine learning ni requiere ajustar parámetros por imagen. También tiene un modo sin anclaje (bonus), que recibe
solo la imagen, `R` y `C`.

## Instalación

Se necesita Python 3.10 o superior. Y la instalación de las siguientes librerias para la correcta reproducción de los experimentos:

```bash 
pip install "numpy>=1.24"
```
```bash
pip install "scipy>=1.10"
```
```bash
pip install "scikit-image>=0.21"
```
```bash
pip install "matplotlib>=3.7"
```
```bash
pip install "scikit-learn>=1.2"
```
Todos los comandos de este README se ejecutan dentro de la carpeta `Prueba/`.

## Estructura

| Archivo | Contenido |
| --- | --- |
| `Prueba/main.py` | Punto de entrada por línea de comandos del ensamblador |
| `Prueba/Ensamblador.py` | Función `ensamblador(mosaico, R, C, ancla)`, que une todas las etapas |
| `Prueba/GeneradorProblema.py` | Randomizador de parches y *ground truth* |
| `Prueba/EstimadorExtractor.py` | Estimación del interleave y extracción de parches |
| `Prueba/FuncionCosto.py` | Costo de compatibilidad entre parches |
| `Prueba/EnsambadorBF.py` | Ensamblado *best-first* desde el anclaje, modo sin anclaje, refinamiento por intercambios y reconstrucción |
| `Prueba/Interpolador.py` | Interpolación de las franjas y visualización |
| `Prueba/Evaluacion.py` | Métricas `A_pos` y `A_adj` con el *ground truth* |
| `Prueba/TestInterpolador.py` | Pruebas del interpolador, del estimador y del flujo completo |
| `Prueba/TestSinAncla.py` | Prueba del modo sin anclaje |
| `Prueba/TestGenerador.py` | Pruebas del randomizador (semilla, rechazo, geometría, anclaje) y de las métricas |
| `Prueba/Experimentos.py` | Figuras y tablas del informe (ablación, resultados por imagen, tiempos, ejemplos, estimador) |
| `Prueba/Benchmark.py` | Experimentos con varias imágenes, interleaves y semillas |
| `Prueba/ImagenesPrueba/` | Imágenes propias de prueba |
| `Codigo oficial.ipynb` | Notebook con todo el código, explicaciones y resultados |

## Convención de índices

Las filas van de 1 a `R` y las columnas de 1 a `C`, igual que en el enunciado. El parche que está en la posición
`(rs, cs)` del mosaico de entrada se identifica con `k = (rs - 1) * C + cs`. `P_hat[rt - 1, ct - 1] = k` indica que
el parche `k` quedó en la posición `(rt, ct)` de la reconstrucción. Internamente el código trabaja en base 0.

## Ejemplo mínimo

```bash
python main.py mosaico.png R C rs cs rt ct      # con anclaje
python main.py mosaico.png R C                  # sin anclaje (bonus)
```

Por ejemplo, para un mosaico de 6 × 9 cuyo parche en `(2, 2)` va en `(1, 7)`:

```bash
python main.py casos/mosaico_R6_C9_d3_seed7.png 6 9 2 2 1 7
```

Desde Python:

```python
from skimage import io
from Ensamblador import ensamblador

mosaico = io.imread('casos/mosaico_R6_C9_d3_seed7.png')
resultado = ensamblador(mosaico, R=6, C=9, ancla=((2, 2), (1, 7)))
resultado_sin_ancla = ensamblador(mosaico, R=6, C=9)
```

### Entradas

| Entrada | Descripción |
| --- | --- |
| `mosaico` | Imagen RGB de 8 bits. También acepta escala de grises o RGBA, que se convierten a RGB |
| `R`, `C` | Número de filas y columnas de la grilla (entre 4 y 9 en los casos oficiales) |
| `ancla` | `((rs, cs), (rt, ct))` en base 1. Con `None` se usa el modo sin anclaje |
| `beta` (opcional) | Bonificación de los pares *best buddies* en el costo. Por defecto `0.9` |
| `refinar` (opcional) | Activa el refinamiento por intercambios. Por defecto `True` |

### Salidas

`ensamblador` devuelve un diccionario con estas claves.

| Clave | Contenido |
| --- | --- |
| `imagen` | Imagen reconstruida, con las mismas dimensiones del mosaico y las franjas en cero |
| `interpolada` | Imagen reconstruida con las franjas interpoladas, para visualización |
| `P_hat` | Matriz `R × C` con el parche de entrada ubicado en cada posición (base 1) |
| `d_est` | Interleave estimado |
| `tiempos` | Tiempo de cada etapa y total, en segundos |
| `diagnostico_interleave` | Píxeles no nulos que agrega cada hipótesis `d = 1, 3, 5` |
| `modo` | `'con anclaje'` o `'sin anclaje'` |

`main.py` guarda en `resultados/` la imagen reconstruida, la interpolada, una figura comparativa y un JSON con
`P_hat`, `d_est`, los tiempos y el diagnóstico.

## Scripts separados

Generar un caso a partir de cualquier imagen. El mosaico y el anclaje quedan en `casos/` y el *ground truth* en
`GT JSON/`, que el ensamblador nunca lee.

```bash
python GeneradorProblema.py ImagenesPrueba/24pieces1_solved.png 6 9 3 7
```

Evaluar una reconstrucción con el *ground truth*, después de ensamblar:

```bash
python Evaluacion.py resultados/mosaico_R6_C9_d3_seed7_salida.json "GT JSON/datos_R6_C9_d3_seed7.json"
```

Interpolar las franjas de una imagen reconstruida:

```bash
python Interpolador.py resultados/mosaico_R6_C9_d3_seed7_reconstruida.png 6 9 3 resultados/interpolada.png
```

## Método

1. **Interleave.** Para cada hipótesis `d = 1, 3, 5` se construye la máscara de todas las franjas de la grilla y se
   cuentan los píxeles no nulos que caen en las posiciones nuevas. Se elige el mayor `d` cuyas franjas son completamente
   negras. Como se exige que toda la grilla de franjas sea cero, una fila, columna o bloque negro del contenido no
   engaña al estimador.
2. **Costo.** Se usan solo las dos filas o columnas de cada borde, en CIELAB y suavizadas a lo largo del borde
   (gaussiana con `σ = 1`). Cada borde se extrapola linealmente hasta el centro de la franja y se compara con el del
   vecino, más la diferencia directa entre bordes, con exponente `p = 0.5`. Luego se aplica un *ratio test* por fila
   y columna y una bonificación `β = 0.9` a los pares *best buddies*.
3. **Ensamblado.** Desde el anclaje se agrega en cada paso el par (celda de la frontera, parche libre) de menor costo
   promedio con sus vecinos ya ubicados.
4. **Refinamiento.** Se prueban intercambios de pares de parches (salvo el ancla) y se aceptan los que bajan el costo
   total bruto de la grilla, hasta que ninguno mejora.
5. **Modo sin anclaje (bonus).** Cada pieza se usa como semilla en el centro de un lienzo de `(2R - 1) × (2C - 1)` y se
   crece con el mismo criterio, aceptando solo celdas que mantienen la caja ocupada dentro de `R × C`. Al llenarse, la
   caja fija la posición absoluta de cada pieza. A cada candidata se le aplica el corrimiento cíclico de filas y columnas
   de menor costo normalizado, para corregir imágenes armadas bien pero cortadas en el lugar equivocado. Las tres
   candidatas de menor costo se refinan con intercambios y se elige la mejor.
6. **Interpolación.** Las franjas se rellenan con interpolación lineal en `x`, luego en `y` (bilineal en los cruces)
   y extensión del valor de borde en el contorno de la imagen.

## Reproducir los experimentos

```bash
python TestInterpolador.py               # pruebas del interpolador, del estimador y del flujo completo
python TestSinAncla.py                   # prueba del modo sin anclaje
python TestGenerador.py                  # pruebas del randomizador y de las métricas
python Benchmark.py --estres             # 14 imágenes x 4 interleaves x 3 semillas, más un caso de 9 x 9 con parches de 512 px
python Benchmark.py --sin-ancla --estres # lo mismo sin anclaje
```

Para las figuras y tablas del informe:

```bash
python Experimentos.py                   # deja todo en resultados/figuras/ (tarda cerca de 2 minutos)
```

| Archivo | Contenido |
| --- | --- |
| `fig_ablacion.png` | Reconstrucciones perfectas por interleave al agregar cada parte del costo y el refinamiento |
| `fig_por_imagen.png` | Reconstrucciones perfectas por imagen, con y sin anclaje |
| `fig_tiempos.png` | Tiempo total según el número de parches, con y sin anclaje |
| `fig_ejemplos.png` | Un caso resuelto (china, d = 5) y un caso de falla (hubble, d = 3) |
| `tabla_ablacion.csv` | Resumen numérico de la ablación |
| `tabla_estimador.csv` | Aciertos del estimador del interleave en imágenes normales, con bloques negros agregados y con líneas negras alineadas con la grilla |
| `tabla_tiempos.csv` | Tiempos de ejecución por partes del de la implementación en cada caso de estudio |


En la ablación el costo base (el de la primera versión del proyecto) resuelve 111 de 168 casos y el método final 137.
El estimador del interleave acertó en los 168 casos normales, en los 168 con bloques negros y en los 126 con líneas
alineadas con la grilla.

`Benchmark.py` guarda cada caso en `resultados/benchmark.csv` (o `benchmark_sin_ancla.csv`) e imprime el resumen. Con las
versiones de `requirements.txt` se obtuvo lo siguiente (casos perfectos de 12 por imagen).

| Imagen | Con anclaje | Sin anclaje |
| --- | --- | --- |
| rocket, coffee, astronaut, chelsea, ihc, motorcycle, cat, china, flower, 24pieces | 120 de 120 | 120 de 120 |
| retina | 11 de 12 | 10 de 12 |
| hubble | 3 de 12 | 3 de 12 |
| AbelCortado | 3 de 12 | 3 de 12 |
| Abell | 0 de 12 | 0 de 12 |
| **Total** | **137 de 168** | **136 de 168** |

El interleave se estimó bien en los 168 casos. El caso más lento tomó 0,40 s con anclaje y 1,43 s sin anclaje. Con
9 × 9 parches de 512 px el ensamblado completo tomó 0,89 s con anclaje y 1,74 s sin anclaje, con un pico de memoria
de 519 MB en ambos modos.

Las imágenes astronómicas (hubble, Abell y AbelCortado) son el caso de falla conocido. Con `d = 0` hubble y AbelCortado
se resuelven y Abell queda entre 0,94 y 0,98 de `A_pos`, pero con franjas el fondo es ruido casi independiente entre
píxeles y los bordes vecinos dejan de parecerse.
