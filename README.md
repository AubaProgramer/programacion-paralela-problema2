# Trabajo Final: Implementación de Programación Paralela
## Problema 2: Estadísticas Descriptivas de un Arreglo (> 10,000,000 datos)

**Integrantes del equipo:**
* **ANGUIANO GARCIA ANGEL YAHIR GUADALUPE**
* **FIGUEROA ROBLES AXEL ISRAEL**

Implementación comparativa del cálculo de **10 estadísticas descriptivas** sobre un conjunto de **10,000,080 datos numéricos** (rango `[1, 1,000,000]`) en cuatro paradigmas de programación: **Secuencial**, **OpenMP**, **MPI (en red)** y **CUDA (GPU)**.

---

## Estructura del Repositorio

| Archivo | Descripción |
| :--- | :--- |
| `generador.c` | Generador paralelo con OpenMP (8 hilos fijos) que produce `10,000,080` números aleatorios deterministas y los guarda en `datos.txt`. |
| `secuencial.c` | Implementación **Secuencial** en C (1 hilo de CPU). |
| `openmp.c` | Implementación con **OpenMP** (memoria compartida, 1 hilo por núcleo, mínimo 4 hilos). |
| `mpi.c` | Implementación distribuida con **MPI** (1 proceso por nodo en red usando `MPI_Scatterv` y `MPI_Reduce`). |
| `cuda.cu` | Implementación en GPU con **CUDA** (memoria compartida `__shared__`, reducción en árbol por bloques y `atomicAdd`). |
| `hosts.txt` | Plantilla de nodos para ejecución distribuida en Linux/OpenMPI. |
| `.gitignore` | Excluye binarios compilados y `datos.txt` (~69 MB, regenerable con `generador.c`). |

---

## Decisiones Técnicas Clave

1. **Medición justa del tiempo:** En las 4 modalidades, el cronómetro inicia **después** de leer `datos.txt` en memoria y se detiene **antes** de imprimir los resultados.
2. **Media Armónica y Media Geométrica sin indeterminaciones ni overflow:**
   * Los datos se generan en `[1, 1,000,000]` (dentro del rango permitido `0` a `1,000,000`) para evitar divisiones entre cero ($1/0$) y $\ln(0)$.
   * La Media Geométrica se calcula mediante suma de logaritmos para evitar desbordamiento de `double`:
     $$\text{Media Geométrica} = \exp\left(\frac{1}{N} \sum_{i=1}^{N} \ln(x_i)\right)$$
3. **Mediana y Moda(s) sin ordenar 10 millones de datos:** Aprovechando que el rango de valores es acotado (`0..1,000,000`), se construye un histograma de frecuencias en $O(N)$ y se obtienen la mediana y moda(s) en una sola pasada de $1,000,001$ iteraciones ($O(K)$).

---

## Compilación y Ejecución

### 1. Generador de datos (`datos.txt`)
```bash
gcc generador.c -o generador -fopenmp -O3
./generador
```
*(Nota: `datos.txt` no se incluye en el repositorio por pesar ~69 MB; al ejecutar `generador` se recrean exactamente los mismos `10,000,080` números en menos de 1 segundo).*

### 2. Secuencial
```bash
gcc secuencial.c -o secuencial -O3 -lm
./secuencial
```

### 3. OpenMP
```bash
gcc openmp.c -o openmp -fopenmp -O3 -lm
./openmp
```

### 4. MPI (Ejecución en red)

**En Windows (MS-MPI):**
```powershell
# Compilación
gcc mpi.c -o mpi.exe -O3 -static-libgcc -I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" -L"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64" -lmsmpi -lm

# En cada equipo remoto (como usuario compartido):
smpd -d

# Desde el Nodo Maestro (1 proceso por equipo en red):
set MPIEXEC_DISABLE_KERB=1
mpiexec -hosts 2 <IP_LAP1> 1 <IP_LAP2> 1 -wdir \\<IP_LAP1>\mpi_compartido \\<IP_LAP1>\mpi_compartido\mpi.exe
```

**En Linux (OpenMPI):**
```bash
mpicc mpi.c -o mpi -O3 -lm
mpirun -np 3 --hostfile hosts.txt ./mpi
```

### 5. CUDA (GPU NVIDIA / Google Colab T4)
```bash
nvcc cuda.cu -o cuda -O3
./cuda
```

---

## Resultados Obtenidos (Mismos 10,000,080 datos)

Todas las implementaciones produjeron resultados equivalentes:

| Estadística | Valor Obtenido |
| :--- | :--- |
| **1. Media (promedio)** | `500031.266298` |
| **2. Mediana** | `500166.00` |
| **3. Moda** | `461728` (29 apariciones) |
| **4. Desviación estándar** | `288692.048291` |
| **5. Varianza** | `83343098746.25` |
| **6. Valor máximo** | `1000000` |
| **7. Valor mínimo** | `1` |
| **8. Coeficiente de variación** | `57.734799 %` (`0.577348`) |
| **9. Media armónica** | `73864.266860` |
| **10. Media geométrica** | `367895.565257` |

### Comparativa de Tiempos de Procesamiento

| Modalidad | Ambiente / Hardware | Tiempo (s) | Speedup vs Secuencial |
| :--- | :--- | :---: | :---: |
| **Secuencial** | CPU 1 hilo (Windows 11) | `0.946911 s` | `1.00x` |
| **OpenMP** | CPU 8 núcleos / 8 hilos (memoria compartida) | `0.217000 s` | `4.36x` |
| **MPI (Red Wi-Fi)** | 2 equipos en red Wi-Fi (`AxelFxd` + `LAPTOP-047F67H5`) | `5.234461 s` | `0.18x` *(limitado por latencia/ancho de banda Wi-Fi)* |
| **CUDA (GPU)** | NVIDIA Tesla T4 (40 SMs, Google Colab) | `0.026040 s` | `36.36x` |

> **Análisis de MPI:** Aunque el cómputo aritmético se divide entre los nodos (~0.3–0.4 s por equipo), transferir ~40 MB del arreglo de entrada (`MPI_Scatterv`) y los histogramas de 4 MB (`MPI_Reduce`) a través de una red Wi-Fi introduce sobrecarga de comunicación (*communication overhead*) frente al acceso directo a RAM de OpenMP o VRAM de CUDA.
