# M1: búsqueda bayesiana de hiperparámetros con datos del Perú

**Estado (5 de diciembre de 2026): terminada.** La búsqueda de la U-Net corrió en RunPod entre el 4
y el 5 de diciembre. **Resultado: ninguna configuración encontrada supera a la actual, y los
hiperparámetros de la U-Net no cambian** (sección 5).

Esta es la acción M1 del plan de mejora del sprint
([`plan_mejora_sprint.md`](plan_mejora_sprint.md), sección 3.1).

## 1. Qué problema ataca

Los modelos entrenados con datos del Perú usan las tasas de aprendizaje que se eligieron con
Sen1Floods11 ([`optimizacion_hiperparametros.md`](optimizacion_hiperparametros.md)). Nunca
tuvieron una búsqueda propia. M1 busca la tasa de aprendizaje, el decaimiento de pesos y el tamaño
de lote directamente con `peru-train`, y mide el resultado en `peru-dev`.

## 2. Qué se implementó

| Archivo | Función |
|---|---|
| [`scripts/optuna_search.py`](../scripts/optuna_search.py) | Búsqueda con Optuna, repetición de una configuración fija, confirmación con otras semillas y reporte (tabla de pruebas y figura). |
| [`scripts/cloud/run_m1.sh`](../scripts/cloud/run_m1.sh) | Cola que corre todo en la instancia de RunPod y copia los resultados al volumen cada 10 minutos. |
| `pyproject.toml`, `uv.lock` | Se agregó Optuna 5.1.0 a las dependencias. |
| [`docs/METHODS_NOTES.md`](METHODS_NOTES.md) | Nota del 4 de diciembre de 2026, escrita antes de correr, con el método y el criterio de adopción. |

Optuna es una librería que elige los hiperparámetros de cada prueba a partir de los resultados de
las pruebas anteriores. Se usa así:

- **Muestreador:** TPE (`TPESampler`, una semilla por proceso de búsqueda). Propone valores cerca de las regiones que
  dieron mejor IoU.
- **Poda:** por mediana (`MedianPruner`). Detiene una prueba cuando su IoU es peor que la mediana
  de las pruebas anteriores en la misma época. Solo actúa después de cinco pruebas y de diez
  épocas.
- **Métrica:** IoU de agua en `peru-dev` al final de cada época. El valor de una prueba es su
  mejor época, la misma regla con que se eligen los puntos de control en todas las corridas.
- **Cada prueba** es una corrida normal de `terratorch fit` con la semilla 0. Solo cambian los
  tres hiperparámetros. El resto queda igual: pérdida Dice, AdamW, `ReduceLROnPlateau` y parada
  temprana con paciencia de 20 épocas.

Espacio de búsqueda de la U-Net (el del plan):

| Hiperparámetro | Rango | Valor actual |
|---|---|---|
| Tasa de aprendizaje | 1e-5 a 1e-3 (log-uniforme) | 1e-4 |
| Decaimiento de pesos | 1e-3 a 0.3 (log-uniforme) | 0.05 |
| Tamaño de lote | 4, 8 o 16 | 8 |

## 3. Qué se corrió

La corrida fue más corta que la del plan, porque el saldo disponible en RunPod alcanzaba para unas
cinco horas y media de una RTX 4090 (0.89 USD por hora).

| | Plan (sección 3.1) | Esta corrida |
|---|---|---|
| Modelos | U-Net y TerraMind | Solo U-Net |
| Pruebas de la U-Net | 20 | Las que entren en 175 minutos de búsqueda, con dos pruebas a la vez; 20 como máximo |
| Repetición de la configuración actual (M0) | Semilla 0 | Semilla 0 |
| Confirmación | Las 3 mejores, semillas 1 y 2 | La mejor, semillas 1 y 2 |

Correr dos pruebas a la vez es un cambio respecto del plan: TPE propone cada prueba sin conocer
todavía el resultado de la otra que está en curso.

## 4. Cómo se decidirá si la configuración se adopta

El criterio se fijó antes de correr (plan, sección 4, y nota de métodos):

1. La línea de base es la U-Net actual en `peru-dev`: 0.9415 ± 0.0019 (media de tres semillas,
   octubre de 2026).
2. M0 mide cuánto cambia la misma corrida al repetirla: la diferencia entre la repetición con la
   semilla 0 y el valor de octubre con esa semilla (0.9397).
3. La mejor configuración se adopta solo si su media de tres semillas supera a la línea de base
   por más que la variación de M0 y por más del doble de la desviación entre semillas. Se toma la
   mayor de las dos desviaciones (línea de base o candidata).

Si no la supera, eso también es un resultado: indicaría que los hiperparámetros elegidos con
Sen1Floods11 ya eran adecuados para el Perú. Los valores de las pruebas se eligen con `peru-dev` y
por eso son optimistas; sirven para ordenar configuraciones. Las particiones de prueba no se usan.

## 5. Resultados

Fuente de todas las cifras: `outputs/m1/runs.jsonl` y `outputs/m1/report/trials_unet.csv`
(copia de la tabla de pruebas en [`figs/m1_trials_unet.csv`](figs/m1_trials_unet.csv)). Todas las
pruebas usan la semilla 0.

### 5.1 Pruebas de la búsqueda

| Corrida | Tasa de aprendizaje | Decaimiento de pesos | Lote | IoU de agua en `peru-dev` | Mejor época | Épocas | Minutos |
|---|---|---|---|---|---|---|---|
| M0 (configuración actual, repetida) | 1.00e-4 | 0.0500 | 8 | 0.9382 | 38 | 59 | 20.0 |
| Prueba 0 | 1.25e-4 | 0.0591 | 4 | 0.9410 | 50 | 71 | 22.7 |
| Prueba 1 (igual a la 0) | 1.25e-4 | 0.0591 | 4 | 0.9378 | 74 | 95 | 31.7 |
| Prueba 2 | 1.96e-4 | 0.0121 | 8 | 0.9367 | 61 | 82 | 25.2 |
| Prueba 3 | 3.83e-4 | 0.0204 | 8 | 0.9354 | 89 | 100 | 31.9 |
| **Prueba 4 (igual a la 2)** | 1.96e-4 | 0.0121 | 8 | **0.9414** | 81 | 100 | 31.2 |
| Prueba 19 | 1.85e-4 | 0.0091 | 4 | 0.9410 | 47 | 68 | 27.0 |

Pruebas podadas (detenidas antes de terminar; el IoU es el mejor que alcanzaron hasta ese momento):

| Prueba | Tasa de aprendizaje | Decaimiento de pesos | Lote | Mejor IoU visto | Épocas |
|---|---|---|---|---|---|
| 5 | 1.49e-5 | 0.0011 | 16 | 0.5435 | 11 |
| 7 | 6.82e-5 | 0.0609 | 8 | 0.9101 | 15 |
| 8 | 9.06e-4 | 0.0954 | 8 | 0.8598 | 11 |
| 9 | 1.53e-5 | 0.0029 | 16 | 0.5633 | 11 |
| 10 | 1.90e-4 | 0.0023 | 4 | 0.9247 | 22 |
| 11 | 6.89e-5 | 0.0498 | 8 | 0.9234 | 22 |
| 12 | 3.26e-5 | 0.0055 | 8 | 0.8815 | 11 |
| 13 | 5.05e-5 | 0.2079 | 4 | 0.9049 | 11 |
| 14 | 4.81e-4 | 0.0014 | 8 | 0.8915 | 11 |
| 15 | 4.58e-5 | 0.0168 | 4 | 0.9169 | 16 |
| 16 | 1.45e-4 | 0.2654 | 4 | 0.9193 | 16 |
| 17 | 3.75e-4 | 0.1525 | 4 | 0.8882 | 11 |
| 18 | 1.46e-5 | 0.0493 | 4 | 0.8357 | 11 |

De las 20 pruebas, 6 terminaron, 13 se podaron y 1 (la prueba 6) nunca se entrenó: el proceso que
la propuso se detuvo dos segundos después (ver 5.4).

![Evolución del IoU durante la búsqueda](figs/m1_historia_busqueda.png)

*Figura 1. IoU de agua en `peru-dev` de cada prueba. Las pruebas podadas quedan por debajo del eje
y se dibujan en su borde inferior.*

### 5.2 Variación entre corridas idénticas

| Par de corridas (misma configuración, misma semilla) | IoU | Diferencia |
|---|---|---|
| M0 y la corrida de octubre | 0.9382 y 0.9397 | 0.0015 |
| Pruebas 0 y 1 | 0.9410 y 0.9378 | 0.0033 |
| Pruebas 2 y 4 | 0.9367 y 0.9414 | 0.0047 |

Las diferencias se calcularon con los valores sin redondear. Repetir la misma corrida cambia el
IoU hasta en 0.0047. Las seis pruebas terminadas difieren entre sí en 0.006 como máximo, es
decir, casi lo mismo. Por eso el orden entre las pruebas terminadas no es confiable.

### 5.3 Confirmación y decisión

La mejor prueba fue la 4. Su configuración se repitió con las semillas 1 y 2:

| Configuración | Semilla 0 | Semilla 1 | Semilla 2 | Media ± desviación |
|---|---|---|---|---|
| Actual (1e-4; 0.05; lote 8), octubre de 2026 | 0.9397 | 0.9434 | 0.9414 | 0.9415 ± 0.0019 |
| Candidata (1.96e-4; 0.0121; lote 8) | 0.9414 | 0.9383 | 0.9388 | 0.9395 ± 0.0017 |

La candidata queda 0.0020 por debajo de la configuración actual. Para adoptarla debía superarla
por más de 0.0047 (la variación entre corridas idénticas) y por más de 0.0038 (el doble de la
desviación entre semillas). **No se adopta. La U-Net mantiene la tasa de aprendizaje 1e-4, el
decaimiento de pesos 0.05 y el lote de 8.**

### 5.4 Limitaciones

- **Semilla duplicada del muestreador.** Los dos procesos de búsqueda se iniciaron con la misma
  semilla del muestreador, y el segundo propuso las mismas configuraciones que el primero: las
  pruebas 1 y 4 repiten a la 0 y a la 2. Se corrigió durante la corrida dando a cada proceso su
  propia semilla (`--sampler-seed`). Las pruebas repetidas se conservaron como medida de la
  variación entre corridas (5.2). Solo cuatro configuraciones distintas se entrenaron hasta el
  final.
- **La poda favoreció a las configuraciones que aprenden rápido.** Las cinco primeras pruebas
  tenían tasas de aprendizaje de 1.25e-4 o más. Las pruebas posteriores se compararon con ellas
  a la misma época, y las de tasa menor se detuvieron pronto. Dos de ellas eran casi iguales a
  la configuración actual: la prueba 7 (6.82e-5; 0.061; lote 8) se detuvo en la época 15 con
  0.910, y la prueba 11 (6.89e-5; 0.050; lote 8) en la época 22 con 0.923. La búsqueda dice poco
  sobre las configuraciones que convergen despacio.
- **La confirmación empezó antes de que terminara la prueba 19.** Esa prueba terminó en 0.9410,
  por debajo de la prueba 4, así que la elección de la mejor no cambió.
- **Alcance.** Un solo modelo (U-Net), una semilla en la búsqueda y solo `peru-dev`. TerraMind no
  se buscó por falta de saldo.
- **Puntos de control.** No se copiaron de la instancia (2.6 GB con una transferencia lenta y el
  saldo casi agotado). Se conservan las métricas por época, las configuraciones, los registros y
  la base de datos de Optuna.

### 5.5 Costo

La instancia (RTX 4090, 0.89 USD por hora) costó 5.41 USD. La cola de corridas duró 2 h 30 min
(23:56 a 02:26 UTC). La instancia quedó encendida sin uso hasta las 05:17 UTC, unos 2.5 USD,
porque falló el comando que vigilaba el fin de la cola.

## 6. Conclusión y siguiente paso

Con este espacio de búsqueda y este presupuesto, buscar los hiperparámetros con datos del Perú no
mejoró a la U-Net: la mejor configuración encontrada rinde igual o algo menos que la actual,
dentro de la variación entre corridas. El resultado no demuestra que la configuración actual sea
la óptima.

Si se repite la búsqueda (por ejemplo para TerraMind, que quedó pendiente), conviene:

1. Usar una semilla distinta del muestreador por proceso (ya corregido en el código).
2. Alargar el periodo sin poda o no podar, para no descartar las tasas de aprendizaje bajas.
3. Repetir cada configuración candidata con tres semillas antes de compararla, porque una sola
   corrida varía hasta en 0.005.
