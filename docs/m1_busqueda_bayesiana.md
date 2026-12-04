# M1: búsqueda bayesiana de hiperparámetros con datos del Perú

**Estado (4 de diciembre de 2026): en ejecución.** La búsqueda de la U-Net está corriendo en
RunPod. Este documento describe lo que se implementó y cómo se juzgará el resultado. Las tablas y
la figura de resultados se agregarán cuando terminen las corridas.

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

- **Muestreador:** TPE (`TPESampler`, semilla 0). Propone valores cerca de las regiones que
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

## 3. Qué se está corriendo

La corrida es más corta que la del plan, porque el saldo disponible en RunPod alcanza para unas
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

Pendiente. Aquí irán la tabla de pruebas (terminadas y podadas), la figura de la evolución del
IoU durante la búsqueda, la repetición M0, la confirmación con tres semillas y la decisión.
