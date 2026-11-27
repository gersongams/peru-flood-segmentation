---
title: "Plan de mejora para el siguiente sprint"
author:
  - Gerson Andre Garrido Mansilla
  - Renzo Elvis Cerron Tome
date: 2026-11-27
lang: es
---

# Plan de mejora para el siguiente sprint

**Proyecto de tesis.** Segmentación de áreas inundadas en imágenes Sentinel-2 de Perú con modelos
fundacionales geoespaciales. Maestría en Ciencias con mención en Inteligencia Artificial, UNI.

**Qué es este documento.** El plan de mejora que se propone para el siguiente sprint. Todavía no
tiene resultados nuevos. Cada acción parte de un error ya medido en `peru-dev`
(`docs/failure_analysis_dev.md`). Para cada acción se fijan, antes de correrla, la métrica, el
criterio para adoptarla y el costo.

## 1. Punto de partida

Modelos entrenados solo con `peru-train` y evaluados en `peru-dev`, con 3 semillas (RunPod
RTX 4090). Fuente: `docs/EXPERIMENT_LOG.md`, 2026-10-13/14.

| Modelo | IoU de agua en `peru-dev` (media ± desv. est.) |
|---|---|
| U-Net | 0.9415 ± 0.0019 |
| TerraMind v1-B | 0.9265 ± 0.0025 |
| Prithvi-EO-2.0 300M | 0.9218 ± 0.0007 |

Hay poco margen global. Por eso el plan apunta a los grupos de píxeles donde se concentran los
errores y no solo al IoU global.

## 2. Dónde se pierde el IoU

Fuente: `docs/failure_analysis_dev.md`, modelos entrenados en Perú, `peru-dev`.

| Hallazgo | Cifra medida | Acción del plan |
|---|---|---|
| **Bordes del agua.** La banda de ≤ 1 px alrededor del borde tiene el 2.9 % de los píxeles y concentra la mayor parte de los errores. | IoU en el borde: U-Net 0.740, TerraMind 0.667, Prithvi 0.631. Errores en esa banda: 58.6 %, 62.8 % y 66.3 % del total. | M2 |
| **Cuerpos de agua pequeños.** Se detecta poco de lo que mide < 1 ha. | Recall: U-Net 58 %, TerraMind 46 %, Prithvi 45 %. | M2 |
| **Agua de bajo contraste** (NDWI entre −0.1 y 0.1): aguas turbias o someras y vegetación inundada. | IoU en esa banda: 0.45–0.53. Del 32 % al 40 % de los errores (se solapa con los bordes). | M4 |
| **Errores de etiqueta.** | Los 10 chips con más errores reúnen el 32 % de los errores. En varios, la imagen muestra que la etiqueta está mal. | M6 |
| **Sin barrido de hiperparámetros en el Perú.** Los modelos usan las tasas elegidas con Sen1Floods11. Es una limitación anotada en `notebooks/optimizacion_hiperparametros.ipynb`. | — | M1 |
| **Generalización a un evento nuevo.** | Solo hay dos eventos peruanos con etiqueta (2023 y 2017). | M5 |

Las nubes explican solo del 8 % al 10 % de los errores, así que quedan fuera del plan.

Lejos de los bordes, los tres modelos quedan a menos de 0.6 puntos entre sí. La ventaja de la
U-Net sale casi entera de la banda de borde.

## 3. Acciones

### M1. Búsqueda bayesiana de hiperparámetros en el Perú (optimización de hiperparámetros)

- **Hipótesis.** Las tasas de aprendizaje elegidas en Sen1Floods11 no son las óptimas para entrenar con
  `peru-train`.
- **Método.**
  - Optuna con muestreador TPE y poda por mediana (`MedianPruner`). La poda empieza después de 5
    pruebas y de 10 épocas, y usa el IoU de agua de cada época en `peru-dev`.
  - Entrena con `peru-train` y selecciona con `peru-dev`, con la **semilla 0 fija** y el mismo código
    para todas las pruebas.
  - El resto del protocolo no cambia: pérdida Dice, AdamW, `ReduceLROnPlateau` y parada temprana con
    paciencia de 20 épocas.
- **Espacio de búsqueda.**

  | Modelo | Pruebas | Tasa de aprendizaje (log-uniforme) | Decaimiento de pesos (log-uniforme) | Tamaño de lote |
  |---|---|---|---|---|
  | U-Net | 20 | 1e-5 – 1e-3 | 1e-3 – 0.3 | {4, 8, 16} |
  | TerraMind v1-B | 10 | 1e-5 – 3e-4 | 1e-3 – 0.1 | {4, 8} |

  En TerraMind, la malla sube más allá de 5e-5, porque esa tasa quedó en el borde del barrido
  anterior. Prithvi queda fuera: es el modelo más lento y el que peor resultado tiene en `peru-dev`.
- **Confirmación.** Las 3 mejores configuraciones de cada modelo se repiten con las semillas 1 y 2.
- **Qué se entrega.** La tabla de las k mejores pruebas, el gráfico de evolución del IoU por prueba,
  las pruebas podadas y la configuración elegida.

### M2. Recuperar el detalle fino en los modelos fundacionales (otra arquitectura)

- **Hipótesis.** El análisis de errores la dejó planteada, pero no probada.
  - TerraMind y Prithvi ven la imagen en parches de 16 × 16 px.
  - Su decodificador (`UNetDecoder` [512, 256, 128, 64]) recibe solo características que vienen de
    esos parches, interpoladas a una pirámide.
  - La U-Net, en cambio, conserva conexiones a resolución completa. Eso explicaría por qué pierden
    en los bordes y en los cuerpos pequeños.
- **Método.**
  - Una rama convolucional poco profunda toma la imagen de 13 bandas a 1/1, 1/2 y 1/4 de resolución.
  - Sus mapas se concatenan en las últimas etapas del decodificador. Es la única diferencia con la
    configuración actual.
  - Se aplica en TerraMind y en Prithvi, con las semillas 0, 1 y 2.
- **Qué se descarta.**
  - El decodificador UperNet: en este proyecto trabaja a 1/16 de resolución
    (`docs/feasibility.md`), lo que empeoraría justo el problema.
  - Duplicar el tamaño de la imagen de entrada, que equivale a parches de 8 px: multiplica por 4 el
    número de *tokens*, y con él la memoria y el tiempo.
- **Riesgo.** TerraTorch quizá no ofrece esta rama tal cual y haya que escribir un módulo propio. La
  primera tarea es comprobarlo. Si no es viable dentro del sprint, M2 se reemplaza por una pérdida que
  pese más los bordes (Dice + BCE ponderada en el borde).
- **Métricas.**
  - Principales: IoU en la banda de borde ≤ 1 px y recall en cuerpos < 1 ha.
  - De control: IoU global, para comprobar que no baja.

### M4. Índices espectrales como canales de entrada (*feature engineering*)

- **Hipótesis.** Dar a la U-Net los índices de agua como canales explícitos ayuda en el agua de bajo
  contraste.
- **Método.**
  - Se agregan MNDWI = (B03 − B11)/(B03 + B11) y NDWI = (B03 − B08)/(B03 + B08) a las 13 bandas, para
    un total de 15 canales.
  - Los índices se calculan antes de normalizar y se estandarizan con estadísticas de `peru-train`.
  - Se corre con las semillas 0, 1 y 2. No cambia nada más.
- **Expectativa.** Es modesta. En la semana 5, los índices no mejoraron al *gradient boosting* en el
  Perú: 0.926 ± 0.003 con bandas + índices, frente a 0.930 ± 0.001 con bandas crudas
  (`notebooks/feature_engineering.ipynb`). La pregunta es si la U-Net se comporta distinto.
- **Métricas.**
  - Principal: IoU en la banda de NDWI entre −0.1 y 0.1.
  - De control: IoU global.

### M5. Un evento nuevo para medir la generalización (mejores datos)

- **Lluvias del 26 de noviembre de 2026 en Piura y Tumbes.** Lo que se revisó el 27 de noviembre:
  - **No hay mapa de expertos.** La API pública de Copernicus EMS no lista ninguna activación en el
    Perú; la última es EMSR937, en Portugal, del 20 de noviembre. UNOSAT, International Charter y
    ReliefWeb no se pudieron consultar, porque sus páginas no respondieron.
  - **No hay imagen despejada.** Las teselas Sentinel-2 de ese día están cubiertas en 95 % a 100 %.
  - **Uso posible.** Sin etiqueta, no sirve para entrenar ni para evaluar. Queda como **caso de
    demostración** de la aplicación cuando haya una imagen despejada. Se revisará cada semana.
- **EMSR936, inundación en Milagro (Guayas, Ecuador).**
  - **Evento.** Lluvias de El Niño del 12 al 14 de noviembre de 2026, en la costa del Pacífico, a unos
    190 km de Tumbes.
  - **Etiquetas.** EMS publicó la delimitación trazada sobre Sentinel-1 del 17 de noviembre. El área
    mide 188 km², con 28.1 km² de agua observada.
  - **Imagen.** La toma Sentinel-2 del 16 de noviembre es la única útil. Según s2cloudless, el área
    está despejada en un 22.4 %, y el agua de EMS en un 66.3 % (medido sobre los polígonos del mapa de monitoreo del 18 de
    noviembre, que casi coinciden con los del 17: 26.9 km² frente a 28.1 km²). Las tomas del 18, 21 y 26 de noviembre
    tienen entre 0 % y 3 % del área despejada.
  - **Construcción.** Se usa la misma receta que Perú 2017 (`scripts/build_peru_emsr2017.py`):
    - 1 dentro del agua de EMS y con MNDWI > 0;
    - 0 fuera del agua de EMS y con MNDWI ≤ 0;
    - −1 cuando EMS y el índice no coinciden, hay nube gruesa o falta dato.
  - **Agua permanente.** El producto de EMS no trae una capa de agua de referencia. Antes de construir
    los chips hay que decidir si se usa solo el agua observada o se agrega el agua permanente de
    WorldCover.
  - **Tamaño esperado.** Del orden de 10 chips. Es una estimación a partir de la cobertura despejada;
    no se ha medido. Si quedan menos de 5 chips útiles, el resultado se informa solo de forma
    cualitativa.
  - **Uso.** Es un conjunto de prueba externo, no de entrenamiento. Su uso se registra en
    `docs/METHODS_NOTES.md` antes de mirar cualquier resultado. Se evalúa **una sola vez, al final**,
    con los modelos ya elegidos, igual que `peru-test` y `peru-2017-test`.

### M6. IoU con y sin chips de etiqueta dudosa (calidad de datos)

- **Hipótesis.** Parte del error medido en `peru-dev` es error de la etiqueta. Si es así, la cifra de
  dev es una cota inferior.
- **Método.**
  - Se reporta el IoU con y sin los chips que marca la regla de `docs/peru_doubtful_chips.md`. Esa
    regla no usa ningún modelo.
  - Se aplica igual a todos los modelos. No se reetiqueta nada y los datos v1 no cambian.
- **Costo.** No hay entrenamiento. Solo hacen falta las predicciones en `peru-dev`, que se recuperan
  del archivo en S3 o se vuelven a generar en el mismo pod.

## 4. Reglas comunes y criterio de adopción

- **Un cambio por variante.**
  - En cada comparación no cambia nada más: ni el código, ni las particiones, ni los datos.
  - Se compara con la semilla 0 y se confirma con las semillas 0, 1 y 2. Así se atiende la
    observación del profesor sobre fijar la semilla.
- **Selección.**
  - Todo se decide con `peru-dev`.
  - `peru-test`, `peru-2017-test` y EMSR936 se evalúan una sola vez, al final.
- **Ruido entre corridas.**
  - Se repite la U-Net y TerraMind con la semilla 0 (M0). Sirve para medir cuánto cambia una corrida
    idéntica en el Perú.
  - La única medida que hay viene de Sen1Floods11: 0.017 de IoU para la U-Net
    (`docs/EXPERIMENT_LOG.md`).
- **Criterio de adopción.** Se fija antes de correr. Una variante se adopta solo si se cumplen las
  tres condiciones:
  - con las semillas 0, 1 y 2, mejora la métrica principal de su acción más que la diferencia
    medida en M0;
  - esa mejora es mayor que dos veces la desviación entre semillas;
  - el IoU global no baja más que esa misma diferencia.
- **Si nada mejora,** también es un resultado. Se informa así, junto con lo que dice sobre el techo
  impuesto por la calidad de las etiquetas (M6).
- **Optimismo.** Las 30 pruebas de M1 se eligen con `peru-dev`, así que ese IoU sale optimista. Solo
  sirve para ordenar configuraciones.

## 5. Presupuesto en RunPod

- **Supuestos.**
  - Precio: RTX 4090 Secure Cloud a 0.89 USD/h. Es el precio que se leyó el 2026-10-13; hay que
    volver a comprobarlo antes de alquilar el pod.
  - Duración: cada corrida en el Perú tomó entre 22 y 35 minutos (`docs/EXPERIMENT_LOG.md`,
    2026-10-13/14). Para la cota superior se usan 35 minutos.

| Bloque | Corridas | Horas (cota superior) | USD (cota superior) |
|---|---|---|---|
| M0: repetición de la semilla 0 (U-Net y TerraMind) | 2 | 1.2 | 1.0 |
| M1: búsqueda (20 U-Net + 10 TerraMind) | 30 | 17.5 | 15.6 |
| M1: confirmación (3 mejores × 2 modelos × semillas 1 y 2) | 12 | 7.0 | 6.2 |
| M2: rama de alta resolución (TerraMind y Prithvi × 3 semillas) | 6 | 3.5 | 3.1 |
| M4: U-Net con índices (3 semillas) | 3 | 1.8 | 1.6 |
| M5 y M6: solo inferencia | — | 0.5 | 0.4 |
| Preparación del pod, subida de datos y tiempo inactivo | — | 3.0 | 2.7 |
| **Total** | **53** | **34.5** | **≈ 30.6** |

- **Con poda.** El costo real debería ser menor, porque la poda corta antes las pruebas malas de M1.
  Si se podara la mitad del tiempo de búsqueda, el total sería de unos 26 h, alrededor de 23 USD. Es
  un supuesto; la fracción podada no se conoce de antemano.
- **Tope.** 35 USD.
  - Si se llega al 70 % del tope antes de las confirmaciones de M1, se reduce la búsqueda de
    TerraMind.
  - Si M2 no es viable, su presupuesto pasa a la pérdida ponderada en el borde.
- **Referencia.** Hasta ahora, el proyecto gastó 34.11 USD en RunPod (`docs/METHODS_NOTES.md`,
  corrección del 2026-11-12).

## 6. Calendario

| Semana | Trabajo |
|---|---|
| 1 | M0 y M1 en la U-Net. Comprobar si M2 es viable en TerraTorch. M6, que no usa GPU. Construir los chips de EMSR936. |
| 2 | M1 en TerraMind. M2. M4. |
| 3 | Confirmar con las semillas 1 y 2. Aplicar el criterio de adopción. Evaluar una sola vez en las particiones de prueba y en EMSR936. Redactar los resultados. |

## 7. Riesgos

| Riesgo | Efecto | Mitigación |
|---|---|---|
| Ninguna variante supera el ruido entre corridas | No hay mejora que informar | Es un resultado válido. M6 ayuda a explicar el techo. |
| La rama de alta resolución no se puede montar en TerraTorch | M2 se retrasa | Se comprueba en la semana 1. La alternativa es la pérdida ponderada en el borde. |
| EMSR936 deja pocos chips útiles | Prueba externa débil | Si hay menos de 5 chips, se informa solo de forma cualitativa. |
| Hay un día de diferencia entre la imagen (16 de noviembre) y la etiqueta (17 de noviembre) | Ruido en la etiqueta | La receta ya descarta (−1) los píxeles donde EMS y el MNDWI no coinciden. |
| Esta Mac (macOS 13) no puede instalar el PyTorch del proyecto | No se puede entrenar localmente | Todo el entrenamiento se hace en RunPod. |
