---
title: "Plan de mejora para el siguiente sprint"
author:
  - Gerson Andre Garrido Mansilla
  - Renzo Elvis Cerron Tome
date: 2026-11-27
lang: es
---

# Plan de mejora para el siguiente sprint

**Proyecto de tesis.** Segmentación de áreas inundadas en imágenes Sentinel-2 del Perú con modelos
fundacionales geoespaciales. Maestría en Ciencias con mención en Inteligencia Artificial, UNI.

Este documento presenta lo que se propone hacer en el siguiente sprint, que dura una semana, para
mejorar los modelos. Todavía no contiene resultados nuevos. Las acciones no se eligieron al azar. Cada una responde a un
tipo de error que ya se midió en la partición `peru-dev` (`docs/failure_analysis_dev.md`). Para
cada acción se dejan escritos, antes de correr nada, la métrica con que se juzgará, el criterio
para adoptarla y lo que costará.

## Cómo responde el plan a lo que pide el entregable

El entregable pide mejorar el modelo con mejores conjuntos de datos, más ingeniería de
características o más optimización de hiperparámetros y, si los modelos no mejoran, probar otro
algoritmo u otra arquitectura. La tabla muestra qué acción cubre cada punto.

| Lo que pide el entregable | Acción del plan | Sección |
|---|---|---|
| Mejores conjuntos de datos | M3: entrenar con un `peru-train` depurado, sin los recortes de etiqueta dudosa. M5: un evento nuevo (EMSR936, Ecuador) como prueba externa. M6: IoU con y sin los recortes dudosos. | 3.3, 3.5, 3.6 |
| Más ingeniería de características | M4: MNDWI y NDWI como canales de entrada de la U-Net. | 3.4 |
| Más optimización de hiperparámetros | M1: búsqueda bayesiana con Optuna (TPE y poda) con datos del Perú. | 3.1 |
| Otra arquitectura | M2: rama de alta resolución en TerraMind y Prithvi. M7, si nada mejora: U-Net++ y DeepLabV3+ con el mismo codificador. | 3.2, 3.7 |
| Otro algoritmo | M7, si nada mejora: ensamble de U-Net y TerraMind, y *gradient boosting* por píxel ajustado con Optuna. | 3.7 |

## 1. Punto de partida

Los tres modelos entrenados solo con `peru-train` ya alcanzan un IoU de agua alto en `peru-dev`.
Las cifras son la media de tres semillas, entrenadas en RunPod con una RTX 4090
(`docs/EXPERIMENT_LOG.md`, 13 y 14 de octubre de 2026):

| Modelo | IoU de agua en `peru-dev` (media ± desv. est.) |
|---|---|
| U-Net | 0.9415 ± 0.0019 |
| TerraMind v1-B | 0.9265 ± 0.0025 |
| Prithvi-EO-2.0 300M | 0.9218 ± 0.0007 |

Con valores así, queda poco por ganar en el IoU global. Lo razonable es mirar dónde se concentran
los errores que quedan y atacar esos casos.

## 2. Dónde fallan hoy los modelos

El análisis de errores en `peru-dev` (`docs/failure_analysis_dev.md`) muestra que los errores no
se reparten de forma pareja.

| Qué se encontró | Cifra medida | Acción |
|---|---|---|
| La mayor parte de los errores está en el borde del agua: la franja de un píxel alrededor del borde tiene solo el 2.9 % de los píxeles. | IoU en esa franja: U-Net 0.740, TerraMind 0.667 y Prithvi 0.631. Allí está el 58.6 %, el 62.8 % y el 66.3 % de los errores de cada modelo. | M2 |
| Los cuerpos de agua de menos de 1 ha se detectan mal. | Recall: U-Net 58 %, TerraMind 46 % y Prithvi 45 %. | M2 |
| El agua de bajo contraste (NDWI entre −0.1 y 0.1), es decir, agua turbia, somera o con vegetación, es difícil para todos. | IoU entre 0.45 y 0.53 en esa banda, que reúne del 32 % al 40 % de los errores (en parte se superpone con los bordes). | M4 |
| Una parte de los "errores" son, en realidad, errores de la etiqueta. | Los diez recortes con más errores reúnen el 32 % del total. En varios de ellos la imagen muestra que la etiqueta está mal. | M3 y M6 |
| Los modelos entrenados en el Perú nunca tuvieron una búsqueda de hiperparámetros propia; usan las tasas de aprendizaje elegidas con Sen1Floods11. | Limitación ya anotada en `notebooks/optimizacion_hiperparametros.ipynb`. | M1 |
| Solo hay dos eventos peruanos con etiqueta, 2023 y 2017. | No se ha probado la generalización en un evento nuevo. | M5 |

Lejos de los bordes, los tres modelos quedan a menos de 0.006 de IoU entre sí. La ventaja de la
U-Net sale casi entera de la franja del borde. Las nubes, en cambio, explican solo entre el 8 % y
el 10 % de los errores, así que no forman parte de este plan.

## 3. Acciones propuestas

### 3.1. M1: búsqueda bayesiana de hiperparámetros con datos del Perú

Se sospecha que las tasas de aprendizaje elegidas con Sen1Floods11 no son las mejores para entrenar
con `peru-train`. Para comprobarlo se usará Optuna, con el muestreador TPE y poda por mediana
(`MedianPruner`). La poda solo actúa después de las primeras cinco pruebas y de diez épocas, y se
guía por el IoU de agua que se obtiene en `peru-dev` al final de cada época. Todas las pruebas usan
la semilla 0 y el mismo código. El resto del entrenamiento queda igual que antes: pérdida Dice,
AdamW, `ReduceLROnPlateau` y parada temprana con paciencia de 20 épocas. Optuna todavía no figura entre las
dependencias del proyecto, así que habrá que agregarlo.

El espacio de búsqueda es el siguiente:

| Modelo | Pruebas | Tasa de aprendizaje (log-uniforme) | Decaimiento de pesos (log-uniforme) | Tamaño de lote |
|---|---|---|---|---|
| U-Net | 20 | 1e-5 a 1e-3 | 1e-3 a 0.3 | 4, 8 o 16 |
| TerraMind v1-B | 10 | 1e-5 a 3e-4 | 1e-3 a 0.1 | 4 u 8 |

En TerraMind el rango llega más allá de 5e-5, porque en el barrido anterior esa tasa quedó justo en
el límite de la malla. Prithvi no entra en esta búsqueda: es el modelo más lento y el de menor IoU
en `peru-dev`.

Las tres mejores configuraciones de cada modelo se repetirán luego con las semillas 1 y 2. Al final
se presentará la tabla con las mejores pruebas, el gráfico de cómo evolucionó el IoU a lo largo de
la búsqueda, las pruebas que se podaron y la configuración elegida.

### 3.2. M2: recuperar el detalle fino en los modelos fundacionales

TerraMind y Prithvi trabajan con *patches* (parches) de 16 × 16 píxeles. Su decodificador
(`UNetDecoder` con canales [512, 256, 128, 64]) solo recibe información que viene de esos parches,
interpolada a varias escalas. La U-Net, en cambio, conserva conexiones a resolución completa. El
análisis de errores dejó planteada, sin probarla, la idea de que esa diferencia explica por qué los
modelos fundacionales fallan más en los bordes y en los cuerpos de agua pequeños.

Para ponerla a prueba se agregará una rama convolucional poco profunda que tome la imagen original
de 13 bandas a resolución completa, a la mitad y a un cuarto. Sus mapas de características se
concatenarán en las últimas etapas del decodificador. Ese será el único cambio respecto de la
configuración actual, y se probará en TerraMind y en Prithvi con tres semillas.

Se descartaron dos alternativas. El decodificador UperNet trabaja en este proyecto a 1/16 de la
resolución (`docs/feasibility.md`), de modo que agravaría justo el problema que se quiere
resolver. Duplicar el tamaño de la imagen de entrada equivale a usar parches de 8 píxeles, pero
cuadruplica el número de *tokens* y, con ello, la memoria y el tiempo de entrenamiento.

Hay un riesgo práctico: es posible que TerraTorch no permita montar esta rama sin escribir un
módulo propio. Por eso lo primero será comprobar si es viable. Si no lo es dentro del sprint, M2 se
reemplazará por una pérdida que dé más peso a los bordes (Dice más entropía cruzada ponderada en el
borde).

Lo que se medirá, sobre todo, es el IoU en la franja de un píxel del borde y el recall en cuerpos de
menos de 1 ha. El IoU global servirá de control, para comprobar que no empeora.

### 3.3. M3: entrenar con un `peru-train` depurado

Las etiquetas de `peru-train` salen de polígonos de UNOSAT y tienen los mismos defectos que se
vieron en `peru-dev`: lagunas oscuras marcadas como secas, huecos dentro de zonas inundadas y agua
turbia mal delimitada. Un modelo que aprende de esos errores los repite. La regla de
`docs/peru_doubtful_chips.md` ya marca los recortes donde la etiqueta y el MNDWI discrepan con
claridad, en manchas de 5 ha o más alejadas del borde. Esa regla no usa ningún modelo.

La propuesta es entrenar la U-Net con un `peru-train` del que se retiren los recortes marcados
como dudosos. Para decidir qué recortes salen no se cuentan las manchas "cerca de nube", porque
pueden ser sombras que UNOSAT etiquetó bien. Con ese criterio salen 8 de los 753 recortes de
`peru-train`; si se contaran también las manchas cerca de nube, serían 16. Se entrenará con tres
semillas, sin cambiar nada más.

El efecto esperado es pequeño, porque se retira apenas el 1 % de los recortes. Si con 8 recortes
no se nota ninguna diferencia, se probará también la versión de 16. En las dos versiones, los
recortes marcados como "menores" (40) se conservan. `peru-dev` no se toca: se evalúa
completo, igual que antes, para que la comparación sea justa. El resultado se informará también
con el cálculo de M6.

Esta decisión crea una versión 2 de los datos solo para el entrenamiento. Se registrará en
`docs/METHODS_NOTES.md` antes de entrenar y se aplicará igual a cualquier modelo que se adopte
después. El riesgo es perder agua difícil pero bien etiquetada. Por eso la regla es conservadora y
solo actúa sobre manchas grandes con un desacuerdo claro.

La métrica principal será el IoU de agua global en `peru-dev`. Como control se mirará el IoU en la
banda de bajo contraste, para comprobar que no empeora.

### 3.4. M4: índices espectrales como canales de entrada

La idea es darle a la U-Net los índices de agua de forma explícita, como canales adicionales, para
ver si así distingue mejor el agua de bajo contraste. A las 13 bandas se sumarán el MNDWI,
(B03 − B11)/(B03 + B11), y el NDWI, (B03 − B08)/(B03 + B08), para un total de 15 canales. Los índices
se calcularán antes de normalizar y se estandarizarán con las estadísticas de `peru-train`. Se
entrenará con tres semillas, sin cambiar nada más.

No se esperan grandes cambios. En la semana 5, los índices no mejoraron al *gradient boosting* en el
Perú: con bandas e índices se obtuvo 0.926 ± 0.003, y con las bandas crudas, 0.930 ± 0.001
(`notebooks/feature_engineering.ipynb`). Lo que se quiere saber es si una red convolucional se
comporta de otra manera. La métrica principal será el IoU en la banda de NDWI entre −0.1 y 0.1, y
el IoU global servirá de control.

### 3.5. M5: un evento nuevo para medir la generalización

Se revisó primero si las lluvias que afectan Piura y Tumbes desde el jueves 26 de noviembre de 2026
podían aportar datos. El 27 de noviembre todavía no había mapa de expertos: la API pública de
Copernicus EMS no registra ninguna activación en el Perú, y la última es la EMSR937, de Portugal,
del 20 de noviembre. Las páginas de UNOSAT, International Charter y ReliefWeb no respondieron, así
que no se pudieron revisar. Tampoco hay imágenes útiles, porque las teselas Sentinel-2 de ese día
están cubiertas de nubes entre el 95 % y el 100 %. Sin etiqueta, este evento no sirve para entrenar
ni para evaluar. Puede servir más adelante como caso de demostración de la aplicación, cuando haya
una imagen despejada, y se seguirá revisando cada semana.

Durante esa revisión apareció otro evento que sí puede usarse: la activación EMSR936, por la
inundación de Milagro, en la provincia del Guayas (Ecuador). Las lluvias de El Niño la provocaron
entre el 12 y el 14 de noviembre de 2026, en la misma costa del Pacífico y a unos 190 km de Tumbes.
Copernicus EMS publicó la delimitación del agua trazada sobre una imagen Sentinel-1 del 17 de
noviembre. El área de interés mide 188 km², y el agua observada, 28.1 km².

La única imagen Sentinel-2 útil es la del 16 de noviembre. Según la máscara de nubes s2cloudless,
está despejado el 22.4 % del área y el 66.3 % del agua que marcó EMS. Este último valor se midió
sobre el mapa de seguimiento del 18 de noviembre, cuyos polígonos casi coinciden con los del 17
(26.9 km² frente a 28.1 km²). Las tomas del 18, 21 y 26 de noviembre tienen como máximo un 3 % del
área despejada.

Las etiquetas se construirán con la misma receta que se usó para Perú 2017
(`scripts/build_peru_emsr2017.py`). Un píxel vale 1 si está dentro del agua de EMS y tiene
MNDWI > 0, y vale 0 si está fuera y tiene MNDWI ≤ 0. Se marca −1 cuando EMS y el índice no
coinciden, cuando hay nube gruesa o cuando falta el dato. Queda una decisión pendiente: el producto
de EMS no incluye una capa de agua permanente, así que habrá que elegir entre usar solo el agua
observada o sumarle el agua permanente de WorldCover.

Se calcula que saldrán unos diez recortes útiles. Es una estimación hecha a partir de la superficie
despejada, no una medición. Si quedan menos de cinco, el resultado se presentará solo de forma
cualitativa. EMSR936 será un conjunto de prueba externo, no de entrenamiento. Su uso quedará
registrado en `docs/METHODS_NOTES.md` antes de ver ningún resultado. Se evaluará una sola vez, al
final y con los modelos ya elegidos, igual que `peru-test` y `peru-2017-test`.

### 3.6. M6: IoU con y sin los recortes de etiqueta dudosa

Si parte del error medido en `peru-dev` se debe a la etiqueta, el IoU de esa partición subestima a
los modelos. Para estimar cuánto, se calculará el IoU con y sin los recortes que señala la regla de
`docs/peru_doubtful_chips.md`. Esa regla no depende de ningún modelo. El cálculo se hará igual para
los tres modelos, sin reetiquetar nada y sin modificar la versión 1 de los datos. No requiere
entrenar: bastan las predicciones en `peru-dev`, que pueden recuperarse del archivo en S3 o
generarse de nuevo en la misma instancia de RunPod.

### 3.7. M7: plan alternativo si los modelos no mejoran

Si al cerrar el día 5 del sprint ninguna de las acciones M1 a M4 cumple el criterio de adopción
(sección 4), se probará otra arquitectura y otro algoritmo. Ambas opciones son baratas y reutilizan
lo que ya existe.

**Otra arquitectura.** La U-Net del proyecto se construye con `SMPModelFactory` de TerraTorch, sobre
la librería `segmentation-models-pytorch`, con un codificador ResNet-34 (`configs/unet.yaml`). La
misma fábrica ofrece U-Net++ y DeepLabV3+. Cambiar de arquitectura es, entonces, cambiar una línea
de la configuración, con el mismo codificador, los mismos datos y el mismo protocolo. U-Net++ añade
conexiones densas entre el codificador y el decodificador, que podrían ayudar justo en los bordes.
DeepLabV3+ usa convoluciones dilatadas para ver más contexto sin perder resolución. Cada una se
entrenará con tres semillas.

**Otro algoritmo.** Se probarán dos opciones.

- Un ensamble que promedia las probabilidades de la U-Net y de TerraMind, ya entrenadas. Los dos
  modelos fallan de forma algo distinta, porque TerraMind pierde más en los bordes, y el promedio
  podría corregir parte de esos errores. No requiere entrenar, solo inferir.
- Un *gradient boosting* por píxel con sus hiperparámetros ajustados con Optuna. En la semana 5
  obtuvo 0.930 ± 0.001 en `peru-dev` con hiperparámetros fijos (`notebooks/feature_engineering.ipynb`).
  Corre en CPU, de modo que puede hacerse en la Mac sin gastar GPU.

Se aplicará el mismo criterio de adopción que al resto de las acciones.

## 4. Reglas para comparar y criterio de adopción

En cada comparación cambia una sola cosa; el código, las particiones y los datos son los mismos.
Las variantes se comparan primero con la semilla 0 y después se confirman con las semillas 0, 1 y 2.
Así se atiende la observación del profesor sobre trabajar con una semilla fija.

Todas las decisiones se toman con `peru-dev`. Las particiones de prueba (`peru-test`,
`peru-2017-test` y EMSR936) se evalúan una sola vez, al final.

Antes de comparar hace falta saber cuánto varía una misma corrida al repetirla. Por eso se
repetirán, con la semilla 0, la U-Net y TerraMind (bloque M0). Hasta ahora, esa variación solo se
midió con Sen1Floods11: 0.017 de IoU en la U-Net (`docs/EXPERIMENT_LOG.md`).

El criterio de adopción queda fijado desde ahora. Una variante se adopta solo si, con las tres
semillas, mejora la métrica principal de su acción más de lo que varía una corrida repetida (M0) y
más del doble de la desviación entre semillas, sin que el IoU global baje más que esa misma
cantidad.

Puede ocurrir que ninguna variante mejore. En ese caso se pasará al plan alternativo M7
(sección 3.7). Si tampoco mejora, eso también es un resultado y se informará como tal,
junto con lo que M6 diga sobre el límite que impone la calidad de las etiquetas. Además, el IoU de
las 30 pruebas de M1 está elegido con `peru-dev` y por eso es optimista: sirve para ordenar
configuraciones, no como medida final.

## 5. Presupuesto en RunPod

El cálculo supone una RTX 4090 Secure Cloud a 0.89 USD por hora, el precio que se consultó el
13 de octubre de 2026 y que habrá que volver a revisar antes de alquilar. En octubre, cada corrida
con datos del Perú tomó entre 22 y 35 minutos (`docs/EXPERIMENT_LOG.md`, 13 y 14 de octubre). Para
la cota superior se toman 35 minutos por corrida.

| Bloque | Corridas | Horas (cota superior) | USD (cota superior) |
|---|---|---|---|
| M0: repetición con semilla 0 (U-Net y TerraMind) | 2 | 1.2 | 1.0 |
| M1: búsqueda (20 U-Net y 10 TerraMind) | 30 | 17.5 | 15.6 |
| M1: confirmación (3 mejores × 2 modelos × semillas 1 y 2) | 12 | 7.0 | 6.2 |
| M2: rama de alta resolución (TerraMind y Prithvi, 3 semillas) | 6 | 3.5 | 3.1 |
| M3: U-Net con `peru-train` depurado (3 semillas) | 3 | 1.8 | 1.6 |
| M4: U-Net con índices (3 semillas) | 3 | 1.8 | 1.6 |
| M5 y M6: solo inferencia | — | 0.5 | 0.4 |
| Preparación de la instancia, carga de datos y tiempo inactivo | — | 3.0 | 2.7 |
| **Total del plan principal** | **56** | **36.3** | **≈ 32.3** |
| M7, solo si nada mejora: U-Net++ y DeepLabV3+ (3 semillas cada una) | 6 | 3.5 | 3.1 |
| M7, solo si nada mejora: ensamble (solo inferencia) | — | 0.3 | 0.3 |
| M7, solo si nada mejora: *gradient boosting* con Optuna | — | — | 0 (CPU, en la Mac) |

El gasto real debería ser menor, porque la poda corta antes las pruebas que van mal. Si se ahorrara
la mitad del tiempo de búsqueda de M1, el plan principal bajaría a unas 27.5 horas, cerca de
24.5 USD. Es solo un supuesto: no se sabe de antemano cuántas pruebas se podarán.

El tope es de 35 USD. Si se activara M7, el plan principal más M7 llegaría como máximo a unos
35.7 USD. Ese caso solo se da si nada funciona y, con la poda, el gasto real quedaría por debajo
del tope. Si antes de las confirmaciones de M1 ya se gastó el 70 % del tope, se recortará la
búsqueda de TerraMind para que M7 tenga presupuesto. Si M2 no resulta viable, su presupuesto pasará
a la pérdida ponderada en el borde. Como referencia, el proyecto lleva gastados 34.11 USD en RunPod
(`docs/METHODS_NOTES.md`, corrección del 12 de noviembre de 2026).

## 6. Calendario

El sprint dura una semana. Las 36 horas de GPU del plan principal caben en ese plazo si la instancia
trabaja también de noche y se corren dos entrenamientos a la vez en la RTX 4090, como ya se hizo
en octubre con la U-Net y TerraMind (`docs/EXPERIMENT_LOG.md`, 15 de octubre). Mientras la GPU
entrena, el trabajo que solo usa CPU se hace en la Mac.

| Día | En la GPU (RunPod) | En la Mac y redacción |
|---|---|---|
| 1 | Preparar la instancia y subir los datos. M0: repetir la semilla 0 de la U-Net y TerraMind. Generar las predicciones de `peru-dev` para M6. | Agregar Optuna al proyecto. Comprobar si M2 se puede montar en TerraTorch. Preparar la lista de recortes de M3 y la configuración de M4. |
| 2 | Búsqueda M1 con la U-Net (20 pruebas), que sigue durante la noche. | Construir los recortes de EMSR936. Calcular M6. |
| 3 | Búsqueda M1 con TerraMind (10 pruebas). En paralelo, M3 y M4 (tres semillas cada una). | Revisar los resultados de M0 y de la búsqueda con la U-Net. |
| 4 | Confirmar las tres mejores configuraciones de M1 con las semillas 1 y 2. M2 (o la pérdida ponderada en el borde, si M2 no fue viable). | Ir armando las tablas y gráficos de M1. |
| 5 | Terminar las corridas pendientes. | Aplicar el criterio de adopción a M1–M4. Si nada lo cumple, preparar M7. |
| 6 | Si hace falta, M7: U-Net++, DeepLabV3+ y el ensamble. Evaluación única en `peru-test`, `peru-2017-test` y EMSR936. Apagar la instancia. | Si hace falta, el *gradient boosting* de M7 con Optuna. |
| 7 | — | Redactar los resultados y actualizar `docs/EXPERIMENT_LOG.md` y `docs/METHODS_NOTES.md`. Preparar la presentación. |

Si el tiempo no alcanza, el orden de prioridad es M1, M3 y M4, M6, M5 y, al final, M2. M2 es la
acción con más riesgo, porque puede requerir código nuevo. Si no se completa, pasa al sprint
siguiente. La versión de 16 recortes de M3 solo se corre si queda tiempo.

## 7. Riesgos

| Riesgo | Consecuencia | Qué se hará |
|---|---|---|
| Ninguna variante supera la variación entre corridas. | No habrá mejora que informar. | Se activa M7 (otra arquitectura y otro algoritmo). Si tampoco mejora, se informa como resultado; M6 ayuda a explicar el límite. |
| Al depurar `peru-train` se retira agua difícil pero bien etiquetada. | El modelo podría empeorar en el agua de bajo contraste. | La regla solo actúa sobre manchas grandes con un desacuerdo claro, y se controla el IoU en la banda de bajo contraste. |
| La rama de alta resolución no se puede montar en TerraTorch. | M2 se retrasa. | Se comprueba el día 1; si no se puede, se usa la pérdida ponderada en el borde. |
| EMSR936 deja pocos recortes útiles. | La prueba externa pierde fuerza. | Con menos de cinco recortes, el resultado se presenta solo de forma cualitativa. |
| La imagen (16 de noviembre) y la etiqueta (17 de noviembre) tienen un día de diferencia. | Puede haber ruido en la etiqueta. | La receta ya excluye (−1) los píxeles donde EMS y el MNDWI no coinciden. |
| Una semana no alcanza para todo. | Quedan acciones sin terminar. | Se sigue el orden de prioridad de la sección 6; lo que falte pasa al sprint siguiente. |
| La Mac con macOS 13 no puede instalar la versión de PyTorch del proyecto. | No se puede entrenar en local. | Todo el entrenamiento se hace en RunPod. |
