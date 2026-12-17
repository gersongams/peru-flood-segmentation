---
title: "Último sprint: ablación de componentes y análisis por segmentos"
author:
  - Gerson Andre Garrido Mansilla
  - Renzo Elvis Cerron Tome
date: 2026-12-11
lang: es
---

# Último sprint (semanas 13 y 14): ablación de componentes y análisis por segmentos

**Proyecto de tesis.** Segmentación de áreas inundadas en imágenes Sentinel-2 del Perú con modelos
fundacionales geoespaciales. Maestría en Ciencias con mención en Inteligencia Artificial, UNI.

**Estado al 17 de diciembre de 2026: experimentos terminados.** Las 18 corridas se completaron.

**Resumen.**
- **M2 (rama a resolución completa) se adopta** en TerraMind y en Prithvi: +0.017 de IoU en los
  dos.
- **M4 (índices de agua como canales) no se adopta.**
- **La nueva mejor configuración en `peru-dev` es TerraMind v1-B con la rama: 0.9459 ± 0.0014.**

Los resultados están en las secciones 4.5 y 4.6, y las conclusiones en la sección 5. Las secciones
1 a 4.3 describen el diseño tal como se registró antes de correr los experimentos.

## 1. Qué experimento se eligió y por qué

El catálogo del sprint sugiere, para visión computacional, una **ablación de componentes** como
experimento obligatorio. También ofrece el **análisis por segmentos** ("separar resultados por
tamaño de objeto, clase o escena") para ver dónde se concentra el error. Se eligieron dos
ablaciones, y cada una se analiza por segmentos:

| Acción | Familia del catálogo | Qué se cambia | Pregunta |
|---|---|---|---|
| **M4** | Ablación (atributos derivados) + análisis por segmentos | La U-Net recibe dos canales más: los índices de agua MNDWI y NDWI | ¿Darle los índices de forma explícita mejora el agua de bajo contraste? |
| **M2** | Ablación (rama o bloque propuesto) + análisis por segmentos | TerraMind y Prithvi reciben una rama convolucional a resolución completa | ¿Pierden los modelos fundacionales en los bordes del agua porque su decodificador trabaja a baja resolución? |

Las dos acciones salen del plan de mejora de la semana 11 ([`plan_mejora_sprint.md`](plan_mejora_sprint.md)).
Cada una ataca un tipo de error que ya se midió. Se aplica la regla del catálogo: se cambia un
solo componente, todo lo demás queda igual y se reentrena con tres semillas.

## 2. Punto de partida: la mejor configuración estable

La mejor configuración estable al cierre del sprint anterior es la **U-Net entrenada solo con datos
del Perú** (`peru-train`). La tabla da el IoU de agua en `peru-dev`, como media ± desviación
estándar de tres semillas ([`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md), corridas del 13 y 14 de octubre
de 2026):

| Modelo | IoU de agua en `peru-dev` |
|---|---|
| **U-Net (referencia)** | **0.9415 ± 0.0019** |
| TerraMind v1-B | 0.9265 ± 0.0025 |
| Prithvi-EO-2.0 300M | 0.9218 ± 0.0007 |

**Lo que dejó el sprint anterior (M1, búsqueda bayesiana con Optuna;
[`m1_hallazgos.md`](m1_hallazgos.md), rama `avance-sem12-busqueda-bayesiana`).**
- La búsqueda no encontró una configuración mejor. La mejor dio 0.9395 ± 0.0017 con tres
  semillas, y la U-Net conserva sus hiperparámetros.
- **Repetir la misma corrida, con la misma configuración y la misma semilla, cambia el IoU hasta
  en 0.0047.** Esta cifra fija el umbral de este sprint: una diferencia menor que 0.0047 no se
  puede leer como una mejora.

## 3. Resultados preliminares ya medidos

### 3.1. Dónde fallan los modelos (análisis por segmentos de `peru-dev`)

Fuente: [`failure_analysis_dev.md`](failure_analysis_dev.md); tres semillas por modelo.

| Segmento | Tamaño | U-Net | TerraMind | Prithvi |
|---|---|---|---|---|
| Franja de 1 px en el borde del agua: IoU | 2.9 % de los píxeles | 0.740 ± 0.007 | 0.667 ± 0.007 | 0.631 ± 0.009 |
| Franja de 1 px en el borde: parte del error total | — | 58.6 % | 62.8 % | 66.3 % |
| Cuerpos de agua menores de 1 ha: *recall* | 37,799 px de agua | 58.0 % | 46.0 % | 44.9 % |
| Agua de bajo contraste (NDWI entre −0.1 y 0.1): IoU | 257,351 px de agua | 0.531 ± 0.007 | 0.474 ± 0.016 | 0.452 ± 0.006 |

![Error por segmento y modelo](figs/sprint13/fig_segmentos_error.png)

*Figura 1. IoU o recall por segmento en `peru-dev` (media ± desviación estándar de 3 semillas; mismos
valores de la tabla). En el conjunto completo (panel derecho) los tres modelos quedan cerca. Las
diferencias aparecen en los segmentos difíciles, sobre todo en la franja del borde.*

La Figura 2 muestra qué es cada segmento en un recorte real de `peru-dev`.

![Ejemplo de segmentos en un recorte](figs/sprint13/fig_ejemplo_segmentos.png)

*Figura 2. Recorte `2023-03-22_E542720_N9344000`.
- Izquierda: imagen en falso color.
- Centro: etiqueta.
- Derecha: segmentos calculados por `floodseg.slices`: franja de 1 px del borde (rosa), agua de
  bajo contraste (amarillo), cuerpos menores de 1 ha (morado) y resto del agua (celeste).

La franja del borde es delgada, pero en zonas con muchos canales recorre gran parte del agua.*

Lectura:
- La mayor parte del error está en una franja muy delgada alrededor del agua, y allí los modelos
  fundacionales pierden más que la U-Net.
- Lejos de los bordes, los tres modelos quedan muy cerca entre sí.
- El agua turbia o somera (bajo contraste) es difícil para todos.
- Una parte de los errores son, en realidad, errores de la etiqueta: los 10 recortes con más
  errores reúnen el 32 % del total.

### 3.2. Un mecanismo que explica la desventaja en los bordes

Se leyó el código de TerraTorch 1.2.13, la librería con la que se construyen los modelos. En los
modelos fundacionales, el decodificador `UNetDecoder` (canales [512, 256, 128, 64]) **termina a 1/4
de la resolución de entrada**: 128 × 128 píxeles para un recorte de 512 × 512. La predicción se
amplía luego ×4 por interpolación bilineal. La U-Net, en cambio, decodifica hasta la resolución
completa.

![Resolución del decodificador y rama M2](figs/sprint13/fig_resolucion_m2.png)

*Figura 3. Resoluciones a las que cada modelo forma mapas de características en el decodificador.
- La U-Net llega a la resolución completa (1/1).
- TerraMind y Prithvi se detienen en 1/4; el último paso es una ampliación ×4 sin parámetros.
- La rama de M2 (amarillo) agrega mapas aprendidos a 1/2 y 1/1 a partir de la imagen de entrada.*

Esto da una explicación concreta de que los modelos fundacionales pierdan precisamente en la
franja del borde. Es una lectura del código, no una medición. M2 la pone a prueba.

### 3.3. Infraestructura de análisis por segmentos, ya validada

Se escribió un procedimiento reutilizable de análisis por segmentos que sirve para cualquier
corrida:
- [`slice_counts.py`](../scripts/slice_counts.py) convierte las predicciones de una corrida en
  conteos de aciertos y errores por recorte y por segmento.
- [`slice_report.py`](../scripts/slice_report.py) compara una variante con su referencia, con
  intervalos de confianza de 95 % obtenidos por *bootstrap* de recortes.

Antes de usarlo con modelos reales se comprobó con datos sintéticos
([`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md), 11 de diciembre):

| Comprobación | Resultado |
|---|---|
| Predicción perfecta en los 174 recortes de `peru-dev` | IoU 1.0000 |
| Los segmentos reproducen los conteos de píxeles del análisis de octubre | Agua por banda de NDWI: 36,034 / 85,409 / 171,942 / 893,962 / 3,700,291 px; agua de bajo contraste 257,351 px; franja del borde 2.9 % de los píxeles. Coinciden exactamente |
| Dos grupos con el mismo nivel de ruido | Diferencia +0.0000, IC 95 % [−0.0002, +0.0003]: contiene el cero |
| Un grupo con el doble de ruido | Diferencia −0.1101, IC 95 % [−0.1310, −0.0949]: excluye el cero |
| Pruebas automáticas | 10 pruebas pasan |

Los segmentos son:
- distancia al borde del agua;
- tamaño del cuerpo de agua;
- contraste (NDWI);
- distancia a nube gruesa;
- fecha;
- calidad de la etiqueta;
- fracción de agua del recorte.

### 3.4. Estadísticas de los índices para M4

Se calcularon solo con `peru-train` (753 recortes, 197,394,432 píxeles), para no filtrar
información de `peru-dev`. Archivo: `configs/stats/peru_train_indices.json`.

| Índice | Media | Desviación estándar |
|---|---|---|
| MNDWI = (B03 − B11)/(B03 + B11) | −0.0785 | 0.2038 |
| NDWI = (B03 − B08)/(B03 + B08) | −0.1591 | 0.1841 |

## 4. Experimentos en RunPod

### 4.1. Variantes

| Variante | Referencia | Único cambio |
|---|---|---|
| `unet_indices` (M4) | U-Net | 15 canales de entrada: las 13 bandas más MNDWI y NDWI. Los índices se calculan de las bandas originales antes de normalizar |
| `terramind_hires` (M2) | TerraMind v1-B | Rama convolucional poco profunda sobre la imagen de entrada, con mapas a resolución 1, 1/2 y 1/4, que se une al decodificador al subir de 1/4 a la resolución completa |
| `prithvi_hires` (M2) | Prithvi-EO-2.0 300M | La misma rama, sobre las 6 bandas que recibe Prithvi |

Todo lo demás queda igual en cada par:
- datos y particiones;
- pérdida Dice;
- AdamW con la misma tasa de aprendizaje;
- tamaño de lote;
- aumento D4;
- parada temprana con paciencia de 20 épocas;
- tope de 100 épocas;
- precisión mixta en GPU.

**Trabajo previo relacionado.** Prithvi-CAFE (Kaushik, Maurya y Tellman, 2026) ya combina Prithvi
con una rama convolucional para mapear inundaciones. Aquí la rama no se presenta como una
arquitectura nueva, sino como una ablación controlada de la resolución.

**Alternativas descartadas.**
- M2 con el decodificador UperNet: en este proyecto trabaja a 1/16 de la resolución.
- M2 duplicando el tamaño de la entrada: cuadruplica los *tokens*.
- M4 en los modelos fundacionales: los canales extra no encajan en su capa de entrada
  preentrenada.

### 4.2. Corridas

18 entrenamientos en una RTX 4090 (RunPod Secure Cloud, 0.89 USD/h), dos a la vez:

```
 carril 1 (variantes)          carril 2 (referencias, misma instancia y mismo código)
 unet_indices      semillas 0,1,2   ref U-Net       semillas 0,1,2
 terramind_hires   semillas 0,1,2   ref TerraMind   semillas 0,1,2
 prithvi_hires     semillas 0,1,2   ref Prithvi     semillas 0,1,2
```

**Por qué se reentrenan también las referencias.**
- Las predicciones de octubre no están disponibles en el equipo de trabajo actual.
- M1 mostró que una misma corrida varía hasta 0.0047 al repetirse. Entrenar variante y referencia
  en la misma instancia y con el mismo código elimina esa fuente de diferencia.
- El IoU de las nuevas referencias se informará junto al de octubre (sección 2) como comprobación.

**Cada corrida hace tres pasos:**
1. entrena con `peru-train` y elige la mejor época con `peru-dev`;
2. guarda las predicciones de `peru-dev`;
3. calcula los conteos por segmento y comprueba que el IoU de los conteos coincide con el IoU
   registrado por el entrenamiento.

![Flujo de cada corrida](figs/sprint13/fig_flujo_experimento.png)

*Figura 4. Qué hace cada corrida en RunPod y qué se hace después con sus conteos.*

Antes de la cola completa se hace una prueba de 2 épocas de cada variante.

**Presupuesto y costo real.**
- El cálculo inicial era de unas 7 horas de GPU y entre 7 y 8 USD.
- El gasto real fue de **≈ 22 USD**. La cifra sale de los saldos de la cuenta antes y después:
  15.00 → 1.91 USD, y luego 51.01 → 41.97 USD tras una recarga. Incluye el almacenamiento de las
  instancias detenidas.
- La diferencia se debe a problemas de infraestructura, no de los modelos
  ([`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) y [`METHODS_NOTES.md`](METHODS_NOTES.md),
  12–16 de diciembre):
  - una instancia tenía la CPU limitada y era 6 veces más lenta (sus corridas se descartaron);
  - el volumen de 40 GB se llenó con puntos de control viejos y se perdieron corridas;
  - una instancia detenida no pudo reiniciarse por falta de GPU libre.
- Lo que se cambió para evitarlo:
  - la cola guarda los datos y los resultados en el volumen y retoma una corrida desde su último
    punto de control;
  - copia cada corrida al volumen borrando los puntos de control viejos;
  - la instancia se apaga sola al terminar.

### 4.3. Cómo se decidirá

La regla quedó escrita antes de ver ningún resultado ([`METHODS_NOTES.md`](METHODS_NOTES.md),
11 de diciembre de 2026).

- **Decide el IoU de agua global en `peru-dev`.** Una variante se adopta solo si su media de tres
  semillas supera a la de su referencia en más de máx(0.0047; 2 × la mayor desviación estándar
  entre semillas de los dos grupos).
- **Los segmentos explican; no deciden.** Cada acción tiene declarados de antemano los segmentos
  que deberían moverse si la hipótesis es cierta:

| Acción | Segmentos explicativos | Qué se esperaría si la hipótesis es cierta |
|---|---|---|
| M4 | IoU en el agua de bajo contraste; *recall* por banda de NDWI | Sube el bajo contraste |
| M2 | IoU en la franja de 1 px del borde; *recall* en cuerpos < 1 ha; IoU sin la franja del borde; IoU a más de 10 px del borde (control) | Sube el borde y los cuerpos pequeños; lejos del borde no cambia |

- Cada diferencia se informa con su intervalo de confianza de 95 % por *bootstrap* de recortes
  (2,000 remuestreos). Así se tiene en cuenta que los píxeles de un segmento se concentran en
  pocos recortes.
- Todas las tablas se repiten sin los 8 recortes de `peru-dev` cuya etiqueta es dudosa.
- **Ninguna partición de prueba se usa.** Las particiones de prueba se evaluaron una sola vez en
  octubre.
- Un resultado nulo o negativo se informa como tal.

### 4.4. Resultados: resumen

| Comparación | Referencia | Variante | Diferencia [IC 95 %] | ¿Se adopta? |
|---|---|---|---|---|
| M4: U-Net + índices | 0.9389 ± 0.0007 | 0.9383 ± 0.0019 | −0.0007 [−0.0045; +0.0020] | **No** |
| M2: TerraMind + rama | 0.9287 ± 0.0006 | 0.9459 ± 0.0014 | +0.0172 [+0.0145; +0.0206] | **Sí** |
| M2: Prithvi + rama | 0.9218 ± 0.0029 | 0.9389 ± 0.0006 | +0.0171 [+0.0139; +0.0210] | **Sí** |

Además:
- una tabla por segmento para cada comparación;
- una figura con las diferencias de los segmentos explicativos;
- la comparación de los modelos fundacionales con rama frente a la U-Net en la franja del borde
  (¿se cierra la brecha?).

### 4.5. Resultado de M4: los índices no mejoran la U-Net

Las seis corridas terminaron: U-Net con índices y U-Net de referencia, semillas 0, 1 y 2, en la
misma instancia y con el mismo código. En cada corrida, el IoU calculado con los conteos coincidió
con el IoU registrado por el entrenamiento. Reporte completo: `outputs/sprint13/report/m4/`; copia
de la tabla en [`figs/sprint13/m4_report.csv`](figs/sprint13/m4_report.csv).

- **Decisión.** El IoU global baja 0.0007, con un IC 95 % de [−0.0045; +0.0020]. La regla exigía
  una mejora mayor que 0.0047, así que **M4 no se adopta**. Sin los 8 recortes dudosos, la
  conclusión es la misma: −0.0011, IC [−0.0051; +0.0017].
- **Segmento objetivo.** En el agua de bajo contraste (NDWI entre −0.1 y 0.1), el IoU pasa de
  0.520 a 0.517, con un IC [−0.030; +0.017]. No hay un cambio medible justo donde se esperaba
  que M4 ayudara.
- **Lo que sí cambia.** Los índices desplazan *qué* agua encuentra el modelo:
  - el *recall* sube 0.035 (IC [+0.010; +0.075]) en el agua de NDWI muy bajo (< −0.1), que es el
    0.8 % del agua de `peru-dev`;
  - baja cerca de 0.009 en el agua de NDWI entre 0.1 y 0.3;
  - el efecto neto es nulo.

  Como se miran cinco segmentos explicativos, este patrón se presenta como algo por comprobar, no
  como un hallazgo.
- **Coherencia.** En la semana 5, los índices tampoco mejoraron al *gradient boosting*. Todo
  indica que la red convolucional ya calcula, a partir de las 13 bandas, lo que aportan MNDWI y
  NDWI.

![Diferencias por segmento en M4](figs/sprint13/m4_slices_delta.png)

*Figura 5. M4: diferencia entre la U-Net con índices y la U-Net de referencia en el IoU global y
en los segmentos explicativos, con su IC 95 % por *bootstrap* de recortes. En azul, todos los
recortes; en naranja, sin los recortes dudosos.*

**Comprobación de la referencia.** La U-Net de referencia reentrenada en la instancia del sprint
quedó algo por debajo de las corridas de octubre:
- IoU global 0.9389 frente a 0.9415. La diferencia, −0.0026, está dentro de la variación entre
  corridas repetidas (0.0047).
- Franja del borde 0.729 frente a 0.740.
- Bajo contraste 0.520 frente a 0.531.

La comparación usa la referencia de la misma instancia, así que las dos partes comparten
instancia, código y carga de datos.

### 4.6. Resultado de M2: la rama de alta resolución se adopta en los dos modelos fundacionales

Las doce corridas terminaron: variante y referencia de TerraMind y de Prithvi, con tres semillas
cada una. En todas, el IoU de los conteos coincidió con el IoU registrado. Reportes:
`outputs/sprint13/report/m2_terramind/` y `m2_prithvi/`; copias de las tablas en
`figs/sprint13/m2_*_report.csv`.

**Decisión.** La rama sube el IoU global en +0.017 en los dos modelos, muy por encima del umbral:

| Modelo | Referencia | Con la rama | Diferencia [IC 95 %] | Umbral | Sin recortes dudosos |
|---|---|---|---|---|---|
| TerraMind v1-B | 0.9287 ± 0.0006 | 0.9459 ± 0.0014 | +0.0172 [+0.0145; +0.0206] | 0.0047 | +0.0173 [+0.0145; +0.0211] |
| Prithvi-EO-2.0 300M | 0.9218 ± 0.0029 | 0.9389 ± 0.0006 | +0.0171 [+0.0139; +0.0210] | 0.0057 | +0.0180 [+0.0149; +0.0219] |

**Los segmentos confirman la hipótesis tal como se registró.** La mejora aparece donde la resolución
importa y no aparece donde no importa:
- **Franja de 1 px del borde.** El IoU sube +0.107 en TerraMind (0.673 → 0.781) y +0.112 en Prithvi
  (0.633 → 0.745).
- **Cuerpos de agua menores de 1 ha.** El *recall* sube +0.197 (0.481 → 0.678) y +0.194
  (0.426 → 0.621).
- **Control: a más de 10 px del borde.** No hay cambio: −0.0002 y −0.0016, con intervalos que
  contienen el cero.
- **IoU sin la franja del borde.** Prácticamente igual: +0.0006 en TerraMind y −0.0019 en Prithvi.

Si la rama solo agregara capacidad al modelo, se esperaría una mejora también lejos de los bordes.
No la hay. El patrón corresponde a lo que la rama cambia: reemplaza la ampliación ×4 sin aprender
por mapas aprendidos a resolución completa.

![Diferencias por segmento en M2 con TerraMind](figs/sprint13/m2_terramind_slices_delta.png)

*Figura 6. M2 con TerraMind: diferencia entre el modelo con rama y su referencia, con su IC 95 %.
La mejora se concentra en la franja del borde y en los cuerpos pequeños; lejos del borde no cambia
nada. Prithvi muestra el mismo patrón (`figs/sprint13/m2_prithvi_slices_delta.png`).*

**¿Se cierra la brecha con la U-Net?** Esta comparación es descriptiva y no decide nada, porque son
modelos distintos. La U-Net de referencia, entrenada en la misma instancia, obtuvo 0.9389 ± 0.0007:

| Frente a la U-Net | IoU global | Franja del borde | *Recall* < 1 ha | IoU a ≥ 1.5 px del borde |
|---|---|---|---|---|
| TerraMind (referencia) | −0.0102 [−0.0141; −0.0067] | −0.056 | −0.082 | −0.0009 [−0.0050; +0.0031] |
| TerraMind + rama | **+0.0070 [+0.0043; +0.0104]** | +0.052 | +0.115 | −0.0003 |
| Prithvi + rama | −0.0001 [−0.0030; +0.0023] | +0.016 | +0.058 | −0.0029 |

- Sin la rama, TerraMind perdía frente a la U-Net casi solo en los bordes y en los cuerpos
  pequeños. Lejos del borde, los dos son iguales.
- Con la rama, **TerraMind supera a la U-Net**.
- Prithvi con la rama la iguala.

La ventaja de la U-Net en este proyecto venía de la resolución de salida, no del codificador.

![Resultados del sprint por segmento](figs/sprint13/fig_resultados_sprint13.png)

*Figura 7. Las seis configuraciones del sprint, entrenadas en la misma instancia con tres semillas:
IoU global, franja del borde, cuerpos menores de 1 ha e IoU sin la franja del borde. Las barras
rayadas son las variantes. Los ejes están recortados para que se vean las diferencias.*

## 5. Conclusiones del sprint

1. **M2 funciona y explica la diferencia principal entre modelos.** Agregar una rama a resolución
   completa sube el IoU de TerraMind y de Prithvi en +0.017. La mejora está casi entera en la
   franja del borde (+0.11) y en los cuerpos menores de 1 ha (+0.19), y nada cambia lejos del borde.
2. **La nueva mejor configuración en `peru-dev` es TerraMind v1-B con la rama: 0.9459 ± 0.0014.**
   Supera a la U-Net de la misma instancia por +0.0070 [+0.0043; +0.0104].
3. **M4 no aporta.** Los índices MNDWI y NDWI no mejoran la U-Net ni el agua de bajo contraste a
   la que apuntaban. Es un resultado negativo, coherente con la semana 5.
4. **Aprendizaje operativo.** El costo y el tiempo dependieron más de la máquina que del modelo:
   - una instancia con CPU limitada era 6 veces más lenta;
   - un volumen lleno hizo perder resultados.

   Las correcciones quedaron en el código de la cola y en `METHODS_NOTES.md` (12 de diciembre).

**Lo que queda por decidir (autores).**
- **Prueba.** Evaluar la nueva configuración en `peru-test` y `peru-2017-test` sería un segundo uso
  de esas particiones, que ya se evaluaron una vez en octubre. Si se hace, hay que declararlo así.
- **Sistema.** Cambiar el modelo desplegado (sección 7) requiere medir antes el tiempo por tesela,
  porque TerraMind es más pesado que la U-Net.

## 6. Limitaciones conocidas

- **Etiquetas.** El agua de bajo contraste es justo donde las etiquetas de UNOSAT son menos
  fiables. Una mejora en ese segmento puede significar "coincide más con una etiqueta dudosa".
  Por eso se repite todo sin los recortes dudosos.
- **Un solo conjunto de desarrollo.** `peru-dev` tiene 174 recortes de un evento (2023), y las
  conclusiones de este sprint se limitan a él.
- **Hiperparámetros.** Las variantes usan los de su referencia, sin ajuste propio. Es lo que
  pide una ablación, pero podría subestimar a la variante.
- **Falta un control de M2.** La rama agrega parámetros, y en Prithvi también reemplaza una capa
  de la cabeza. El patrón por segmentos apunta a la resolución, pero no se corrió el control
  "rama sola", es decir, la red convolucional de la rama sin el modelo fundacional.
- **Dos instancias.** Algunas corridas se hicieron en una instancia y otras en otra, con el mismo
  código de modelo y de datos. Una corrida de referencia de la U-Net (semilla 2) se retomó en otra
  máquina desde su punto de control de la época 32.
- **Trabajo previo.** Prithvi-CAFE (2026) ya combina Prithvi con una rama convolucional. El aporte
  aquí es la ablación controlada y la evidencia por segmentos, no la arquitectura.

## 7. Plan de despliegue mínimo (semana 14)

El sistema ya existe como prototipo ([`NEXT_STEPS.md`](NEXT_STEPS.md)):
- un servidor de inferencia (`src/floodseg/system/`, FastAPI);
- una aplicación web (`app/`).

Procesa una tesela Sentinel-2 completa:
- descarga del producto L1C;
- inferencia por recortes;
- mosaico;
- capa de referencia;
- exportación.

| Paso | Contenido | Estado |
|---|---|---|
| Modelo desplegado | Hoy, U-Net entrenada con datos del Perú (decisión del 18 de octubre). Candidato tras este sprint: TerraMind v1-B con la rama (mejor en `peru-dev`). Para cambiarlo hay que medir antes su tiempo por tesela, porque es más pesado, y decidir si se evalúa en prueba | Decisión pendiente |
| Empaquetado | Imagen de contenedor con el entorno bloqueado (`uv.lock`), el punto de control y la configuración congelada (`configs/frozen.yaml`) | Por hacer |
| Ejecución | Servidor: `uv run uvicorn floodseg.system.server:app --port 8000`. Interfaz: `cd app && pnpm dev` | Funciona en local |
| Medición | Tiempo por tesela según el protocolo fijado antes de medir ([`system_evaluation_protocol.md`](system_evaluation_protocol.md)): 6 teselas × 3 repeticiones; criterio, mediana ≤ 15 min por tesela | Por medir |
| Monitoreo mínimo | Registro de cada análisis (tesela, fecha, modelo, commit, tiempos) y verificación de los requisitos RF1–RF7 | Parcial |

Todavía no hay tiempos medidos del sistema completo. Se informarán solo después de aplicar el
protocolo.

## 8. Código y evidencia

- Rama: `avance-sem13-ablacion-slicing`. Diseño completo: cambio OpenSpec
  `openspec/changes/sprint13-ablation-slicing/`.
- Segmentos:
  - [`src/floodseg/slices.py`](../src/floodseg/slices.py);
  - [`scripts/slice_counts.py`](../scripts/slice_counts.py);
  - [`scripts/slice_report.py`](../scripts/slice_report.py).
- M4:
  - [`src/floodseg/transforms.py`](../src/floodseg/transforms.py);
  - [`configs/variants/unet_indices.yaml`](../configs/variants/unet_indices.yaml);
  - [`scripts/index_stats.py`](../scripts/index_stats.py).
- M2:
  - [`src/floodseg/hires.py`](../src/floodseg/hires.py);
  - [`configs/variants/terramind_hires.yaml`](../configs/variants/terramind_hires.yaml);
  - [`configs/variants/prithvi_hires.yaml`](../configs/variants/prithvi_hires.yaml).
- Cola en RunPod: [`scripts/cloud/run_sprint13.sh`](../scripts/cloud/run_sprint13.sh).
- Figuras de este documento: [`scripts/figures/fig_sprint13.py`](../scripts/figures/fig_sprint13.py)
  → `docs/figs/sprint13/`.
- Pruebas: `tests/test_slices.py`, `tests/test_transforms.py`, `tests/test_hires.py`.
- Reportes por segmento: `outputs/sprint13/report/` (M4, M2-TerraMind, M2-Prithvi y las
  comparaciones con la U-Net). Copias de las tablas y figuras en `docs/figs/sprint13/`.
- Registro de la cola (todas las corridas, con su hora y su IoU): `outputs/sprint13/queue.txt`.
- Registro de corridas: [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md), entrada del 11 al 16 de
  diciembre, con las cuatro instancias usadas. Decisiones y métodos:
  [`METHODS_NOTES.md`](METHODS_NOTES.md), entradas del 11, 12, 16 y 17 de diciembre de 2026.
- Instancias de RunPod (RTX 4090, Secure Cloud):
  - `fwi5wcjmn8ymwj` (US-IL-1, descartada por lenta);
  - `2hlsi10opwelsr` (EUR-IS-2, 8 corridas);
  - `ev1x333elgpfdk` (US-NC-1, 10 corridas).
