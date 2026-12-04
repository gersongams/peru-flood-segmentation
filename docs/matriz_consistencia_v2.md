# Matriz de consistencia, versión 2

PDF (2 páginas): [`entregables/matriz_consistencia/matriz_consistencia_v2.pdf`](../entregables/matriz_consistencia/matriz_consistencia_v2.pdf)
· fuente LaTeX: `entregables/matriz_consistencia/matriz_consistencia_v2.tex`
(`latexmk -xelatex matriz_consistencia_v2.tex`).

Esta versión reorganiza la matriz de la semana 7 ([`matriz_consistencia.md`](matriz_consistencia.md))
según los dos materiales del curso: la *Guía para formular objetivos, hipótesis y variables de
investigación* y las diapositivas *Matriz de consistencia y variables en proyectos de IA*
(sesión 10). Las hipótesis conservan su dirección y sus criterios; solo se separan en enunciados
de una idea. El Capítulo I y los Anexos 1 y 2 de la tesis todavía tienen la versión anterior.

## 1. Matriz

| Nivel y pregunta | Objetivo | Hipótesis de investigación | Variables | Indicador y criterio |
|---|---|---|---|---|
| **General.** ¿En qué medida un sistema basado en modelos de segmentación profunda genera mapas confiables de la extensión del agua y de su incertidumbre en la costa norte del Perú, a partir de imágenes Sentinel-2, aun cuando no se dispone de datos etiquetados del Perú para entrenar los modelos? | **OG.** Desarrollar un sistema de análisis satelital de inundaciones para el Perú, basado en modelos de segmentación profunda, que genere mapas confiables de la extensión del agua y de su incertidumbre a partir de imágenes Sentinel-2. | **HG.** Los modelos fundacionales geoespaciales pierden menos IoU de agua que la U-Net al pasar de Sen1Floods11 al Perú. La adaptación de dominio aumenta el IoU de agua en el Perú. La calibración reduce el ECE. El sistema procesa una escena en 15 minutos o menos. | **VI:** configuración del modelo del sistema (arquitectura, adaptación de dominio y tratamiento de la incertidumbre). **VD:** confiabilidad de los mapas, con tres dimensiones: exactitud, calibración y oportunidad. | Criterio conjunto, fijado de antemano: la HG se respalda solo si se respaldan la HE1, la HE2, la HE3 y la HE4, cada una con su propio indicador. Si se respalda una parte, se informa como respaldo parcial y se indica cuál. |
| **Específico 1.** ¿Los modelos fundacionales geoespaciales pierden menos IoU de agua que la U-Net al pasar de Sen1Floods11 al Perú? | **OE1.** Comparar la caída de IoU de agua de Sen1Floods11 al Perú entre los modelos fundacionales geoespaciales (TerraMind v1-B y Prithvi-EO-2.0 300M) y la U-Net. | **HE1.** La caída de IoU de agua de Sen1Floods11 al Perú es menor en los modelos fundacionales geoespaciales que en la U-Net. | **VI:** arquitectura (U-Net; TerraMind v1-B; Prithvi-EO-2.0 300M). **VD:** caída de IoU de agua entre dominios. **Control:** entrenamiento solo con Sen1Floods11 (particiones oficiales); mismos recortes de prueba; normalización oficial de cada modelo; tres semillas. | *D* = caída de la U-Net − caída del modelo fundacional, donde caída = IoU de agua en la prueba de Sen1Floods11 − IoU de agua en la prueba del Perú 2023. Se respalda si el IC 95 % de *D* está por encima de cero, para cada modelo fundacional. |
| **Específico 2.** ¿La adaptación de dominio no supervisada aumenta el IoU de agua en el Perú? | **OE2.** Determinar el efecto de la adaptación de dominio no supervisada, sin datos etiquetados del Perú, sobre el IoU de agua en el Perú. | **HE2.** El modelo adaptado sin datos etiquetados del Perú obtiene un IoU de agua mayor en el Perú que el mismo modelo sin adaptar. | **VI:** adaptación de dominio (ninguna; igualación de histogramas; FDA; AdaBN). **VD:** IoU de agua en el Perú. **Control:** misma arquitectura y mismo entrenamiento de origen en cada comparación; mismos recortes de prueba; configuración elegida en validación y congelada antes de la prueba. | Diferencia pareada de IoU de agua (adaptado − sin adaptar) en la prueba del Perú 2023 (172 recortes) y en la del evento de 2017 (101 recortes). Se respalda si el IC 95 % está por encima de cero. |
| **Específico 3.** ¿El escalado de temperatura y el ensamble reducen el error de calibración de las probabilidades en el Perú? | **OE3.** Determinar el efecto del escalado de temperatura y del ensamble de tres semillas sobre el error de calibración de las probabilidades de agua en el Perú. | **HE3.** Las probabilidades con escalado de temperatura o con ensamble tienen un ECE menor en el Perú que las probabilidades sin calibrar. | **VI:** tratamiento de la incertidumbre (sin calibrar; escalado de temperatura; ensamble). **VD:** error de calibración. **Control:** mismo modelo y mismos píxeles etiquetados de prueba; temperatura ajustada solo en validación. | ECE (%) en las pruebas del Perú. Se respalda si el ECE con cada tratamiento es menor que el ECE sin calibrar en las configuraciones congeladas. |
| **Específico 4.** ¿El sistema procesa una escena Sentinel-2 completa en un tiempo adecuado para la respuesta después de un evento? | **OE4.** Evaluar el tiempo que el sistema implementado tarda en generar el mapa de agua y de incertidumbre de una escena Sentinel-2 completa. | **HE4.** El sistema genera el mapa de agua y de incertidumbre de una escena Sentinel-2 completa en 15 minutos o menos, incluida la descarga. | **VI:** no hay (se compara con un umbral). **VD:** tiempo de procesamiento por escena. **Control:** mismo equipo de escritorio; sistema iniciado y caché de imágenes vacía; mismas seis teselas y misma fecha. **Condición de admisibilidad:** el sistema cumple los requisitos funcionales RF1 a RF7. | Tiempo (min) desde que el servidor recibe la solicitud hasta que el mapa está disponible; seis teselas, tres repeticiones por tesela. Se respalda si la mediana de las tres repeticiones es de 15 min o menos en cada tesela. |

Variables intervinientes en todas las filas: evento (2023 o 2017), calidad de las etiquetas y
cobertura de nubes. Los intervalos son IC 95 % por remuestreo *bootstrap* pareado de recortes
(2 000 réplicas) sobre el IoU medio de tres semillas.

La operacionalización de cada variable (definición operacional, escala y fuente) está en la
página 2 del PDF.

## 2. Resultados que se informan sin hipótesis propia

Estos puntos estaban dentro de los objetivos o de las hipótesis anteriores. Se siguen informando,
pero ya no forman parte de una hipótesis.

| Resultado | Dónde estaba | Función ahora |
|---|---|---|
| Diferencia de IoU de agua entre los modelos en la prueba de Sen1Floods11 | HE1, primera parte (afirmación 1a) | Comprobación previa a la HE1. Un intervalo que incluye el cero no demuestra equivalencia. |
| Diferencia entre el modelo adaptado y el entrenado con etiquetas del Perú | HE2 («sin alcanzar al modelo entrenado en el Perú») | Referencia superior de la HE2. |
| Comparación de los tres esquemas de entrenamiento | OE1 | Procedimiento para seleccionar el modelo del sistema. |
| Condiciones en las que se concentran los errores | OE2 y HE2 (afirmación 2a) | Análisis exploratorio. |
| Sobreconfianza sin calibrar (temperatura mayor que 1) | HE2 (afirmación 2c) | Comprobación previa a la HE3. |
| AUROC de la detección de errores (mayor que 0.5) | HE2 (afirmación 2c) | Indicador complementario de la HE3. |
| Cumplimiento de RF1 a RF7 | HE3 anterior | Verificación del entregable y condición de admisibilidad de la HE4. |

## 3. Plan de generalización fuera de la muestra

Las diapositivas piden un plan de validación externa. El diseño ya lo tiene:

- **Otro lugar (transferencia):** los modelos entrenados con el conjunto global Sen1Floods11 se
  evalúan en la costa norte del Perú, que no forma parte de ese conjunto.
- **Bloques espaciales:** los 1 291 recortes del evento de 2023 se separan por bloques espaciales
  en entrenamiento (753), validación (174) y prueba (172), con 192 recortes de separación que no
  se usan.
- **Otro tiempo y otra fuente de etiquetas:** el evento de 2017 (Copernicus EMS) se usa solo como
  prueba; la evaluación principal toma los 101 recortes que no se superponen con el entrenamiento
  de 2023.
- **Modelo fijado antes de la prueba:** las configuraciones se eligen en validación, se congelan
  con suma de verificación (`configs/frozen.yaml`) y se evalúan una sola vez en las particiones
  de prueba.
- **Cambio de distribución:** cambio por banda entre Sen1Floods11 y el Perú (`notebooks/eda.ipynb`)
  y matriz de transferencia de IoU de agua entre ambos dominios (`docs/domain_shift_dev.md`).

## 4. Qué cambió y qué regla lo motiva

| Regla de la guía o de las diapositivas | Versión anterior | Versión 2 |
|---|---|---|
| Una sola idea evaluable por objetivo y por hipótesis (guía, §4) | El OE2 reunía adaptación, calibración y condiciones de error. La HE2 tenía seis afirmaciones; la HE1 y la HE3, dos cada una. | Cuatro objetivos específicos, cada uno con una sola hipótesis de una afirmación. |
| «Desarrollar» debe indicar la propiedad del artefacto que se investiga (guía, §2) | El OG decía «desarrollar un sistema… que genere mapas», sin propiedad medible. | El OG pide mapas *confiables*, y la confiabilidad se define con tres dimensiones medibles: exactitud, calibración y oportunidad. |
| Construir y demostrar son dos compromisos (guía, §4) | El OE3 era «implementar el sistema… y evaluar…». | La implementación es un entregable. El OE4 solo evalúa el tiempo de procesamiento. |
| Una VI por hipótesis, con niveles identificables; no disfrazar varios factores como una variable (guía, §6) | Una sola VI con cinco dimensiones y una sola VD con cinco dimensiones para todas las hipótesis. | Cada fila tiene su VI con sus niveles y su VD con su indicador. La HE4 no tiene VI, como en el ejemplo de las diapositivas. |
| Identificar las variables de control (diapositivas 10 y 25) | Solo figuraban variables intervinientes. | Cada fila indica lo que se mantiene constante. Las intervinientes se conservan en una nota. |
| La matriz se lee por filas (guía, §8) | Los tres problemas, objetivos e hipótesis estaban juntos en una celda. | Una fila por nivel: pregunta, objetivo, hipótesis, variables, indicador y criterio. |
| Los objetivos específicos no son actividades (guía, §3) | El OE1 incluía la comparación de tres esquemas «para seleccionar el modelo»; el OE2 incluía una oración de método. | La selección del modelo pasa a ser un procedimiento que se informa (§2). |
| Plan de generalización fuera de la muestra (diapositiva 25) | Estaba en el Capítulo III, no en la matriz. | Se resume en el §3 y en la página 2 del PDF. |

## 5. Pendiente de los autores

- [ ] **Hipótesis general.** La guía pide que exprese una propiedad global y que se contraste con
  su propia definición (§5). Aquí se mantiene el contenido de la hipótesis general original, en
  cuatro oraciones, con un criterio conjunto declarado. La guía admite esta forma como excepción
  cuando hay varias variables dependientes y se define el criterio conjunto (§6). La alternativa
  es redactar una hipótesis general nueva sobre una sola propiedad; como los resultados de prueba
  ya se conocen, esa hipótesis sería posterior a los resultados y habría que declararlo.
- [ ] **Umbral de 15 minutos.** La guía pide justificar los umbrales (§10). El umbral es un
  requisito fijado por los autores antes de implementar el sistema; falta sustentarlo.
- [ ] **Criterio de la HE1.** La diferencia de caídas no estaba en el plan inicial y se definió
  después de la evaluación en prueba. La matriz lo dice en la nota; debe decirse también en la
  tesis.
- [ ] **Número de objetivos.** Las diapositivas sugieren de 2 a 4 objetivos específicos y la tarea
  pide 2 o 3. Con cuatro, cada hipótesis tiene una sola idea. Para llegar a tres habría que pasar
  el OE3 o el OE4 a la lista del §2.
- [ ] **Redacción final** de cada celda.
- [ ] **Tesis.** Si se acepta esta versión, hay que llevarla al Capítulo I (§1.2 a §1.4), a los
  Anexos 1 y 2 y a la contrastación de hipótesis del Capítulo III (renumerar: 1b → HE1,
  2b → HE2, 2c → HE3, 3 → HE4), y declarar en el Capítulo I que la reorganización es posterior a
  los resultados.
