---
title: "Tarjeta de modelo (versión final, semana 14)"
author:
  - Gerson Andre Garrido Mansilla
  - Renzo Elvis Cerron Tome
date: 2026-12-18
lang: es
---

# Tarjeta de modelo: segmentación de agua de inundación en Sentinel-2 (Perú)

Esta tarjeta describe dos modelos:
- **U-Net entrenada con datos del Perú:** el modelo que usa hoy el sistema (decisión del 18 de
  octubre de 2026, `docs/NEXT_STEPS.md`).
- **TerraMind v1-B con rama a resolución completa:** la mejor configuración en `peru-dev` después
  del sprint 13. Es candidata a reemplazar a la U-Net, pero todavía no está desplegada.

## 1. Detalles del modelo

| | U-Net (desplegada) | TerraMind v1-B + rama (candidata) |
|---|---|---|
| Arquitectura | U-Net con codificador ResNet-34 preentrenado en ImageNet (`SMPModelFactory` de TerraTorch) | Codificador TerraMind v1-B (modalidad S2L1C) y decodificador `UNetDecoder` [512, 256, 128, 64], más una rama CNN poco profunda a 1/1, 1/2 y 1/4 de resolución que se fusiona al final del decodificador (`src/floodseg/hires.py`) |
| Configuración | `configs/unet.yaml` | `configs/terramind_v1_base.yaml` + `configs/variants/terramind_hires.yaml` |
| Entrada | 13 bandas Sentinel-2 L1C (ND), recortes de 512 × 512 px a 10 m | Igual |
| Salida | 2 clases por píxel: agua / no agua | Igual |
| Entrenamiento | Pérdida Dice, AdamW (lr 1e-4, decaimiento de pesos 0.05), lote 8, `ReduceLROnPlateau`, parada temprana (paciencia 20, máx. 100 épocas), aumentos D4 | Pérdida Dice, AdamW (lr 2e-5), lote 8, mismo programa y parada temprana |
| Normalización | Medias y desviaciones de cada modelo, según su configuración oficial | Igual |
| Semillas | 3 (0, 1 y 2); se informa media ± desviación estándar | Igual |
| Pesos preentrenados | ResNet-34 de ImageNet (vía `segmentation-models-pytorch`) | TerraMind v1-B (IBM y ESA) |

## 2. Uso previsto

- **Uso previsto:** mapear la extensión del agua superficial durante inundaciones en la costa norte
  del Perú (Piura y Lambayeque), con imágenes Sentinel-2 despejadas, como apoyo a analistas.
- **Usuarios:** analistas de gestión de riesgo que revisan el resultado. No es un sistema de alerta
  automática.
- **Fuera de alcance:**
  - zonas con nubes (los modelos no ven bajo las nubes; Sentinel-2 es óptico);
  - la Amazonía y la sierra (no hay datos de entrenamiento de esas regiones);
  - distinguir agua de inundación de agua permanente: el modelo marca agua, no inundación;
  - uso operativo sin revisión humana.

## 3. Datos

Entrenamiento con `peru-train` (753 recortes, UNOSAT 2023). Selección con `peru-dev` (174
recortes). Detalle, sesgos y limitaciones en la [tarjeta de datos](data_card.md).

## 4. Métricas

IoU de agua, media ± desviación estándar de 3 semillas. Fuentes: [`entregable_semana14.ipynb`](entregable_semana14.ipynb)
(sprint 13, modelos entrenados en la misma instancia) y `docs/phaseD_test.md` (prueba, octubre).

| Partición | U-Net | TerraMind v1-B | TerraMind v1-B + rama |
|---|---|---|---|
| `peru-dev`, global (sprint 13) | 0.9389 ± 0.0007 | 0.9287 ± 0.0006 | **0.9459 ± 0.0014** |
| `peru-dev`, franja de 1 px del borde | 0.7288 ± 0.0040 | 0.6732 ± 0.0037 | 0.7805 ± 0.0042 |
| `peru-dev`, *recall* en cuerpos < 1 ha | 0.5628 ± 0.0247 | 0.4812 ± 0.0146 | 0.6779 ± 0.0051 |
| `peru-dev`, bajo contraste (NDWI −0.1 a 0.1) | 0.5200 ± 0.0063 | 0.4831 ± 0.0047 | 0.5675 ± 0.0155 |
| `peru-test` (2023, octubre) | 0.8280 ± 0.0023 | 0.8149 ± 0.0023 | No evaluado |
| `peru-2017-test`, 101 recortes (octubre) | 0.878 | 0.892 | No evaluado |

- Las filas de prueba corresponden a los modelos de octubre sin la rama, evaluados una sola vez.
  TerraMind + rama no se evaluó en prueba. Hacerlo sería un segundo uso de esas particiones y
  habría que declararlo.
- **Umbral de ruido:** repetir la misma corrida cambia el IoU hasta en 0.0047
  (`docs/m1_hallazgos.md`). Diferencias menores no se leen como mejora.
- **De `peru-dev` a `peru-test` el IoU baja entre 0.10 y 0.13** (`docs/phaseD_test.md`). Las cifras
  de `peru-dev` son optimistas, porque se usaron para elegir modelos.

## 5. Calibración e incertidumbre

`docs/calibration_dev.md`, `peru-dev`, modelos de octubre sin la rama:
- **Las probabilidades crudas son sobreconfiadas.** El ECE global de la U-Net es 0.66 % y cerca
  del agua sube a 5.42 %. Con ensamble de semillas más escalado de temperatura, baja a 0.11 % y
  3.14 %.
- **La incertidumbre no señala los errores principales.** Para la U-Net y Prithvi, el AUROC de
  detección de errores en el agua de bajo contraste y en los cuerpos menores de 1 ha va de 0.41 a
  0.56: esos fallos se cometen con alta confianza. Un mapa de incertidumbre no guiaría al usuario
  hacia esas zonas.
- **La calibración de TerraMind + rama no se ha medido.**

## 6. Sesgos, limitaciones y riesgos

- **Bordes y cuerpos pequeños.** Son los errores más frecuentes. La rama de TerraMind los reduce
  (+0.107 de IoU en la franja del borde y +0.197 de *recall* en cuerpos < 1 ha frente a TerraMind
  solo), pero siguen siendo los segmentos más débiles.
- **Agua turbia o somera.** El IoU en el agua de bajo contraste no pasa de 0.57 en ningún modelo.
  Es además donde la etiqueta de UNOSAT es menos fiable.
- **Etiquetas como techo.** En los recortes con etiqueta dudosa, todos los modelos quedan entre
  0.843 y 0.859 de IoU, frente a 0.934–0.951 en los recortes con etiqueta correcta (cuaderno,
  tabla 1). Parte del error medido es error de la etiqueta.
- **Una región y dos eventos.** Todo el entrenamiento y la selección vienen del ciclón Yaku (2023).
  En 2017 el orden de los modelos cambia (`docs/phaseD_test.md`). No se sabe cómo se comportan en
  otras regiones.
- **Atribución de la mejora de M2.** No se corrió el control "rama sola". El patrón por segmentos
  apunta a la resolución de salida, pero la rama también agrega parámetros.
- **Costo de inferencia.** TerraMind + rama es más pesado que la U-Net. No se ha medido su tiempo
  por tesela, que es la condición para desplegarlo (`docs/system_evaluation_protocol.md`).
- **Riesgo de uso.** Un falso negativo (agua no detectada) puede subestimar el área afectada. El
  resultado debe revisarlo un analista y combinarse con otras fuentes.

## 7. Reproducibilidad

- Código, configuraciones y `uv.lock` en el repositorio; cada corrida está en
  `docs/EXPERIMENT_LOG.md` con su commit, semilla e instancia.
- Modelos de octubre: congelados en `configs/frozen.yaml` (sha256 de cada punto de control).
- Sprint 13: cola `scripts/cloud/run_sprint13.sh`, commits `5fbf1b0` y `fee5bfb`. Los puntos de
  control de TerraMind + rama están en el volumen del pod `ev1x333elgpfdk` (semilla 2) y en el de
  `2hlsi10opwelsr` (semillas 0 y 1); todavía no están en el repositorio de datos local.
