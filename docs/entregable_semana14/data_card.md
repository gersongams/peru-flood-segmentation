---
title: "Tarjeta de datos (versión final, semana 14)"
author:
  - Gerson Andre Garrido Mansilla
  - Renzo Elvis Cerron Tome
date: 2026-12-18
lang: es
---

# Tarjeta de datos: conjunto de inundaciones del Perú, versión 1

Versión en español y final de `docs/peru_data_card.md`, que es la fuente de todas las cifras. Se
añaden los sesgos y limitaciones medidos después de congelar los datos. La versión 1 quedó congelada
el 14 de octubre de 2026. Las sumas de verificación están en `docs/peru_v1_checksums.txt` y se
comprueban con `uv run python scripts/freeze_peru.py --check`.

## 1. Propósito

Entrenar y evaluar la segmentación de agua de inundación con imágenes Sentinel-2 del Perú, sin
etiquetado manual. Las etiquetas salen de mapas de expertos convertidos en ráster con reglas fijas.

## 2. Imágenes

- Sentinel-2 L1C, las 13 bandas en ND (reflectancia × 10 000), en el mismo orden que Sen1Floods11
  S2Hand. Descargadas con la Process API de Copernicus Data Space.
- Se retira el desplazamiento de +1000 ND de la línea de procesamiento ≥ 04.00, para que los valores
  coincidan con los de L1C anteriores a 2022.
- Recortes de 512 × 512 px a 10 m, en UTM 17S (EPSG:32717), sobre una malla fija de 5120 m.
- Etiqueta: 1 = agua, 0 = no agua, −1 = ignorar (no entra en la pérdida ni en las métricas).

## 3. Parte 1: UNOSAT 2023 (`peru-train`, `peru-dev`, `peru-test`)

- **Evento:** ciclón Yaku, Lambayeque y Piura, marzo y abril de 2023.
- **Etiquetas:** UNOSAT FL20230321PER, trazadas sobre Sentinel-2 (CC BY-SA). UNOSAT las declara
  "preliminares, no validadas en campo".
- **Ignorar (−1):** fuera del área analizada por UNOSAT, dentro de su capa de nubes, sin dato S2 o
  con nube gruesa (regla espectral fija).
- **Tamaño:** 1291 recortes en 668 ubicaciones, en dos fechas (22 de marzo y 1 de abril).
- **Partición:** bloques espaciales de 4 × 4 recortes (≈ 20 km) asignados al azar (semilla 0). Una
  ubicación queda en la misma partición en las dos fechas. Los recortes de entrenamiento que tocan
  uno de dev o de prueba se retiran como zona de amortiguamiento.

| Partición | Recortes | Ubicaciones | Recortes con agua > 1 % | Agua (km²) | Seco (km²) | Ignorado medio |
|---|---|---|---|---|---|---|
| `peru-train` | 753 | 392 | 164 | 744 | 15 278 | 18.8 % |
| `peru-dev` | 174 | 87 | 79 | 489 | 3442 | 13.8 % |
| `peru-test` | 172 | 90 | 63 | 366 | 3144 | 22.2 % |
| amortiguamiento (no se usa) | 192 | 99 | 46 | 421 | 3796 | 16.2 % |

## 4. Parte 2: EMSR199 2017 (`peru-2017-test`, otro evento)

- **Evento:** Niño Costero, marzo de 2017. Activación EMSR199 de Copernicus EMS, delineada sobre radar
  del 23 al 30 de marzo. Imagen Sentinel-2 del 7 de abril de 2017, la fecha despejada más cercana.
- **Etiquetas:** 1 = agua de EMS y MNDWI > 0; 0 = fuera del agua de EMS y MNDWI ≤ 0; −1 cuando EMS y
  el índice no coinciden, fuera del área de interés, con nube gruesa o sin dato.
- **Tamaño:** 204 recortes en tres áreas (Parachique, Salinas, Piura). 101 de ellos no tocan ninguna
  ubicación de `peru-train` 2023 y son la cifra principal.

## 5. Reglas de uso

- Entrenar solo con `peru-train` y elegir modelos solo con `peru-dev`.
- `peru-test` y `peru-2017-test` se evalúan una sola vez, al final. Se usaron en octubre de 2026.
  `floodseg.peru.check_train_split` rechaza un entrenamiento que contenga recortes reservados.
- Cada modelo usa su normalización oficial.

## 6. Sesgos y limitaciones

**Etiquetas**
- **No están validadas en campo.** Nadie las revisó recorte por recorte.
- **El borde tiene ±1 píxel de incertidumbre.** Los polígonos de UNOSAT se vectorizaron desde un
  ráster de 20 m y se rasterizaron a 10 m. La franja de 1 px del borde concentra entre el 58.6 % y el
  66.3 % del error de los modelos (`docs/failure_analysis_dev.md`).
- **Recortes dudosos.** La regla de `docs/peru_doubtful_chips.md`, que no usa ningún modelo, marca
  16 recortes de `peru-train` y 8 de `peru-dev` con desacuerdo claro entre etiqueta y MNDWI (8 y 4 sin
  contar las manchas cerca de nubes). Casi siempre se trata de agua marcada como seca. La regla no
  detecta el agua turbia, así que un recorte no marcado no está garantizado como limpio.
- **El error de etiqueta limita la métrica.** En los recortes dudosos de `peru-dev`, todos los
  modelos quedan entre 0.843 y 0.859 de IoU, frente a 0.934–0.951 en los recortes con etiqueta
  correcta ([cuaderno](entregable_semana14.ipynb), tabla 1).
- **2017 es optimista.** Las etiquetas excluyen los píxeles donde EMS y el MNDWI no coinciden, es
  decir, justo los píxeles difíciles. Además, solo hay "seco" donde MNDWI ≤ 0, de modo que la
  precisión es ≈ 1 para todos los modelos (`docs/phaseD_test.md`). Las cifras de 2017 miden sobre
  todo el *recall* del agua clara.
- **El 1 de abril reutiliza el agua existente del 22 de marzo**, porque UNOSAT no publicó esa capa
  para la segunda fecha.

**Muestra**
- **`peru-dev` y `peru-test` tienen más agua que `peru-train`:** 12.4 % de los píxeles etiquetados en
  dev frente a 4.6 % en train. Se sortearon solo entre bloques con agua, así que su fondo es más
  desierto brillante (`docs/domain_shift_dev.md`).
- **Una región y dos eventos.** Solo hay costa norte (Lambayeque y Piura). Los resultados pueden no
  transferirse a la Amazonía ni a la sierra.
- **Un solo evento para elegir modelos.** `peru-dev` sale del ciclón Yaku 2023. Las conclusiones de
  los sprints se limitan a ese evento.
- **Las 2017 se superponen con la zona de 2023.** Por eso la cifra principal usa los 101 recortes
  que no tocan `peru-train`.

**Imagen**
- **Nubes.** La máscara de nube gruesa es una regla espectral fija; quedan nube fina y bruma. No se
  usan s2cloudless ni el SCL de Sen2Cor porque marcan como nube el desierto brillante de Sechura.
- **Desfase temporal en 2017.** Hay de una a dos semanas entre el radar de EMS y la imagen óptica.

## 7. Procedencia y licencias

- Imágenes: Copernicus Sentinel-2 (datos abiertos de Copernicus).
- Etiquetas 2023: UNOSAT FL20230321PER (CC BY-SA). Etiquetas 2017: Copernicus EMS EMSR199. Enlaces y
  comprobaciones en `docs/peru_label_sources.md`.
- Construcción: `scripts/build_peru_unosat.py`, `scripts/split_peru_unosat.py` y
  `scripts/build_peru_emsr2017.py`.
