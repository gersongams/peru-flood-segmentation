# M1: hallazgos de la búsqueda bayesiana

Resumen de lo que se aprendió con la acción M1 (búsqueda de hiperparámetros de la U-Net con datos
del Perú, 4 y 5 de diciembre de 2026). El detalle, las tablas completas y la figura están en
[`m1_busqueda_bayesiana.md`](m1_busqueda_bayesiana.md). Las cifras salen de
`outputs/m1/runs.jsonl` y `outputs/m1/report/trials_unet.csv`.

## 1. Sobre el modelo

1. **La búsqueda no encontró una configuración mejor que la actual.** La mejor (tasa de
   aprendizaje 1.96e-4, decaimiento de pesos 0.0121, lote 8) dio 0.9395 ± 0.0017 de IoU de agua
   en `peru-dev` con tres semillas. La actual (1e-4; 0.05; lote 8) da 0.9415 ± 0.0019. La U-Net
   mantiene sus hiperparámetros.
2. **Los hiperparámetros elegidos con Sen1Floods11 sirven también para el Perú**, al menos
   dentro del espacio y del presupuesto de esta búsqueda. El resultado no demuestra que sean los
   óptimos.
3. **La U-Net es poco sensible a estos tres hiperparámetros cerca de los valores actuales.** Las
   seis pruebas que terminaron, con tasas de aprendizaje entre 1.25e-4 y 3.83e-4, quedaron entre
   0.9354 y 0.9414: una diferencia de 0.006.
4. **Los extremos del espacio sí son malos.** Con tasas de aprendizaje cercanas a 1.5e-5 y lote
   de 16, el IoU no pasó de 0.56 en 11 épocas (pruebas 5 y 9). Con 9.06e-4 llegó a 0.86 en 11
   épocas (prueba 8). Estas pruebas se podaron, así que no se sabe a cuánto habrían llegado.

## 2. Sobre la medición

5. **Repetir la misma corrida cambia el IoU hasta en 0.0047.** Se midió tres veces con la misma
   configuración y la misma semilla: 0.0015 (M0 y la corrida de octubre), 0.0033 (pruebas 0 y 1)
   y 0.0047 (pruebas 2 y 4). El entrenamiento con precisión mixta en GPU no es reproducible bit
   a bit.
6. **Esa variación es mayor que la desviación entre semillas** de la línea de base (0.0019) y
   casi igual a la diferencia entre las pruebas terminadas (0.006). Una sola corrida no alcanza
   para ordenar configuraciones.
7. **Consecuencia para la tesis:** una diferencia de IoU en `peru-dev` menor que 0.005 entre dos
   configuraciones de la U-Net no debe leerse como una mejora. Las comparaciones necesitan tres
   semillas o más por configuración.

## 3. Sobre el método de búsqueda

8. **La poda por mediana descartó las tasas de aprendizaje bajas.** Las cinco primeras pruebas
   tenían tasas de 1.25e-4 o más y aprendieron rápido. Las siguientes se compararon con ellas a
   la misma época. Dos pruebas casi iguales a la configuración actual se detuvieron pronto: la 7
   (6.82e-5; 0.061; lote 8) en la época 15 con 0.910 y la 11 (6.89e-5; 0.050; lote 8) en la
   época 22 con 0.923. La configuración actual alcanza su mejor valor cerca de la época 38.
9. **De 20 pruebas, 13 se podaron y solo cuatro configuraciones distintas terminaron.** Dos de
   las seis pruebas terminadas eran repeticiones por un error: los dos procesos de búsqueda
   usaron la misma semilla del muestreador. Se corrigió durante la corrida (`--sampler-seed`).
10. **La poda ahorra tiempo:** las 13 pruebas podadas usaron 66 minutos de GPU en total, frente
    a los 20 a 32 minutos de cada prueba terminada. El costo es el sesgo del punto 8.

## 4. Sobre la ejecución

11. **Costo:** 5.41 USD en una RTX 4090 (0.89 USD por hora). La cola duró 2 h 30 min; el resto,
    unos 2.5 USD, fue tiempo sin uso porque falló el comando que vigilaba el fin de la cola.
    Conviene que la propia instancia se apague al terminar.
12. **Los puntos de control no se copiaron** (2.6 GB, transferencia lenta, saldo casi agotado).
    Se conservan las métricas por época, las configuraciones, los registros y la base de datos
    de Optuna. Conviene copiar los resultados a medida que se generan.

## 5. Qué hacer si se repite

- Semilla del muestreador distinta por proceso (ya está en el código).
- Periodo sin poda más largo (unas 30 épocas) o búsqueda sin poda.
- Tres semillas por configuración candidata antes de compararla con la línea de base.
- Apagado automático de la instancia al terminar la cola.
- TerraMind quedó pendiente: no se buscó por falta de saldo.
