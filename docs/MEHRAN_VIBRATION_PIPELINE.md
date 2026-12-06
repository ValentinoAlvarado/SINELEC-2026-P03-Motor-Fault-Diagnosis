# Mehran UET — vibración triaxial: preparación del primer experimento

## Dataset incorporado

- DOI: [10.17632/fm6xzxnf36.2](https://doi.org/10.17632/fm6xzxnf36.2)
- Versión: 2; licencia declarada: CC BY 4.0.
- Fuente: [Mendeley Data](https://data.mendeley.com/datasets/fm6xzxnf36/2).
- ZIP esperado: `data/raw/fm6xzxnf36-2.zip`.
- Esquema observado en los 38 CSV: `Time Stamp`, `X-axis`, `Y-axis`, `Z-axis` (los nombres X/Y/Z llevan espacios iniciales en el CSV).
- Diseño de fallas: 6 diámetros (0.7, 0.9, 1.1, 1.3, 1.5, 1.7 mm) × 2 pistas (interior/exterior) × 3 cargas (100, 200, 300 W): 36 adquisiciones.
- Hay 2 CSV saludables adicionales. Se inventarían, pero no se asignan a una carga ni a un diámetro de falla.

## Preparación

Desde la raíz del repositorio y con el entorno virtual activo:

```powershell
python scripts/prepare_mehran_vibration.py
```

Produce:

- `data/processed/mehran_vibration_features.csv`: tabla de ventanas y características.
- `data/processed/mehran_vibration_features.audit.json`: inventario, SHA-256 del ZIP, tamaños, condiciones y exclusiones.

El parser usa las etiquetas codificadas en los nombres publicados. Mantiene `acquisition_id`, `load_w`, `severity`, `fault_location`, índice y límites de ventana. Las variables predictoras son estadísticas temporales y espectrales calculadas separadamente para X/Y/Z. `Time Stamp` no se usa como predictor.

## Decisiones de validez

- La frecuencia de muestreo se toma del manifiesto del dataset (10 kHz); el parser no la infiere de los timestamps.
- Ventana por defecto: 1000 muestras; solapamiento: 50 %. Son parámetros configurables y deben declararse al reportar resultados.
- La variable objetivo inicial es el diámetro del defecto (`severity`, mm), en seis clases. La ubicación de pista queda como metadato y no se introduce como predictor.
- Los controles saludables se excluyen del modelo ordinal: los dos archivos no están emparejados con cada carga de 100/200/300 W y el efecto de la polea no puede confundirse con una severidad cero.
- El protocolo LOLO retiene una carga completa en cada fold exterior. Todas las ventanas de una adquisición permanecen en la misma partición; la métrica primaria se calcula por adquisición mediante voto mayoritario.
- La modalidad de corriente y la fusión multimodal siguen en HOLD. No se ha demostrado correspondencia ni sincronización entre los datasets de corriente y vibración.

## Entrenamiento

Después de crear la tabla:

```powershell
python scripts/run_experiment.py --features data/processed/mehran_vibration_features.csv
python scripts/train_autogluon.py --config configs/autogluon.yaml --features data/processed/mehran_vibration_features.csv
```

El primer comando ejecuta Extra Trees/SVM-RBF según YAML. El segundo depende de que las columnas de modalidad estén configuradas explícitamente para vibración. No se debe reportar ningún rendimiento antes de ejecutar ambos comandos y revisar los manifiestos generados.
