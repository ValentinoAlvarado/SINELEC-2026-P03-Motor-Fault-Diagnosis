# Informe de fase 02 — pipeline base y auditoría de datos

**Fecha:** 2026-12-05  
**Repositorio:** ValentinoAlvarado/SINELEC-2026-P03-Motor-Fault-Diagnosis

## Archivos creados

- `src/p03/data_audit.py`: inventario recursivo, SHA-256 y verificación.
- `src/p03/acquisition.py`: descarga HTTPS directa con hash SHA-256 obligatorio, reintentos, archivo temporal y protección de originales.
- `src/p03/signals.py`: validación, segmentación y características temporales/espectrales.
- `src/p03/schemas.py`: validación de tablas derivadas.
- `src/p03/metrics.py`: accuracy, balanced accuracy, macro-F1, matriz de confusión y métricas por clase.
- `src/p03/domain_adaptation.py`: CORAL con covarianza regularizada y características objetivo no etiquetadas.
- `src/p03/experiment.py`: Extra Trees, SVM-RBF, leave-one-load-out, preprocesamiento dentro de fold y voto mayoritario por adquisición.
- `scripts/audit_data.py`, `scripts/download_data.py`, `scripts/run_experiment.py`.
- Pruebas unitarias de configuración, runtime, adquisición, inventario, señales, métricas, esquema, evaluación y CORAL.
- `.github/workflows/tests.yml`: workflow CI para Python 3.13.2.
- `data/external/.gitkeep`.

## Archivos modificados

- `configs/experiment.yaml`: parámetros de modelos, grupos, adquisiciones y adaptación.
- Manifiestos Mehran UET: DOI, versión, licencia publicada, canales y condiciones.
- `notebooks/01_experimentation.ipynb`: 13 secciones de orquestación.
- `scripts/run_experiment.py`: validación de tabla, evaluación por adquisición y comparación CORAL/no-CORAL.
- `.gitignore`, `README.md` y `docs/INITIAL_AUDIT.md`.

## Funcionalidades implementadas

- Hash SHA-256 por archivo; inventario no destructivo y verificación posterior.
- Descargador que requiere URL HTTPS directa y SHA-256 confiable; guarda recibos de procedencia con DOI, versión, licencia y unidades declaradas.
- Segmentación sin padding implícito; RMS, pico, factor de cresta, curtosis, asimetría, energía espectral y centroide.
- Baselines Extra Trees y SVM-RBF; imputación dentro de cada fold y estandarización para SVM.
- Leave-one-load-out; métrica primaria a nivel de adquisición mediante voto mayoritario para que una adquisición con más ventanas no domine.
- CORAL transductivo: usa características no etiquetadas del dominio objetivo retenido para alinear covarianzas. Las etiquetas objetivo no intervienen en el alineamiento.
- Manifiesto JSON por ejecución con commit, configuración, entorno, hash de tabla, métricas y limitaciones.
- Notebook que identifica las etapas bloqueadas por falta de datos.

## Pruebas y ejecución

No se ha ejecutado `pytest` en el entorno local del usuario. GitHub Actions recibió ejecuciones, pero los jobs terminaron en `failure` sin pasos reportados y sin logs accesibles mediante la conexión disponible. Por tanto, **no hay un resultado de pruebas verde verificable**. Es necesario ejecutar localmente los comandos del README o inspeccionar Actions desde la interfaz web de GitHub para identificar el motivo del fallo.

## Estado de adquisición

La búsqueda de fuentes confirma los registros Mendeley:
- Vibración: `fm6xzxnf36`, versión 2, CC BY 4.0.
- Corriente: `gxdd74czwh`, versión 1, CC BY 4.0.

Las páginas de metadatos no se han tratado como URLs de archivo. No se han registrado enlaces directos de descarga ni hashes de los archivos originales. El descargador se bloquea intencionalmente hasta disponer de esos datos.

## Bloqueos científicos y técnicos

1. Estructura real de CSV, encabezados, unidades y organización de adquisiciones pendientes de inspección.
2. Identidad/correspondencia de ensayos entre modalidades no demostrada.
3. Sincronización temporal entre corriente y vibración no demostrada.
4. Fusión multimodal y modelos neuronales no implementados; la fusión queda prohibida hasta demostrar emparejamiento.
5. Sin resultados empíricos; no se declara superioridad de modelos.
6. Compatibilidad y pruebas deben verificarse en el entorno Python 3.13.2 local.

## Próximas tareas prioritarias

1. Inspeccionar el fallo de GitHub Actions y ejecutar `python -m pytest -q` localmente.
2. Obtener archivos y metadatos completos de ambos datasets.
3. Implementar parser después de auditar el esquema real.
4. Construir tabla por adquisición con etiquetas verificadas y hashes.
5. Ejecutar baselines unimodales por modalidad.
6. Evaluar CORAL frente a no adaptación bajo el mismo protocolo agrupado.
7. Reabrir la decisión de fusión únicamente con evidencia de correspondencia.
