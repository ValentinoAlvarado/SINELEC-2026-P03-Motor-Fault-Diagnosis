# Informe de fase 02 — pipeline base y auditoría de datos

**Fecha:** 2026-12-05  
**Repositorio:** ValentinoAlvarado/SINELEC-2026-P03-Motor-Fault-Diagnosis

## Archivos creados

- `src/p03/data_audit.py`: inventario recursivo, SHA-256 y verificación de integridad.
- `src/p03/acquisition.py`: descarga incremental solo desde URL HTTPS directa y hash SHA-256 confiable.
- `src/p03/signals.py`: validación, segmentación y extracción de características temporales/espectrales.
- `src/p03/metrics.py`: accuracy, balanced accuracy, macro-F1, matriz de confusión y métricas por clase.
- `src/p03/experiment.py`: Extra Trees, SVM-RBF, leave-one-group-out por carga, voto mayoritario por adquisición y manifiesto.
- `scripts/audit_data.py`, `scripts/download_data.py`, `scripts/run_experiment.py`.
- Pruebas unitarias de adquisición, inventario, señales, métricas y evaluación.
- `.github/workflows/tests.yml`: CI para Python 3.13.2.
- `data/external/.gitkeep`.

## Archivos modificados

- `configs/experiment.yaml`: columnas de grupo/adquisición y parámetros explícitos de modelos.
- Manifiestos Mehran UET: DOI, versión, licencia publicada, canales y condiciones.
- `notebooks/01_experimentation.ipynb`: 13 secciones de orquestación, sin implementación de algoritmos.
- `scripts/run_experiment.py`: uso de configuración y evaluación por adquisición.
- `README.md` y `docs/INITIAL_AUDIT.md`: corrección de estados desactualizados.

## Funcionalidad implementada

- Hash SHA-256 por archivo; inventario no destructivo y verificación posterior.
- Descargador con reintentos, comprobación HTTP, archivo temporal y protección contra sobrescritura.
- Requiere URL HTTPS directa y hash SHA-256 confiable; no inventa endpoints.
- Ventanas deslizantes sin padding implícito y extracción de RMS, pico, factor de cresta, curtosis, asimetría y descriptores espectrales.
- Baselines Extra Trees y SVM-RBF con imputación/estandarización dentro de cada fold.
- Leave-one-load-out; métricas principales calculadas sobre voto mayoritario por adquisición, no por ventana.
- Manifiesto JSON único por ejecución con commit disponible, configuración, entorno, fuentes, métricas y limitaciones.
- Notebook que identifica explícitamente las etapas bloqueadas por falta de datos.

## Pruebas y ejecución

**No se ejecutó pytest localmente desde esta conexión.** La incorporación de pruebas no equivale a su ejecución. Se añadió CI para que GitHub Actions instale el paquete, importe módulos y ejecute `python -m pytest -q` en Python 3.13.2. El resultado de CI debe consultarse en Actions.

## Estado de adquisición

La búsqueda bibliográfica confirma las páginas Mendeley y licencias CC BY 4.0 de los registros:
- Vibración: `fm6xzxnf36`, versión 2, 38 datasets descritos.
- Corriente: `gxdd74czwh`, versión 1, 39 datasets descritos.

Las páginas de metadatos no se han tratado como URLs de archivo. No se ha registrado un endpoint de descarga directa ni hashes de archivos originales. Por ello, el descargador informa bloqueo hasta obtener enlaces directos verificables y SHA-256 confiables.

## Bloqueos científicos y técnicos

1. Estructura real de CSV, encabezados, unidades y organización de adquisiciones pendientes de inspección.
2. Identidad/correspondencia de ensayos entre modalidades no demostrada.
3. Sincronización temporal entre corriente y vibración no demostrada.
4. CORAL, fusión temprana/tardía y construcción de pares multimodales no implementados.
5. Sin resultados empíricos; no se declara superioridad de modelos.
6. Dependencias y pruebas deben verificarse en el entorno local del usuario o CI.

## Próximas tareas prioritarias

1. Confirmar resultado CI y ejecutar instalación/pruebas localmente.
2. Obtener los archivos fuente y metadatos completos de ambos datasets.
3. Construir parser específico después de auditar el esquema real; no asumir que cada CSV tiene el mismo layout.
4. Construir una tabla por adquisición con etiquetas verificadas y hashes de procedencia.
5. Ejecutar baselines unimodales por modalidad.
6. Implementar CORAL solo con protocolo transductivo explícito y sin usar etiquetas del dominio objetivo.
7. Reabrir la decisión de fusión únicamente con evidencia de correspondencia.
