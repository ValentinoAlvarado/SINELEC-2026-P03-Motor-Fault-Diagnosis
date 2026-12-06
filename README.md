# SINELEC 2026 — P03

**Título:** Diagnóstico de severidad de fallas en motores de inducción mediante aprendizaje automático multimodal con adaptación de dominio.

## Estado verificable

El repositorio contiene un paquete Python inicial, módulos de inventario SHA-256, descarga segura de URLs directas explícitas, segmentación y extracción de características, validación de tablas, métricas, baselines Extra Trees/SVM-RBF, evaluación leave-one-load-out con métricas primarias por adquisición, CORAL transductivo, scripts CLI, pruebas y un notebook único de orquestación.

**No hay datos crudos descargados ni resultados científicos.** El pipeline completo de archivos originales a tabla de características está bloqueado hasta inspeccionar los CSV reales y verificar sus etiquetas y unidades. La fusión multimodal continúa bloqueada porque no se ha demostrado correspondencia/sincronización entre modalidades.

## Arquitectura

- `src/p03/`: lógica de datos, adquisición, señales, métricas, modelos, adaptación y procedencia.
- `scripts/`: auditoría, descarga declarativa y ejecución de baselines.
- `configs/`: configuración y manifiestos de fuentes.
- `notebooks/01_experimentation.ipynb`: notebook único de orquestación.
- `tests/`: pruebas unitarias.
- `data/raw/`: originales inmutables; excluidos de Git.
- `data/interim/`, `data/processed/`, `data/external/`: derivados y fuentes externas.
- `outputs/`: manifiestos y resultados por ejecución.

## Entorno

Objetivo Python 3.13.2. Instalar y probar dentro del entorno virtual del repositorio:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python scripts/audit_environment.py
python -m pytest -q
```

## Comandos

Auditar inventario local sin modificar los datos:

```bash
python scripts/audit_data.py --root data/raw --output outputs/data_inventory.json
```

Descargar exige un manifiesto con URLs HTTPS directas verificadas y SHA-256 confiable. Los enlaces a páginas de dataset no son URLs de archivo:

```bash
python scripts/download_data.py --manifest configs/downloads.yaml
```

Ejecutar modelos sobre una tabla de características previamente validada:

```bash
python scripts/run_experiment.py --features data/processed/features.csv
```

La tabla requiere columnas numéricas, `severity`, `load_w` y `acquisition_id`. Cada adquisición debe tener una sola etiqueta verdadera. La métrica principal agrega las ventanas por voto mayoritario para dar el mismo peso a cada adquisición; el holdout se realiza por carga.

CORAL usa únicamente las características sin etiqueta del grupo de carga retenido y, por tanto, constituye adaptación transductiva. No utiliza etiquetas del test. Debe reportarse separadamente del baseline sin adaptación.

## Fuentes de datos

- Vibración triaxial Mehran UET, versión 2: DOI `10.17632/fm6xzxnf36.2`, licencia publicada CC BY 4.0.
- Corriente trifásica Mehran UET, versión 1: DOI `10.17632/gxdd74czwh.1`, licencia publicada CC BY 4.0.

Los manifiestos registran metadatos publicados. Aún debe validarse inventario, esquema, unidades, etiquetas y correspondencia entre modalidades. No se descargan datos por adivinar endpoints.

## Reproducibilidad y límites

Cada experimento crea un directorio único con manifiesto JSON y hash del CSV derivado. Las pruebas sintéticas validan software, no desempeño científico. No se publicará una comparación de modelos sin datos reales y particiones auditadas.
