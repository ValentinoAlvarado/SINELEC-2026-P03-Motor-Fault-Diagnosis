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

Los manifiestos registran metadatos publicados. La API REST actual de Mendeley exige OAuth2/OIDC; no admite esta consulta anónima. El script `scripts/inspect_mendeley_datasets.py` acepta un token de acceso mediante la variable de entorno `MENDELEY_ACCESS_TOKEN`. Para configurar uno en PowerShell: `$env:MENDELEY_ACCESS_TOKEN = 'TOKEN'`. La documentación de Mendeley también ofrece OAI-PMH para cosecha pública de metadatos. Aún debe validarse esquema, unidades, etiquetas y correspondencia entre modalidades.

## Reproducibilidad y límites

Cada experimento crea un directorio único con manifiesto JSON y hash del CSV derivado. Las pruebas sintéticas validan software, no desempeño científico. No se publicará una comparación de modelos sin datos reales y particiones auditadas.


## AutoGluon Tabular (opcional)

AutoGluon se integra como motor adicional, sin sustituir Extra Trees ni SVM-RBF. La dependencia se instala solo cuando se desea ejecutar esta integración:

```powershell
python -m pip install -e ".[dev,autogluon]"
python -m pip check
python -m pytest -q
python scripts/train_autogluon.py --config configs/autogluon.yaml
```

El extra fija `autogluon.tabular==1.6.1`. La documentación oficial de AutoGluon 1.6.1 declara compatibilidad con Python 3.10–3.13 y Windows. La instalación debe verificarse en el entorno virtual real del repositorio; este cambio no instala ni actualiza paquetes globales.

### Contrato experimental

- Target: `severity`; problema explícito: clasificación multiclase; métrica de selección interna: `f1_macro`.
- Un predictor independiente por modalidad (`vibration`, `current`) y por fold exterior.
- Los folds exteriores son los mismos Leave-One-Load-Out usados por `p03.experiment.iter_leave_one_group_out`.
- El parámetro `groups` de AutoGluon recibe una clave compuesta de carga + adquisición. Su bagging interno utiliza LeaveOneGroupOut para mantener todas las ventanas de una adquisición juntas. Se exige bagging agrupado (al menos dos folds) y se rechaza un fold si faltan clases en el entrenamiento.
- El conjunto de carga retenido solo se utiliza para predicción final y métricas científicas. No se entrega a `fit` ni a `leaderboard`.
- Los predictores no reciben `load_w`, `acquisition_id` ni `window_index` como features.
- La selección de variables es explícita en `configs/autogluon.yaml`: se deben declarar columnas exactas o prefijos por modalidad. No se seleccionan automáticamente todas las columnas numéricas.
- Los baselines Extra Trees y SVM-RBF se ejecutan sobre las mismas columnas y los mismos folds LOLO, sin CORAL, para la comparación pareada.
- Se exportan leaderboard interno de validación por fold, predicciones por ventana, predicciones agregadas por adquisición, métricas y manifiesto. La importancia de variables no se calcula sobre el test.

### Preparación de la tabla

La tabla `data/processed/features.csv` debe contener al menos:

- `severity`: etiqueta de severidad.
- `load_w`: grupo de carga exterior.
- `acquisition_id`: identidad del ensayo.
- Columnas numéricas de vibración con prefijo `vibration__`.
- Columnas numéricas de corriente con prefijo `current__`.

No se debe incluir información posterior al instante de predicción. Si el pipeline de características todavía no produce esos prefijos, adapta el constructor de la tabla y documenta esa transformación; no renombres variables arbitrariamente para sortear la validación.

### Configuración conservadora

El preset inicial es `medium_quality`, límite de 600 s por fold, bagging agrupado activado (num_bag_folds=3) y cero niveles de stacking. Al proporcionar groups, AutoGluon documenta LeaveOneGroupOut: el número real de particiones internas depende del número de adquisiciones únicas del fold exterior, no del valor nominal 3.. Los valores se pueden cambiar en YAML, pero no se permite desactivar el agrupamiento de adquisiciones. La API documentada de AutoGluon expone `groups` para controlar los índices de bagging mediante LeaveOneGroupOut; esta funcionalidad se considera experimental por el propio proyecto AutoGluon y debe probarse con los datos reales.

AutoGluon no expone un argumento público superior `random_seed` en la API fijada. El proyecto registra la semilla y siembra Python/NumPy antes de cada fit, pero no promete determinismo de todos los backends.

### Estado de datos

La configuración inicial busca prefijos explícitos, pero el repositorio aún no contiene una tabla de características real. Por ello, el comando termina con `BLOCKED` y código de salida 2 sin generar modelos ni métricas. No se ejecutan fusión multimodal ni CORAL con AutoGluon.
