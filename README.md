# SINELEC 2026 — P03

**Título oficial:** Diagnóstico de severidad de fallas en motores de inducción mediante aprendizaje automático multimodal con adaptación de dominio.

## Estado

El repositorio contiene la auditoría inicial y el esqueleto normativo de ingeniería de software. Todavía no contiene datos experimentales originales ni resultados científicos. La fusión multimodal permanece bloqueada hasta verificar emparejamiento y sincronización entre adquisiciones.

## Arquitectura

- `src/p03/`: paquete Python y lógica reutilizable.
- `scripts/`: puntos de entrada CLI.
- `configs/`: configuración YAML y manifiestos de datos.
- `notebooks/01_experimentation.ipynb`: único notebook principal (pendiente de incorporación).
- `tests/`: pruebas automatizadas.
- `data/raw/`: fuentes originales inmutables, excluidas de Git.
- `data/interim/` y `data/processed/`: derivados reproducibles.
- `outputs/`: resultados por ejecución, excluidos de Git.

Consultar [docs/SOFTWARE_STANDARD.md](docs/SOFTWARE_STANDARD.md) y [docs/INITIAL_AUDIT.md](docs/INITIAL_AUDIT.md).

## Entorno

Objetivo: Python 3.13.2. La compatibilidad efectiva de wheels y dependencias debe verificarse en el entorno local antes de congelar versiones. No se presupone CUDA ni PyTorch.

Instalación de desarrollo:

```bash
python -m venv .venv
# Activar el entorno y verificar Python 3.13.2
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python scripts/audit_environment.py
python -m pytest -q
```

## Datos

Los manifiestos bajo `configs/` registran los candidatos Mehran UET. Los identificadores y frecuencias de muestreo deben verificarse contra los archivos descargados, sus metadatos y hashes. No descargue ni sobrescriba los datos crudos automáticamente.

## Reproducibilidad

Cada ejecución deberá preservar configuración, semilla, versiones, commit, procedencia y hashes de datos, particiones, métricas, modelos, figuras y advertencias. No sobrescribir ejecuciones anteriores.

## Estado científico

No se publicarán resultados de diagnóstico basados en señales sintéticas. Las pruebas sintéticas solo verifican comportamiento del software. Las etiquetas de severidad, la calidad de adquisición y la validez de las modalidades deben auditarse con los archivos originales.
