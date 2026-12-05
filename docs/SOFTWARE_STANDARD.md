# Estándar de ingeniería de software — P03

Este documento formaliza el anexo obligatorio de ingeniería de software para el repositorio.

## Arquitectura

```
.
├── configs/          # YAML versionado: parámetros, rutas relativas y protocolo
├── data/
│   ├── raw/          # Datos originales inmutables; no versionar datasets grandes
│   ├── interim/      # Conversiones intermedias reproducibles
│   └── processed/    # Datos derivados, siempre regenerables
├── docs/             # Auditorías, protocolos, informes y artículo
├── notebooks/        # Un único notebook de orquestación
├── outputs/          # Resultados por run_id; no sobrescribir
├── scripts/          # Entradas CLI del pipeline
├── src/p03/          # Lógica científica y computacional
└── tests/            # Unitarias, integración, datos y pipeline
```

## Reglas obligatorias

- El paquete se instala desde `pyproject.toml` y usa `src/` layout.
- Solo `notebooks/01_experimentation.ipynb` será el notebook principal.
- Las celdas del notebook invocan API pública; no implementan algoritmos.
- La configuración reside en YAML. Las rutas se resuelven desde la raíz del repositorio.
- Semillas, dispositivo, versiones, commit, manifiestos, particiones, métricas y advertencias se registran por ejecución.
- Los datos crudos son inmutables. Las transformaciones escriben en `interim/` o `processed/`.
- Las ejecuciones usan identificadores únicos y no sobrescriben resultados previos.
- CPU es siempre un backend soportado. CUDA se detecta explícitamente y nunca se presupone.
- PyTorch es opcional y solo se añade cuando una arquitectura neuronal justifique su uso. No instalar torchvision sin dependencia concreta.
- No fijar dependencias hasta probar compatibilidad y wheels en Python 3.13.2. Registrar las versiones realmente instaladas.
- Las pruebas con señales sintéticas validan software, no hipótesis científicas ni rendimiento de diagnóstico.

## Puertas de calidad

Una fase solo puede marcarse como completada si se ejecutan los scripts afectados, `python -m pytest -q`, validaciones de datos pertinentes, pipeline desde terminal y notebook. Los resultados exportados y el manifiesto de ejecución deben inspeccionarse. Las limitaciones quedan registradas.

## Estado de aplicación

La estructura es el objetivo normativo. Los componentes no implementados deben permanecer identificados como pendientes; no se consideran existentes por figurar en este documento.
