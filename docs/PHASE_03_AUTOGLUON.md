# Informe de fase 03 — integración de AutoGluon Tabular

**Fecha:** 2026-12-06  
**Repositorio:** ValentinoAlvarado/SINELEC-2026-P03-Motor-Fault-Diagnosis

## Auditoría previa

Se inspeccionaron pyproject.toml, los módulos de configuración, esquema, métricas, evaluación, procesamiento, CLI, YAML, notebook, pruebas y manifiestos de fuentes.

El contrato existente identifica:
- Target: severity.
- Fold exterior: Leave-One-Load-Out por load_w.
- Unidad primaria de métrica: adquisición, mediante voto mayoritario de ventanas.
- Baselines: Extra Trees y SVM-RBF.
- Métricas: macro-F1, balanced accuracy, accuracy, matriz de confusión y reporte por clase (incluye recall/sensibilidad).
- No existe todavía una tabla real de características ni columnas de modalidad validadas.

El historial de Actions más reciente terminó en failure con job sin steps, steps=null y logs no disponibles. Esto no permite afirmar que pytest haya ejecutado ni atribuir el fallo a la implementación. No se ha ejecutado pytest en el entorno local del usuario.

## Archivos creados

- src/p03/models/__init__.py
- src/p03/models/autogluon_trainer.py
- scripts/train_autogluon.py
- configs/autogluon.yaml
- tests/integration/test_autogluon_training.py
- tests/unit/test_autogluon_cli.py
- docs/PHASE_03_AUTOGLUON.md

## Archivos modificados

- pyproject.toml: extra opcional autogluon con autogluon.tabular==1.6.1.
- src/p03/experiment.py: helper iter_leave_one_group_out compartido por los baselines y AutoGluon.
- notebooks/01_experimentation.ipynb: sección AutoGluon opt-in, desactivada por defecto.
- tests/pipeline/test_notebook_contract.py: contrato de sección y flag explícito.
- tests/integration/test_autogluon_training.py: pruebas de configuración, leakage y predictor simulado.
- README.md: instalación, contrato experimental, columnas esperadas y bloqueos.

## Funcionalidades

1. AutoGluon Tabular se importa de forma diferida. La instalación no es obligatoria para usar los baselines.
2. El problema se declara como multiclass y la métrica interna como f1_macro.
3. Se crean predictores independientes por modalidad y por fold exterior.
4. El fold exterior se obtiene del mismo iterador LOLO compartido con los baselines.
5. AutoGluon recibe una clave compuesta de carga + adquisición como parámetro groups. La API documentada de AutoGluon usa LeaveOneGroupOut para bagging agrupado. Las ventanas de una adquisición no se reparten aleatoriamente entre folds internos.
6. Se prevalidan las clases en cada partición interna; si eliminar una adquisición deja una clase ausente, se bloquea el entrenamiento.
7. Los identificadores, target, grupo, índice de ventana y nombres de columnas que sugieren información temporal/posterior no pueden ser predictores.
8. Los predictores reciben solo las variables de su modalidad.
9. El test de carga retenida no se entrega a fit() ni a leaderboard(). Solo se utiliza para predicción y evaluación final.
10. Se comparan Extra Trees y SVM-RBF con las mismas variables y los mismos folds exteriores, sin CORAL.
11. Se exportan leaderboard interno por fold, predicciones por ventana, predicciones por adquisición, métricas, comparaciones y manifiesto.
12. No se calcula importancia de variables: no se ha definido todavía un protocolo independiente y no se utilizará el test para producirla.

## Configuración

La dependencia se instala mediante el extra opcional:

```powershell
python -m pip install -e ".[autogluon]"
```

La configuración inicial utiliza medium_quality, 600 segundos por fold, bagging agrupado activado con num_bag_folds=3, cero niveles de stacking y CPU. Al utilizar groups, AutoGluon documenta LeaveOneGroupOut; el número real de particiones internas corresponde al número de adquisiciones únicas y no necesariamente al valor nominal 3. El número de folds internos y niveles de stacking son configurables en YAML, pero bagging agrupado es obligatorio.

AutoGluon 1.6.1 documenta soporte para Python 3.13 y Windows. La compatibilidad de la instalación efectiva debe comprobarse en el entorno Windows del repositorio. No se instaló ni modificó Python o PyTorch.

La API pública documentada no expone un argumento superior random_seed en TabularPredictor.fit. Se registran y siembran Python/NumPy, pero no se promete determinismo total de todos los backends.

## Estado de ejecución y datos

No se instaló AutoGluon ni se ejecutó el entrenamiento. La tabla data/processed/features.csv no está en el repositorio. La configuración requiere columnas de vibración con prefijo vibration__ y corriente con prefijo current__; el pipeline actual de señales todavía no construye esas columnas namespaced. No se deben renombrar variables sin documentar su origen.

El CLI devuelve BLOCKED y código 2 si la tabla no existe, sin crear modelos, métricas, predicciones o manifiestos científicos.

La integración de AutoGluon no habilita fusión multimodal ni CORAL.

## Pruebas

Se añadieron pruebas con un predictor simulado para comprobar el contrato de integración, particiones agrupadas, columnas protegidas, predicción, métricas y persistencia. Estas pruebas no demuestran compatibilidad real del paquete AutoGluon instalado.

No hay un resultado pytest verde verificable: los runners de GitHub Actions aparecen sin pasos ni logs disponibles, y no se ejecutaron comandos en el entorno local.

## Limitaciones y siguientes tareas

1. Ejecutar pip install -e ".[dev,autogluon]" en el entorno virtual Python 3.13.2 de Windows y pip check.
2. Ejecutar pytest localmente y corregir los errores reales.
3. Auditar la tabla real y definir nombres de variables de vibración y corriente con trazabilidad.
4. Ejecutar el CLI con datos reales; comprobar bagging agrupado en la versión instalada.
5. Comparar las métricas por adquisición de AutoGluon, Extra Trees y SVM-RBF.
6. Evaluar sensibilidad por clase y matrices de confusión, sin selección por test.
7. Solo después considerar importancia de variables mediante protocolo independiente.
