# Análisis de postura en recién nacidos prematuros basado en videos para el pronóstico de trastornos del neurodesarrollo

## Descripción del proyecto

Este repositorio contiene el código desarrollado para el trabajo de título *«Análisis de postura en recién nacidos prematuros basado en videos para el pronóstico de trastornos del neurodesarrollo»*, realizado para obtener el título de Ingeniero Civil en Computación de la Universidad de Chile.

El proyecto explora la aplicación de técnicas de **visión computacional y aprendizaje automático** para analizar videos de recién nacidos prematuros, estimar su postura, extraer características cuantitativas de sus movimientos y desarrollar modelos capaces de clasificar patrones de movimiento general.

La iniciativa busca explorar herramientas computacionales que complementen la evaluación clínica y contribuyan al desarrollo de métodos de detección temprana de posibles trastornos del neurodesarrollo.

## Objetivos

- **Estimación de pose:** procesar videos de recién nacidos mediante técnicas de visión computacional para identificar puntos anatómicos y representar su postura.
- **Extracción de características:** obtener descriptores cuantitativos que permitan caracterizar patrones de postura y movimiento.
- **Clasificación:** desarrollar modelos de aprendizaje automático para distinguir entre patrones de movimiento normales y anormales.
- **Integración de información:** explorar el aporte de combinar características extraídas de videos con antecedentes clínicos mediante modelos híbridos.

## Tecnologías

<!-- Personalizar según las versiones y herramientas definitivas -->

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

## Metodología

El proyecto contempla tres componentes principales:

1. **Análisis clínico:** utilización de antecedentes clínicos para entrenar modelos de clasificación.
2. **Análisis de video:** estimación de pose, extracción de características posturales y análisis de patrones de movimiento.
3. **Modelo híbrido:** integración de características visuales y clínicas para explorar el aporte complementario de ambas fuentes de información.

## Resultados

Se evaluaron modelos de Regresión Logística (RL) y Support Vector Machine (SVM) utilizando tres fuentes de información: antecedentes clínicos, características extraídas mediante estimación de pose y una combinación de ambas (modelo híbrido).

La evaluación se realizó mediante validación cruzada anidada, agrupada por paciente. Los resultados corresponden a la media y desviación estándar de los folds externos.

### Experimento 1: Normal vs. Anormal

Clasificación de recién nacidos según patrones de movimiento normales y anormales.

| Clasificador | Modelo | AUC | Sensibilidad | Especificidad |
|:--|:--:|--:|--:|--:|
| Antecedentes clínicos | RL | 0.713 ± 0.063 | 0.529 ± 0.160 | 0.673 ± 0.098 |
| Antecedentes clínicos | SVM | 0.540 ± 0.187 | 0.619 ± 0.286 | 0.400 ± 0.160 |
| **Estimación de pose** | **RL** | **0.850 ± 0.044** | **0.798 ± 0.076** | 0.645 ± 0.163 |
| Estimación de pose | SVM | 0.846 ± 0.061 | 0.793 ± 0.138 | 0.678 ± 0.190 |
| Híbrido | RL | 0.813 ± 0.089 | 0.783 ± 0.183 | **0.746 ± 0.172** |
| Híbrido | SVM | 0.836 ± 0.103 | 0.777 ± 0.070 | 0.667 ± 0.163 |

### Experimento 2: Sincrónico Rígido vs. Pobre Repertorio

Clasificación diferencial entre los dos patrones de movimiento anormal evaluados.

| Clasificador | Modelo | AUC | Sensibilidad | Especificidad |
|:--|:--:|--:|--:|--:|
| Antecedentes clínicos | RL | 0.828 ± 0.210 | 0.550 ± 0.411 | 0.900 ± 0.224 |
| Antecedentes clínicos | SVM | 0.858 ± 0.195 | 0.783 ± 0.217 | **0.900 ± 0.224** |
| **Estimación de pose** | **RL** | **0.933 ± 0.149** | 0.817 ± 0.170 | 0.733 ± 0.435 |
| Estimación de pose | SVM | 0.867 ± 0.183 | 0.867 ± 0.298 | 0.733 ± 0.435 |
| Híbrido | RL | 0.858 ± 0.149 | 0.817 ± 0.291 | 0.700 ± 0.298 |
| Híbrido | SVM | 0.786 ± 0.200 | **0.883 ± 0.162** | 0.533 ± 0.274 |

*Los valores en negrita indican el mejor desempeño obtenido para cada métrica.*


## Estructura del repositorio

```text
Proyecto/
└── src/
    ├── clinical_classifier/                # Clasificación basada en antecedentes clínicos
    │   ├── optimizers/
    │   ├── optimizers90/
    │   ├── eda.py
    │   └── eval_utils.py
    │
    ├── posture_classifier/                 # Estimación de pose y análisis de movimientos
    │   ├── mediapipe/
    │   ├── descriptors_validation/
    │   ├── descriptors_visualization/
    │   ├── exploratory/
    │   ├── optimizers/
    │   ├── optimizers90/
    │   ├── create_dataset_index.py
    │   ├── create_features_dataset.py
    │   ├── descriptors.py
    │   └── eval_utils.py
    │
    ├── hybrid_classifier/                   # Integración de características clínicas y visuales
    │   ├── optimizers/
    │   ├── optimizers90/
    │   ├── early_fusion_dataset.py
    │   └── eval_utils.py
    │
    ├── statistical_comparison/              # Comparación estadística de resultados
    │
    └── utils/                               # Funciones y utilidades compartidas
```

## Consideraciones

Este proyecto tiene fines académicos y de investigación. Los modelos desarrollados no constituyen herramientas de diagnóstico médico ni reemplazan la evaluación de profesionales de salud.

Los datos clínicos y audiovisuales están sujetos a consideraciones éticas y de confidencialidad.

## Autor

**Oscar Mariqueo Navarro**  
Ingeniero Civil en Computación — Universidad de Chile

