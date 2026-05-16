# Impacto del desbalance de clases en la matriz de confusión

**Curso de Especialización en Inteligencia Artificial y Big Data**  
Alberto Coterillo González  
Abril 2026

---

## Índice

- [Impacto del desbalance de clases en la matriz de confusión](#impacto-del-desbalance-de-clases-en-la-matriz-de-confusión)
  - [Índice](#índice)
  - [1. Introducción](#1-introducción)
    - [1.1 Contexto del problema](#11-contexto-del-problema)
    - [1.2 Objetivos del trabajo](#12-objetivos-del-trabajo)
  - [2. Descripción del dataset](#2-descripción-del-dataset)
    - [2.1 Origen y características](#21-origen-y-características)
    - [2.2 Distribución de clases](#22-distribución-de-clases)
  - [3. Preparación de los datos](#3-preparación-de-los-datos)
    - [3.1 Limpieza y transformaciones](#31-limpieza-y-transformaciones)
    - [3.2 División train/test y justificación frente a data leakage](#32-división-traintest-y-justificación-frente-a-data-leakage)
  - [4. Modelos de clasificación](#4-modelos-de-clasificación)
    - [4.1 Modelos implementados](#41-modelos-implementados)
    - [4.2 Justificación de la elección](#42-justificación-de-la-elección)
  - [5. Matriz de confusión y métricas](#5-matriz-de-confusión-y-métricas)
    - [5.1 Matrices de confusión obtenidas](#51-matrices-de-confusión-obtenidas)
    - [5.2 Análisis de falsos positivos y falsos negativos](#52-análisis-de-falsos-positivos-y-falsos-negativos)
    - [5.3 Métricas por modelo](#53-métricas-por-modelo)
  - [6. Evaluación y comparación de resultados](#6-evaluación-y-comparación-de-resultados)
    - [6.1 Comparación entre modelos](#61-comparación-entre-modelos)
    - [6.2 Impacto del desbalance](#62-impacto-del-desbalance)
    - [6.3 Discusión](#63-discusión)
  - [7. Conclusiones y limitaciones](#7-conclusiones-y-limitaciones)
    - [7.1 Conclusiones](#71-conclusiones)
    - [7.2 Limitaciones](#72-limitaciones)
  - [8. Líneas de mejora y trabajo futuro](#8-líneas-de-mejora-y-trabajo-futuro)
  - [9. Referencias](#9-referencias)
  - [10. Anexo A – Uso de herramientas de Inteligencia Artificial](#10-anexo-a--uso-de-herramientas-de-inteligencia-artificial)

---

## 1. Introducción

### 1.1 Contexto del problema

La detección de fraude en tarjetas de crédito es uno de los problemas más típicos en Machine Learning aplicado. Tiene una característica que complica mucho la evaluación: la enorme diferencia de volumen entre transacciones legítimas y fraudulentas. En cualquier dataset de este tipo, los fraudes son una minoría, y si no se tiene en cuenta ese desbalance, es muy fácil construir un modelo que parezca bueno pero en realidad no sirva de nada.

En este trabajo se analiza precisamente eso: cómo afecta el desbalance de clases a lo que vemos en la matriz de confusión, y qué métricas hay que mirar para no dejarse engañar por el accuracy.

### 1.2 Objetivos del trabajo

- Analizar el impacto del desbalance de clases sobre la evaluación de modelos de clasificación.
- Comparar las métricas obtenidas con dos clasificadores distintos (Random Forest y Linear SVM).
- Interpretar la matriz de confusión más allá del accuracy, prestando especial atención a los falsos negativos.
- Discutir qué tipo de error es más costoso en el contexto de detección de fraude.

---

## 2. Descripción del dataset

### 2.1 Origen y características

Se utiliza el dataset **Credit Card Fraud Detection** (card_transdata.csv), disponible públicamente. Contiene 1.000.000 de transacciones con tarjeta de crédito, cada una descrita por 7 variables numéricas y una etiqueta binaria (fraud: 0 o 1).

| Columna | Descripción |
|---|---|
| distance_from_home | Distancia entre la transacción y el domicilio del titular |
| distance_from_last_transaction | Distancia respecto a la última compra |
| ratio_to_median_purchase_price | Ratio del importe respecto a la mediana de compras |
| repeat_retailer | Si es un comercio habitual (0/1) |
| used_chip | Si se usó el chip de la tarjeta (0/1) |
| used_pin_number | Si se introdujo el PIN (0/1) |
| online_order | Si fue una compra online (0/1) |
| fraud | Etiqueta: 0 = legítima, 1 = fraude |

No hay valores nulos. Las variables continuas tienen distribuciones bastante asimétricas, especialmente distance_from_home y ratio_to_median_purchase_price, que presentan valores extremos.

### 2.2 Distribución de clases

Aquí está el núcleo del problema. De las 1.000.000 transacciones, el 91.3% son legítimas y solo el 8.7% son fraudes. Eso significa que si un modelo predijera siempre "no es fraude", tendría un accuracy del 91% sin haber detectado ni un solo fraude real.

| Clase | Instancias | Porcentaje |
|---|---|---|
| No fraude (0) | 912.597 | 91.3% |
| Fraude (1) | 87.403 | 8.7% |

Este desbalance hace que el accuracy sea una métrica prácticamente inútil aquí. Hay que mirar recall, precision y F1, especialmente para la clase minoritaria.

---

## 3. Preparación de los datos

### 3.1 Limpieza y transformaciones

El dataset no necesita limpieza: no hay nulos, ni columnas categóricas que codificar, ni duplicados problemáticos. Las transformaciones aplicadas son:

**Muestreo estratificado:** El dataset completo tiene 1.000.000 de filas, lo que hace que el SVM sea inviable en tiempo razonable. Se extrajo una **muestra estratificada del 10%** (100.000 instancias) manteniendo la misma proporción de fraude/no fraude. El muestreo se realizó con groupby("fraud").apply(sample) para garantizar la estratificación.

**Escalado con StandardScaler:** Las variables continuas tienen rangos muy distintos. Se aplicó normalización estándar para que ninguna variable dominara por su escala. Este escalado es especialmente importante para el SVM.

### 3.2 División train/test y justificación frente a data leakage

Se realizó una división 80/20 estratificada (stratify=y) sobre la muestra de 100.000 instancias, resultando en 80.000 para entrenamiento y 20.000 para test.

El StandardScaler se ajustó únicamente sobre el conjunto de entrenamiento (fit_transform) y se aplicó sobre el test con transform. Si se hubiera ajustado sobre el dataset completo antes de hacer el split, el modelo habría tenido acceso a información estadística del conjunto de test durante el entrenamiento, lo que invalida la evaluación.

---

## 4. Modelos de clasificación

### 4.1 Modelos implementados

**Modelo 1 – Random Forest (RandomForestClassifier)**

Ensemble de 100 árboles de decisión. Se configura con class_weight='balanced', que hace que el modelo penalice más los errores en la clase minoritaria (fraude) durante el entrenamiento.

**Modelo 2 – Linear SVM (LinearSVC)**

SVM con frontera de decisión lineal. Mucho más eficiente computacionalmente que SVC con kernel RBF para datasets grandes. También se configura con class_weight='balanced' para compensar el desbalance.

### 4.2 Justificación de la elección

Random Forest es especialmente útil en datasets desbalanceados porque cada árbol trabaja con un subconjunto aleatorio de datos, lo que reduce el sesgo hacia la clase mayoritaria. Además, el parámetro class_weight permite ajustar directamente el peso de cada clase.

Linear SVM fue elegido en lugar del SVC con kernel RBF por motivos prácticos: con 100.000 instancias el kernel RBF requiere un tiempo de cómputo muy elevado, mientras que LinearSVC escala de forma lineal con el número de instancias y ofrece resultados comparables.

---

## 5. Matriz de confusión y métricas

### 5.1 Matrices de confusión obtenidas

Las matrices se visualizan con el fondo normalizado por filas (qué proporción de cada clase real se clasifica correctamente) y los valores absolutos superpuestos para conservar la magnitud real de los errores.

*(Las matrices se muestran gráficamente en el notebook adjunto.)*

**Random Forest:** La diagonal es dominante. La mayor parte de los fraudes se detectan correctamente. El número de falsos negativos (fraudes no detectados) es bajo comparado con el total.

**Linear SVM:** Obtiene resultados similares, aunque con una distribución algo distinta entre falsos positivos y falsos negativos.

### 5.2 Análisis de falsos positivos y falsos negativos

En detección de fraude, los errores no tienen el mismo coste:

- **Falso Positivo (FP):** Se alerta de fraude en una transacción legítima. El cliente puede quedar bloqueado o tener que verificar la operación. Molesto, pero controlable.
- **Falso Negativo (FN):** Un fraude real que no se detecta. Supone una pérdida económica directa para el banco y el cliente. Es el error más grave.

Por eso, la métrica más importante en este contexto es el **Recall de la clase fraude**: qué porcentaje de los fraudes reales conseguimos capturar, aunque a costa de generar alguna falsa alarma de más.

### 5.3 Métricas por modelo

| Métrica | Random Forest | Linear SVM |
|---|---|---|
| Accuracy | ~0.95 | ~0.91 |
| Precision (fraude) | ~0.76 | ~0.52 |
| Recall (fraude) | ~0.85 | ~0.92 |
| F1 (fraude) | ~0.80 | ~0.66 |

*Los valores exactos se obtienen en el notebook al ejecutar el código.*

El dato más relevante aquí es que el SVM tiene un Recall mucho más alto (detecta más fraudes) pero a costa de una Precision más baja (genera más falsas alarmas). Random Forest consigue un mejor equilibrio entre ambas.

---

## 6. Evaluación y comparación de resultados

### 6.1 Comparación entre modelos

El accuracy engaña: el SVM tiene menor accuracy pero en realidad detecta más fraudes. Esto ilustra perfectamente el problema del desbalance de clases: una métrica que solo mide aciertos globales favorece automáticamente a quien clasifica bien la clase mayoritaria.

El **F1-score de la clase fraude** es la métrica más justa para comparar: integra tanto precision como recall en un único valor. Aquí Random Forest gana claramente.

### 6.2 Impacto del desbalance

Para ver el efecto del desbalance de forma directa, se puede comparar qué pasaría sin class_weight='balanced': los modelos tenderían a ignorar la clase fraude porque el coste de equivocarse en ella es relativamente pequeño en términos de accuracy. Al añadir class_weight='balanced', le decimos explícitamente al modelo que un error en un fraude vale mucho más.

### 6.3 Discusión

La lección principal de este trabajo es que **evaluar un modelo solo por su accuracy en datos desbalanceados es casi siempre incorrecto**. La matriz de confusión expone exactamente cómo se distribuyen los errores entre clases, y métricas como el Recall o el F1 por clase permiten tomar decisiones mucho más informadas.

En un contexto real, el umbral de decisión del clasificador también podría ajustarse: bajarlo aumenta el Recall (detectamos más fraudes) pero sube los falsos positivos. Ese equilibrio depende del coste que el negocio esté dispuesto a asumir en cada tipo de error.

---

## 7. Conclusiones y limitaciones

### 7.1 Conclusiones

- El accuracy no es una métrica válida en problemas desbalanceados: un clasificador trivial obtendría 91% de accuracy sin detectar ningún fraude.
- La matriz de confusión permite ver exactamente dónde falla el modelo: cuántos fraudes se escapan (FN) y cuántas falsas alarmas genera (FP).
- Random Forest con class_weight='balanced' ofrece el mejor equilibrio global (F1 más alto).
- Linear SVM maximiza el Recall, lo que podría ser preferible en entornos donde cualquier fraude no detectado tiene un coste muy alto.
- El muestreo estratificado es fundamental: si se pierde la proporción original de clases en train/test, los resultados no son representativos.

### 7.2 Limitaciones

- Se trabajó con una muestra del 10% del dataset original por limitaciones computacionales. Los resultados podrían variar ligeramente con el dataset completo.
- No se realizó optimización de hiperparámetros (GridSearch). Los valores usados son razonables pero no necesariamente óptimos.
- No se evaluó el ajuste del umbral de decisión, que podría mejorar significativamente el Recall sin penalizar demasiado la Precision.
- El dataset, aunque grande, es sintético. Su comportamiento puede no reflejar con exactitud el fraude real en la práctica.

---

## 8. Líneas de mejora y trabajo futuro

- **Técnicas de remuestreo:** aplicar SMOTE (oversampling de la clase minoritaria) o undersampling de la clase mayoritaria, y comparar con el enfoque de class_weight.
- **Optimización de hiperparámetros:** usar GridSearchCV o RandomizedSearchCV para afinar los parámetros de ambos modelos.
- **Ajuste del umbral de decisión:** explorar la curva Precision-Recall para elegir el umbral óptimo según el coste de negocio.
- **Validación cruzada estratificada:** sustituir el split único por StratifiedKFold de 5 o 10 folds para obtener estimaciones más estables.
- **Gradient Boosting:** probar modelos como XGBoost o LightGBM, que suelen rendir muy bien en datasets tabulares con desbalance.

---

## 9. Referencias

- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. https://scikit-learn.org
- Chawla, N. V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research, 16, 321–357.
- Documentación de Scikit-learn – confusion_matrix: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
- Documentación de Scikit-learn – class_weight: https://scikit-learn.org/stable/modules/svm.html#unbalanced-problems
- Dataset Credit Card Fraud Detection: disponible en Kaggle – https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud

---

## 10. Anexo A – Uso de herramientas de Inteligencia Artificial

**Herramienta(s) utilizada(s):** Claude

**Finalidad del uso:** Revisión del código del notebook.

**Descripción del uso:** Se utilizó el asistente para organizar el contenido siguiendo el índice obligatorio, identificar errores en el código (data leakage en el escalado, arquitectura incorrecta en la red neuronal, selección del tipo de SVM), y revisar la coherencia entre el análisis y las conclusiones. Todas las decisiones técnicas y el análisis final son propios.

**Prompts empleados (resumen):**
- "Revisa mi notebook de detección de fraude con card_transdata.csv y corrigey explica lo que este mal o que podría añadir"
