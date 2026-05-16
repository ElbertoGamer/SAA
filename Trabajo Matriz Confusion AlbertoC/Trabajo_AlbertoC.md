# Impacto del desbalance de clases en la matriz de confusión

**Curso de Especialización en Inteligencia Artificial y Big Data**  
Alberto Coterillo González  
2025-2026

---

## Índice

1. [Introducción](#1-introducción)
   - 1.1 [Contexto del problema](#11-contexto-del-problema)
   - 1.2 [Objetivos del trabajo](#12-objetivos-del-trabajo)
2. [Descripción del dataset](#2-descripción-del-dataset)
   - 2.1 [Origen y características](#21-origen-y-características)
   - 2.2 [Distribución de clases](#22-distribución-de-clases)
3. [Preparación de los datos](#3-preparación-de-los-datos)
   - 3.1 [Limpieza y transformaciones](#31-limpieza-y-transformaciones)
   - 3.2 [División train/test y justificación frente a data leakage](#32-división-traintest-y-justificación-frente-a-data-leakage)
4. [Modelos de clasificación](#4-modelos-de-clasificación)
   - 4.1 [Modelos implementados](#41-modelos-implementados)
   - 4.2 [Justificación de la elección](#42-justificación-de-la-elección)
5. [Matriz de confusión y métricas](#5-matriz-de-confusión-y-métricas)
   - 5.1 [Matrices de confusión obtenidas](#51-matrices-de-confusión-obtenidas)
   - 5.2 [Análisis de falsos positivos y falsos negativos](#52-análisis-de-falsos-positivos-y-falsos-negativos)
   - 5.3 [Métricas por modelo](#53-métricas-por-modelo)
6. [Evaluación y comparación de resultados](#6-evaluación-y-comparación-de-resultados)
   - 6.1 [Comparación entre modelos](#61-comparación-entre-modelos)
   - 6.2 [Escenario desbalanceado vs escenario balanceado](#62-escenario-desbalanceado-vs-escenario-balanceado)
   - 6.3 [Validación cruzada estratificada (StratifiedKFold)](#63-validación-cruzada-estratificada-stratifiedkfold)
   - 6.4 [Discusión](#64-discusión)
7. [Conclusiones y limitaciones](#7-conclusiones-y-limitaciones)
   - 7.1 [Conclusiones](#71-conclusiones)
   - 7.2 [Limitaciones](#72-limitaciones)
8. [Líneas de mejora y trabajo futuro](#8-líneas-de-mejora-y-trabajo-futuro)
9. [Referencias](#9-referencias)
10. [Anexo A – Uso de herramientas de Inteligencia Artificial](#10-anexo-a--uso-de-herramientas-de-inteligencia-artificial)

---

## 1. Introducción

### 1.1 Contexto del problema

Cuando un banco analiza millones de transacciones al día, la inmensa mayoría son completamente normales. Los fraudes existen, pero son una minoría pequeña. Ese desequilibrio, que en apariencia parece un detalle, tiene un impacto enorme en cómo se entrena y se evalúa un modelo de Machine Learning.

El problema es sencillo de entender: si el 91% de las transacciones son legítimas, un modelo que siempre responda "no es fraude" acertaría el 91% de las veces. En términos de accuracy, ese modelo parecería bueno. Pero en la práctica no detectaría absolutamente ningún fraude. La matriz de confusión es la herramienta que permite ver esto con claridad, porque no solo muestra cuántas cosas se aciertan, sino también cómo y dónde se falla.

En este trabajo se estudia precisamente ese efecto: cómo el desbalance entre clases distorsiona la evaluación de un clasificador, qué métricas son realmente útiles en este contexto, y qué diferencia hay entre entrenar con datos desbalanceados frente a un escenario artificialmente equilibrado.

### 1.2 Objetivos del trabajo

- Analizar cómo afecta el desbalance de clases a la evaluación de modelos mediante la matriz de confusión.
- Comparar el comportamiento de dos clasificadores (Random Forest y Linear SVM) en un dataset con alta proporción de desbalance.
- Comparar los resultados obtenidos en un escenario desbalanceado frente a uno balanceado artificialmente.
- Interpretar los errores del modelo (falsos positivos y falsos negativos) en el contexto real de la detección de fraude.
- Validar los resultados con validación cruzada estratificada (StratifiedKFold).

---

## 2. Descripción del dataset

### 2.1 Origen y características

Se utiliza el dataset Credit Card Fraud Detection (card_transdata.csv), disponible públicamente en Kaggle. Contiene 1.000.000 de transacciones con tarjeta de crédito, cada una descrita por 7 variables numéricas y una etiqueta binaria (fraud: 0 o 1).

| Columna | Descripción |
|---|---|
| distance_from_home | Distancia entre la transacción y el domicilio del titular |
| distance_from_last_transaction | Distancia respecto a la última compra |
| ratio_to_median_purchase_price | Ratio del importe respecto a la mediana de compras del titular |
| repeat_retailer | Si es un comercio en el que ya ha comprado antes (0/1) |
| used_chip | Si se usó el chip de la tarjeta (0/1) |
| used_pin_number | Si se introdujo el PIN (0/1) |
| online_order | Si fue una compra online (0/1) |
| fraud | Etiqueta objetivo: 0 = transacción legítima, 1 = fraude |

No hay valores nulos en ninguna columna. Las variables continuas presentan distribuciones asimétricas con valores extremos, especialmente distance_from_home y ratio_to_median_purchase_price, lo que indica que los fraudes tienden a ocurrir en compras inusuales en importe o localización.

### 2.2 Distribución de clases

Aquí está el núcleo del problema. De las 1.000.000 transacciones, el 91.26% son legítimas y solo el 8.74% son fraudes. Eso significa que un modelo que respondiera siempre "no es fraude" tendría un accuracy del 91% sin haber detectado ni un solo caso real.

| Clase | Instancias | Porcentaje |
|---|---|---|
| No fraude (0) | 912.597 | 91.26% |
| Fraude (1) | 87.403 | 8.74% |

La proporción aproximada es de 10 transacciones legítimas por cada fraude. Este nivel de desbalance es habitual en detección de fraude, y es suficiente para que el accuracy se vuelva una métrica completamente inútil como indicador de rendimiento.

![Distribucion](distribucion.png)

---

## 3. Preparación de los datos

### 3.1 Limpieza y transformaciones

El dataset no requiere limpieza: no hay valores nulos, columnas categóricas que codificar ni duplicados relevantes. Las transformaciones aplicadas son:

**Muestra:** Con 1.000.000 de filas el entrenamiento del SVM sería inviable en tiempo razonable. Se extrajo una muestra estratificada del 10% (100.000 instancias) usando groupby("fraud").apply(sample), de forma que la proporción de fraude/no fraude se mantiene exactamente igual en la muestra.

**Escalado con StandardScaler:** Las variables continuas tienen rangos muy distintos entre sí. Se aplicó normalización estándar (media 0, desviación 1) para que ninguna variable dominara al resto por su escala. Esto es especialmente importante para el SVM, que es sensible a la magnitud de las características.

### 3.2 División train/test y justificación frente a data leakage

Se realizó una división 80/20 estratificada (stratify=y) sobre la muestra de 100.000 instancias, resultando en 80.000 para entrenamiento y 20.000 para test. La estratificación garantiza que ambos subconjuntos mantienen la misma proporción de fraudes (≈8.74%).

El StandardScaler se ajustó únicamente sobre el conjunto de entrenamiento con fit_transform, y se aplicó sobre el test con transform sin volver a ajustar. Si se hubiera calculado la media y desviación sobre el dataset completo antes del split, el modelo habría tenido acceso indirecto a información del conjunto de evaluación durante el entrenamiento. Eso se conoce como data leakage y hace que los resultados sean optimistas y no representativos del rendimiento real.

---

## 4. Modelos de clasificación

### 4.1 Modelos implementados

**Modelo 1 – Random Forest (RandomForestClassifier)**

Conjunto de 100 árboles de decisión que votan por mayoría. Cada árbol se entrena sobre una muestra aleatoria del dataset con reemplazo, lo que añade diversidad y reduce el sesgo hacia la clase mayoritaria. Se configura con class_weight='balanced', que hace que internamente el modelo pese más los errores cometidos en la clase de fraude.

**Modelo 2 – Linear SVM (LinearSVC)**

Clasificador de margen máximo con frontera de decisión lineal. Se eligió la versión lineal en lugar del SVC con kernel RBF porque con 100.000 instancias el kernel RBF requiere un tiempo de cómputo muy elevado, mientras que LinearSVC es mucho más rápido y ofrece resultados comparables en datos de alta dimensión. También se configura con class_weight='balanced'.

### 4.2 Justificación de la elección

Ambos modelos pueden trabajar con datos desbalanceados a través del parámetro class_weight='balanced', que ajusta automáticamente los pesos de cada clase en función de su frecuencia. Esto permite que el modelo no ignore la clase minoritaria durante el entrenamiento.

Se eligieron estos dos modelos porque representan enfoques muy distintos: Random Forest divide el espacio de características mediante múltiples árboles, mientras que SVM busca el margen de separación óptimo entre clases. Contrastarlos permite ver si el tipo de modelo afecta a la distribución de errores o si el desbalance domina sobre esa diferencia.

---

## 5. Matriz de confusión y métricas

### 5.1 Matrices de confusión obtenidas

Las matrices se visualizan con el fondo normalizado por filas — el color refleja qué porcentaje de cada clase real se clasifica correctamente — y los valores absolutos superpuestos para no perder la magnitud real de los errores.

![Matrices](matrices%20de%20confusion.png)

**Random Forest:** La diagonal es muy dominante. La mayor parte de los fraudes se detectan correctamente. Los errores fuera de la diagonal son reducidos.

**Linear SVM:** "Detecta más fraudes", pero a costa de generar más falsas alarmas. La distribución de errores es diferente a la del Random Forest, aunque el total de errores es similar.

### 5.2 Análisis de falsos positivos y falsos negativos

En detección de fraude, no todos los errores cuestan igual. Entender la diferencia es fundamental para interpretar la matriz de confusión:

- **Verdadero Positivo (TP):** fraude detectado correctamente. Lo que queremos maximizar.
- **Verdadero Negativo (TN):** transacción legítima identificada correctamente.
- **Falso Positivo (FP):** transacción legítima clasificada como fraude. El cliente recibe una alerta innecesaria o su tarjeta queda bloqueada. Es molesto, pero el banco puede corregirlo fácilmente.
- **Falso Negativo (FN):** fraude real que el modelo no detecta. La transacción pasa sin que nadie la frene. Supone una pérdida económica directa y es el error más grave en este contexto.

Por eso, la métrica más relevante aquí es el Recall de la clase fraude: qué porcentaje de los fraudes reales conseguimos capturar, aunque eso implique generar alguna falsa alarma de más.

### 5.3 Métricas por modelo

| Métrica | Random Forest | Linear SVM |
|---|---|---|
| Accuracy | ~0.99 | ~0.93 |
| Precision (fraude) | ~1 | ~0.58 |
| Recall (fraude) | ~0.99 | ~0.94 |
| F1 (fraude) | ~0.99 | ~0.72 |

*(Los valores exactos se obtienen en el notebook al ejecutar el código)*

![Metricas](Metricas.png)

El SVM tiene un Recall muy alto, pero a costa de una Precision muy baja, lo que significa muchas más falsas alarmas. Random Forest consigue un equilibrio más razonable entre ambas, reflejado en un F1 más alto.

---

## 6. Evaluación y comparación de resultados

### 6.1 Comparación entre modelos

El accuracy engaña: el SVM tiene menor accuracy que Random Forest, pero en realidad detecta fraudes similarmente. Esto ilustra perfectamente el problema del desbalance: una métrica global favorece automáticamente a quien clasifica bien la clase mayoritaria, aunque sea a costa de ignorar la minoritaria.

El F1-score de la clase fraude es la métrica más equilibrada para comparar en este contexto. Random Forest obtiene un F1 claramente superior, lo que indica que gestiona mejor el balance entre detectar fraudes y no generar demasiadas falsas alarmas.

### 6.2 Escenario desbalanceado vs escenario balanceado

Para ver el efecto del desbalance de forma directa, se entrenó un segundo Random Forest sobre un dataset artificialmente balanceado, creado mediante undersampling de la clase mayoritaria: se redujo el número de transacciones legítimas hasta igualar el de fraudes (~87.000 instancias de cada clase).

Comparando las dos matrices de confusión se observa claramente cómo cambia el comportamiento del modelo:

- Con datos desbalanceados y class_weight='balanced': el modelo es más conservador, genera menos falsas alarmas (FP más bajos) y tiene una Precision más alta.
- Con datos balanceados por undersampling: el modelo detecta más fraudes en términos absolutos (TP más altos), pero también genera más falsas alarmas. El Recall sube, pero la Precision baja.

Esto muestra que balancear los datos no siempre mejora el resultado final — depende de qué tipo de error sea más costoso para el negocio. En este caso, class_weight='balanced' ofrece un mejor equilibrio sin necesidad de descartar datos útiles.

### 6.3 Validación cruzada estratificada (StratifiedKFold)

Para confirmar que los resultados no son fruto de una partición concreta, se validaron ambos modelos con StratifiedKFold de 5 folds. La versión estratificada es imprescindible aquí: un KFold estándar podría concentrar la mayoría de los fraudes en uno o dos folds y hacer que los resultados no fueran representativos.

Los resultados muestran que ambos modelos son estables a lo largo de los cinco folds, con poca varianza entre ellos. Esto confirma que los resultados obtenidos con el split 80/20 son fiables y no dependían de cómo se partieron los datos.

### 6.4 Discusión

La conclusión más importante de este trabajo es que evaluar un modelo solo por su accuracy en datos desbalanceados es prácticamente inútil. La matriz de confusión permite ver exactamente dónde falla el modelo y qué tipo de errores comete, y métricas como el Recall o el F1 por clase dan información mucho más relevante para tomar decisiones.

En un caso real, también se podría ajustar el umbral de decisión del clasificador: bajarlo hace que el modelo alerte ante la menor sospecha (más Recall, más FP), mientras que subirlo hace al modelo más selectivo (más Precision, más FN). Ese equilibrio depende de lo que el negocio esté dispuesto a asumir.

---

## 7. Conclusiones y limitaciones

### 7.1 Conclusiones

- Con un desbalance del 91%/9%, el accuracy es una métrica completamente engañosa. Un clasificador trivial que siempre prediga "no fraude" obtendría 91% de accuracy sin detectar nada.
- La matriz de confusión expone con claridad qué tipo de errores comete el modelo: cuántos fraudes se escapan (FN) y cuántas falsas alarmas genera (FP).
- Comparar el escenario desbalanceado con uno balanceado por undersampling muestra que la distribución de errores cambia de forma visible según cómo se preparan los datos.
- class_weight='balanced' es una alternativa más eficiente al undersampling: no descarta datos y en este caso produce mejores resultados globales.
- La validación cruzada estratificada confirma que los resultados son estables y no dependen de una partición concreta de los datos.
- Random Forest obtiene el mejor F1 de la clase fraude. Linear SVM maximiza el Recall(No en este caso), lo que podría ser preferible si el coste de un fraude no detectado es muy alto.

### 7.2 Limitaciones

- Se trabajó con una muestra del 10% del dataset por limitaciones computacionales. Los resultados podrían variar ligeramente con el dataset completo.
- No se realizó optimización de hiperparámetros sistemática. Los valores utilizados son razonables pero no garantizan el mejor resultado posible.
- El dataset es sintético, por lo que su comportamiento puede no reflejar fielmente patrones de fraude reales.
- No se exploró el ajuste del umbral de decisión, que permitiría afinar el balance entre Precision y Recall según el criterio del negocio.

---

## 8. Líneas de mejora y trabajo futuro

- **SMOTE:** técnica de oversampling que genera ejemplos sintéticos de la clase minoritaria, como alternativa al undersampling. Permite balancear sin descartar datos reales y merece una comparación directa con el enfoque de class_weight.
- **Optimización de hiperparámetros:** usar GridSearchCV optimizando directamente el F1 de la clase fraude en lugar del accuracy, para no caer en la misma trampa que se ha analizado a lo largo del trabajo.
- **Ajuste del umbral de decisión:** explorar la curva Precision-Recall y elegir el umbral óptimo en función del coste relativo de cada tipo de error.
- **Gradient Boosting:** probar XGBoost o LightGBM, que suelen rendir especialmente bien en datasets tabulares con desbalance y permiten ajustar también el peso de las clases.
- **Aplicar al dataset completo:** con más recursos o usando herramientas de computación distribuida (Spark), repetir el análisis sobre el millón de transacciones original para verificar si los resultados se mantienen.

---

## 9. Referencias

- Documentación de Scikit-learn: https://scikit-learn.org
- Documentación de Scikit-learn – confusion_matrix: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
- Documentación de Scikit-learn – Clases desbalanceadas: https://scikit-learn.org/stable/modules/svm.html#unbalanced-problems
- Documentación de Scikit-learn – StratifiedKFold: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
- Dataset Credit Card Fraud Detection: Kaggle - https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud

---

## 10. Anexo A – Uso de herramientas de Inteligencia Artificial

**Herramientas utilizadas:** Claude

**Finalidad del uso:** Asistencia en la estructura y revisión del código del notebook.

**Descripción del uso:** Se utilizó el asistente para identificar errores en el código original y explicar funciones desconocidas y parámetros. La interpretación de algunos resultados, las decisiones metodológicas y las conclusiones son propias.

**Prompts empleados (resumen):**
- "Revisa mi notebook de detección de fraude con card_transdata.csv, corrígelo y muestrame como aplicar (StratifiedKFold, comparación balanceado vs desbalanceado)."
- "Explica que debería poner en cada apartado de la memoria del markdown para guiarme. "
