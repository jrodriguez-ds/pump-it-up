# 💧 Pump it Up: Data Mining the Water Table

Predicción del estado operativo de bombas de agua en Tanzania — Competencia [DrivenData](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/).

## Resultado

| Métrica | Valor |
|---|---|
| **Score oficial (mejor)** | **0.8264** |
| **Mejor submission** | S28 — Stacking RF + LightGBM (meta: Regresión Logística) |
| **Total de submissions** | 30 iteraciones documentadas |

---

## Problema

Clasificación multiclase con tres categorías:

- `functional` — bomba operativa (54.3% del dataset)
- `non functional` — bomba fuera de servicio (38.4%)
- `functional needs repair` — operativa pero con problemas (7.3%)

El dataset contiene ~59,400 registros con aproximadamente 40 variables sobre ubicación geográfica, tipo de instalación, gestión, calidad del agua y condiciones de pago.

---

## Proceso y decisiones clave

### 1. Exploración y calidad de datos
- Detección de **ceros disfrazados de missing** en variables críticas: `construction_year`, `longitude`, `latitude`, `gps_height`, `population`
- Análisis de cardinalidad y variables redundantes (p.ej. `payment` y `payment_type` con conteos idénticos)
- Identificación de variables con un único valor (`recorded_by`) eliminadas antes del modelado
- Análisis de interacciones entre variables categóricas usando varianza de tasa de funcionalidad como métrica de potencial predictivo

### 2. Preprocesamiento
- Fusión de categorías semánticamente equivalentes (`rope pump` → `handpump`)
- Imputación con mediana para numéricas (robusta ante outliers) y categoría `unknown` para categóricas
- Extracción de features binarias a partir de columnas con alta tasa de missing (`tiene_nombre`, `tiene_scheme`)
- Eliminación de variables jerárquicamente redundantes mediante análisis de ratio de cardinalidad

### 3. Feature Engineering
- `edad_bomba`: diferencia entre año de registro y año de construcción
- `qty_wpt`: interacción `quantity_group × waterpoint_type` — 3ª variable más importante en el modelo final
- 6 interacciones adicionales evaluadas y descartadas por no mejorar el score oficial

### 4. Encoding
- **Frequency encoding con doble pasada** para variables de alta cardinalidad (`funder`, `installer`, `subvillage`, `ward`, `lga`)
- Alternativas evaluadas: target encoding (Smoothed Bayesian), TargetEncoder de sklearn, CatBoost nativo
- LabelEncoder para el resto de variables categóricas

### 5. Tratamiento del desbalance
- `class_weight='balanced'` en Random Forest: mejora recall en clase minoritaria sin comprometer accuracy global
- SMOTEENN evaluado y descartado: el recall de `functional needs repair` subió a 0.86 pero el accuracy global cayó a 0.7356

### 6. Modelos evaluados

| Modelo | Score oficial |
|---|---|
| Random Forest (S23) | 0.8197 |
| LightGBM (S26) | 0.8187 |
| XGBoost (S25) | 0.8070 |
| CatBoost (S28) | 0.7817 |
| Extra Trees | 0.7996 |
| MLP | 0.7716 |
| Voting soft RF+LightGBM (S27) | 0.8257 |
| **Stacking LR meta RF+LightGBM (S28)** | **0.8264** |
| Stacking RF meta (S29) | 0.8242 |

### 7. Modelo final: Stacking RF + LightGBM

RF y LightGBM tienen perfiles de importancia complementarios:
- **RF**: prioriza variables geográficas locales (`longitude`, `latitude`)
- **LightGBM**: prioriza `latitude` y `gps_height` — gradiente más fino sobre coordenadas

La Regresión Logística como meta-modelo aprende cuándo confiar más en cada base learner, superando el promedio mecánico del voting soft (+0.0007 de mejora).

---

## Stack tecnológico

- **Python**: pandas, numpy, scikit-learn, LightGBM
- **Modelos**: RandomForestClassifier, LGBMClassifier, StackingClassifier, VotingClassifier
- **Validación**: StratifiedKFold (5 folds)
- **Entorno**: Jupyter / Google Colab

---

## Estructura del repositorio

```
pump-it-up/
├── pump_it_up_jrodriguez.ipynb   # Notebook completo con todo el proceso
└── README.md
```

> **Nota sobre los datos:** Los datasets no están incluidos en este repositorio. Se descargan directamente desde la [página de la competencia](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/data/) (requiere registro gratuito).

---

## Cómo ejecutar

```bash
# 1. Clona el repositorio
git clone https://github.com/jrodriguez-ds/pump-it-up
cd pump-it-up

# 2. Instala dependencias
pip install pandas numpy scikit-learn lightgbm imbalanced-learn matplotlib seaborn

# 3. Descarga los datos desde DrivenData y colócalos en el mismo directorio

# 4. Abre el notebook
jupyter notebook pump_it_up_jrodriguez.ipynb
```

---

*Proyecto desarrollado como parte del Máster en Data Science, Big Data & Business Analytics — Universidad Complutense de Madrid.*
