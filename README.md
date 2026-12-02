**GRUPO 10 — Programa Energía Digital (Fundación YPF & Jump Educación, 2026)**

# 🎲 Detección de Perfiles de Riesgo en Apuestas Deportivas (Ludopatía)

## 📌 Resumen del Proyecto y Problemática Social
En los últimos años, el acceso masivo a plataformas de casino virtual y apuestas deportivas ha impulsado una problemática silenciosa de ludopatía, afectando especialmente a jóvenes y adultos con impacto directo en su salud mental y estabilidad económica familiar.

Este proyecto aplica técnicas de **Data Science**, **Machine Learning (No Supervisado y Supervisado)** y **despliegue en API (FastAPI)** sobre transacciones de apuestas deportivas para responder dos preguntas centrales:
1. **¿Qué perfiles de riesgo emergen al analizar a los usuarios de forma integral y no como apuestas aisladas?**
2. **¿Es posible anticipar si un usuario evolucionará hacia un perfil de alto riesgo financiero utilizando únicamente sus primeras 5 apuestas (Sistema de Alerta Temprana)?**

---

## 📊 Origen del Dataset y Diccionario de Variables
Se utiliza el **Sports Betting Profiling Dataset** (Kaggle), almacenado en `bets_final.csv`, que simula el comportamiento transaccional de una casa de apuestas:

* **Volumen:** **100.000 apuestas** distribuidas en **5.000 usuarios únicos** (entre 6 y 39 apuestas por usuario, con una media exacta de 20,00).
* **Calidad de datos:** 0 valores nulos, 0 registros duplicados y consistencia contable exacta (`GGR = stake - gain`).

| Variable | Tipo | Descripción |
| :--- | :--- | :--- |
| `bet_id` | Texto | Identificador único secuencial de la apuesta (`bet_00001`..`bet_100000`). |
| `user_id` | Entero | Identificador único del jugador (5.000 usuarios). |
| `bet_type` | Categórica | Modalidad de apuesta: `single` (65,01%) o `multiple` (34,99%). |
| `sport` | Categórica | Deporte seleccionado (13 disciplinas; `Football` lidera con 49,22%). |
| `odds` | Numérica | Cuota o multiplicador de la apuesta (media 4,70; mediana 3,18; máx 62,15). |
| `is_win` | Booleana | Indica si la apuesta resultó ganadora (tasa global de acierto: 36,45%). |
| `stake` | Numérica | Monto apostado (media 132,63; mediana 84,90; máx 1.000,00). |
| `gain` | Numérica | Retorno bruto obtenido por el jugador (`stake * odds` si gana, `0` si pierde). |
| `GGR` | Numérica | *Gross Gaming Revenue* (`stake - gain`). Positivo indica pérdida neta del usuario. |

---

## 🔍 Hallazgos Clave del Análisis Exploratorio (EDA)
El análisis detallado se encuentra en `ludopatiaEDA.ipynb` (junto con gráficos exportados en `reports/figures/`):

1. **Por qué NO eliminamos los outliers de `stake`:** Al aplicar un filtro IQR (`stake > 434,55`), se descartaban **4.995 apuestas (5,00%)** realizadas por **562 usuarios**, las cuales explican **\$293.467,04** de GGR (**21,99%** del GGR total de **\$1.334.586,00**). En detección de ludopatía, las apuestas extremas no son errores de carga sino la señal conductual principal; por ello se conservaron y se trataron mediante transformación logarítmica (`log1p`) y estandarización.
2. **Enfoque en el usuario (`user_id`), no en la apuesta aislada:** Mientras la mediana de volumen total apostado (`total_stake`) por usuario es **1.688,72**, el 10% superior supera los **5.798,47** y alcanza **23.025,40**.
3. **Pérdida neta generalizada:** El **65,88%** de los usuarios acumula un balance neto desfavorable (`total_ggr > 0`).
4. **Codificación adecuada:** Se reemplazó `LabelEncoder` sobre variables nominales como `sport` y `bet_type` por `OneHotEncoder`, evitando relaciones de orden artificiales.

---

## 🤖 Especificaciones Técnicas de Machine Learning (`ludopatiaML.ipynb`)

### 1. Aprendizaje No Supervisado — Segmentación de Perfiles
Sobre las métricas agregadas por usuario (`log_total_stake` y `loss_ratio = total_ggr / total_stake`, estandarizadas con `StandardScaler`):
* **K-Means (`k=3`):** Seleccionado por alcanzar el mayor **Silhouette Score (`0,3923`)** en el rango `k = 2..6` y un codo claro en la curva de inercia:
  * **Perfil 0 — Recreativo / Bajo Monto (1.599 usuarios, 32,0%):** `mean_stake` promedio de 22,98; `total_stake` promedio de 434,34; pérdida neta promedio de 118,67.
  * **Perfil 1 — Ganador Neto / Balance Positivo (957 usuarios, 19,1%):** `win_rate` promedio de 0,45; `mean_stake` de 130,91; balance neto promedio de -1.610,93 (ganancia para el jugador).
  * **Perfil 2 — Alto Volumen y Pérdida / Alto Riesgo (2.444 usuarios, 48,9%):** `mean_stake` promedio de 203,76; `total_stake` promedio de 4.142,76; mayor promedio de apuestas (20,57); `win_rate` de 0,34; pérdida neta promedio de **+1.099,22**.
* **DBSCAN (`eps=0.25, min_samples=15`):** Identificó **167 usuarios atípicos extremos (`-1`)** útiles para revisión preventiva prioritaria.
* **Proyección PCA 2D:** Reducción a 2 componentes principales (46,09% de varianza explicada sobre 7 variables conductuales) para visualizar la separación de perfiles.

### 2. Aprendizaje Supervisado — Alerta Temprana (Primeras 5 Apuestas)
* **Prevención estricta de *Data Leakage*:** Las 9 variables predictoras (`early_total_stake`, `early_mean_stake`, `early_max_stake`, `early_std_stake`, `early_mean_odds`, `early_win_rate`, `early_pct_multiple`, `early_total_ggr`, `early_n_sports`) se calculan **exclusivamente sobre las primeras 5 apuestas** de cada usuario. La partición Train/Test (80/20 estratificada: 4.000 / 1.000 usuarios) se ejecuta antes de ajustar cualquier transformador.
* **Comparación con Validación Cruzada Estratificada (5-fold) y evaluación en Test:**

| Modelo | CV Val Acc | CV Val F1 | CV Val ROC-AUC | Test Acc | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Base)** | 0,8620 | 0,8686 | 0,9171 | 0,8590 | 0,8648 | 0,9170 |
| **Árbol de Decisión** | 0,8580 | 0,8645 | 0,9109 | 0,8610 | 0,8667 | 0,9138 |
| **SVM (RBF Calibrado)** | 0,8515 | 0,8543 | 0,9028 | 0,8520 | 0,8540 | 0,9050 |
| **Regresión Logística** | 0,7930 | 0,7694 | 0,9039 | 0,7860 | 0,7563 | 0,9026 |
| **KNN (k=15)** | 0,8132 | 0,8077 | 0,8952 | 0,8020 | 0,7933 | 0,8813 |
| **Dummy (Most Frequent)** | 0,5112 | 0,0000 | 0,5000 | 0,5110 | 0,0000 | 0,5000 |

* **Modelo Final Optimizado (`GridSearchCV` sobre Random Forest):**
  * Hiperparámetros: `{'max_depth': 6, 'min_samples_leaf': 20, 'n_estimators': 150}`.
  * Métricas en Test: **ROC-AUC = 0,9167**, **PR-AUC = 0,8798**, **Accuracy = 0,859**, **F1 = 0,8661** y **Recall = 0,93** para la clase *Alto Riesgo* (priorizando no omitir usuarios vulnerables).
* **Explicabilidad (XAI - Permutation Importance):** Las variables con mayor impacto sobre el ROC-AUC son `early_total_ggr` (0,0448), `early_total_stake` (0,0285), `early_mean_stake` (0,0234) y `early_max_stake` (0,0129).

---

## 🌐 Diseño de la API FastAPI y Estructura del Proyecto

```text
PROYECTO LUDOPATIA/
├── bets_final.csv               # Dataset original (100.000 apuestas / 5.000 usuarios)
├── ludopatiaEDA.ipynb           # Notebook EDA narrativo y ejecutado
├── ludopatiaML.ipynb            # Notebook ML (Clustering + Supervisado + XAI)
├── presentacion_ludopatia.pptx  # Presentación oral final con gráficos reales
├── Dockerfile                   # Contenerización reproducible del servicio
├── pyproject.toml               # Configuración de pytest
├── requirements.txt             # Dependencias congeladas del proyecto
├── models/
│   ├── risk_model.joblib        # Modelo Random Forest serializado
│   └── model_metadata.json      # Hiperparámetros y métricas de test
├── reports/figures/             # Gráficos generados por los notebooks
├── src/
│   ├── features.py              # Feature engineering compartido (train e inferencia)
│   ├── train.py                 # Script CLI reproducible para entrenar y exportar
│   ├── schemas.py               # Contratos de entrada/salida con Pydantic
│   └── main.py                  # Aplicación FastAPI
└── tests/
    ├── test_features.py         # Pruebas unitarias de cálculo de variables
    └── test_api.py              # Pruebas de integración con FastAPI TestClient
```

### Endpoints disponibles
* `GET /health`: verifica el estado del servicio y si el modelo está cargado en memoria.
* `GET /model-info`: devuelve hiperparámetros, features esperadas y métricas validadas.
* `POST /predict`: recibe las 9 métricas agregadas de las primeras apuestas y retorna probabilidad de riesgo, nivel de alerta (`BAJO`, `MEDIO`, `ALTO`) y acción recomendada.
* `POST /predict/from-bets`: recibe directamente una lista de apuestas crudas, calcula automáticamente las variables con `src/features.py` y devuelve la predicción.

#### Ejemplo de Request (`POST /predict/from-bets`)
```json
{
  "user_id": "user_demo_01",
  "bets": [
    {"stake": 220.0, "odds": 3.5, "bet_type": "multiple", "sport": "Football", "is_win": false},
    {"stake": 260.0, "odds": 5.2, "bet_type": "multiple", "sport": "Tennis", "is_win": false},
    {"stake": 310.0, "odds": 2.4, "bet_type": "single", "sport": "Football", "is_win": true},
    {"stake": 280.0, "odds": 4.8, "bet_type": "multiple", "sport": "Basketball", "is_win": false},
    {"stake": 340.0, "odds": 6.1, "bet_type": "multiple", "sport": "Football", "is_win": false}
  ]
}
```

### Cómo ejecutar localmente
```bash
# 1. Activar entorno virtual e instalar dependencias
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. (Opcional) Reentrenar el modelo desde el script modular
python -m src.train

# 3. Ejecutar suite de tests
pytest -v

# 4. Levantar la API FastAPI y abrir Swagger UI en http://127.0.0.1:8000/docs
uvicorn src.main:app --reload
```

---

## ⚖️ Reflexión sobre Sesgos, Límites y Uso Responsable de la IA
* **Limitaciones del dataset simulado:** `bets_final.csv` proviene de un entorno simulado (Kaggle) y no incluye *timestamps* reales (para detectar juego nocturno o ráfagas compulsivas por hora), ingresos declarados del usuario ni métodos de recarga. Un monto alto no significa necesariamente ludopatía clínica si no se contrasta con la capacidad económica real del jugador.
* **Diferencia entre riesgo financiero y diagnóstico clínico:** El sistema detecta **exposición financiera temprana**, no realiza diagnósticos médicos ni psicológicos.
* **Equilibrio entre Falsos Negativos y Falsos Positivos:** Se priorizó un **Recall elevado (0,93)** en la clase de Alto Riesgo porque omitir a un usuario vulnerable tiene un costo social alto; sin embargo, ante un falso positivo la respuesta del sistema debe ser **exclusivamente preventiva e informativa** (recordatorios de presupuesto, límites voluntarios y líneas de ayuda), evitando bloqueos arbitrarios o estigmatización.
* **Riesgo de uso indebido y privacidad:** Este modelo nunca debe emplearse para segmentar promociones agresivas dirigidas a jugadores con pérdidas (*predatory marketing*). Todo despliegue real exige consentimiento informado, anonimización de identificadores y supervisión humana interdisciplinaria.

---

## 🤝 Evidencia de Uso de IA Copiloto
Durante el desarrollo se empleó asistencia de IA copiloto como herramienta de apoyo técnico bajo validación humana y verificación empírica en cada paso:
* **Revisión crítica del EDA inicial:** Identificación del problema de eliminar outliers de `stake` mediante IQR en un caso de ludopatía y migración desde análisis por apuesta hacia perfilado por `user_id` con `OneHotEncoder`.
* **Diseño libre de *data leakage*:** Estructuración del problema supervisado usando únicamente las primeras 5 apuestas por usuario y `Pipeline` con `StandardScaler` ajustado solo sobre `X_train`.
* **Modularización y QA:** Extracción de la lógica compartida a `src/features.py`, creación de contratos Pydantic en `src/schemas.py`, servidor FastAPI en `src/main.py`, verificación automatizada mediante `pytest` y generación de documentación técnica.
