# Detector de Phishing en URLs Bancarias (ML + Análisis Léxico)

[![CI](https://github.com/codeuserbelike/detector-phishing-urls-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/codeuserbelike/detector-phishing-urls-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.10-F7931E?logo=scikit-learn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Proyecto defensivo de **Ciberseguridad + Machine Learning** enfocado en la detección temprana de URLs de phishing bancario mediante **análisis léxico en Python puro**, **distancia de Levenshtein para typosquatting**, **entropía de Shannon** y modelos supervisados comparados con validación cruzada estratificada.

> **Aviso ético y de seguridad (100% sintético y defensivo):**  
> Este repositorio **no contiene URLs maliciosas reales ni marcas bancarias reales**. Todos los ejemplos generados emplean exclusivamente dominios ficticios bajo el TLD reservado `.example` (RFC 2606, como `bancocaribe.example`, `pagoseguro.example`, `billeteradigital.example`, `unicartagena-demo.example`) o direcciones IP del bloque reservado para documentación `192.0.2.0/24` (RFC 5737 TEST-NET-1). El extractor léxico analiza cadenas de texto sin realizar peticiones HTTP ni resoluciones DNS.

---

## Problema de Negocio y Ciberseguridad

En ataques de **phishing bancario** (correo, SMS/smishing o mensajería), los atacantes registran dominios efímeros con *typosquatting* (`banc0caribe`, `bancocaribee`), ocultan nombres de marca en subdominios encadenados (`login.seguridad.bancocaribe.cuenta-alerta.xyz.example`) o reutilizan sitios comprometidos con certificados HTTPS válidos.

Las listas negras tradicionales (*blocklists*) reaccionan tarde frente a campañas *zero-hour*. Un clasificador léxico en tiempo real permite puntuar cada enlace **antes** de que el usuario haga clic —sin ejecutar el sitio ni exponerse a contenido malicioso— y explicar al analista de SOC **qué señales estructurales dispararon la alerta**, manteniendo controlada la **Tasa de Falsos Positivos (FPR)** para evitar bloquear enlaces legítimos de autenticación o campañas bancarias.

---

## Arquitectura del Pipeline

```mermaid
flowchart LR
    A["Generador Sintético Seguro<br/>12,000 URLs (.example / RFC 5737)"] --> B["Extractor Léxico Puro<br/>16 rasgos + Levenshtein + Entropía"]
    B --> C["Split Estratificado 80/20<br/>+ StratifiedKFold (5 folds)"]
    C --> D["Comparación de Modelos<br/>LogReg vs. Random Forest vs. HistGB"]
    D --> E["Artefactos & Reportes<br/>phishing_model.joblib + JSON + 4 gráficos"]
    E --> F["CLI de Scoring Explicable<br/>Probabilidad + Riesgo + Banderas Rojas"]
```

---

## Características Léxicas Extraídas (16 rasgos)

`src/features.py` calcula 16 características numéricas sin llamadas de red usando `urllib.parse`:

- **Estructura y longitud:** `url_length`, `host_length`, `query_length`, `num_dots`, `num_hyphens`, `num_digits`, `digit_ratio`, `subdomain_depth`.
- **Señales de suplantación de marca:** `min_brand_edit_distance` (distancia de Levenshtein en Python puro contra marcas protegidas) y `brand_in_subdomain_not_domain`.
- **Indicadores técnicos y ofuscación:** `has_ip_host`, `is_https`, `has_at_symbol`, `path_entropy`, `host_entropy`, `suspicious_keyword_count`.

---

## Resultados Reales del Experimento

Evaluación sobre **12,000 URLs sintéticas** (65% legítimas / 35% phishing, `SEED = 42`, con *hard negatives* legítimos de autenticación/aliados y phishing sigiloso sobre sitios comprometidos con HTTPS). Split estratificado **9,600 train / 2,400 test** y **5-fold StratifiedKFold**:

| Modelo | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1-Score | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regresión Logística (StandardScaler) | 0.8534 ± 0.0175 | 0.8580 | 0.8150 | 0.8060 | 0.6429 | 0.7152 | 0.0833 |
| Random Forest | 0.9769 ± 0.0036 | 0.9763 | 0.9649 | **0.9453** | 0.8440 | 0.8918 | **0.0263** |
| **HistGradientBoosting (Ganador)** | **0.9800 ± 0.0028** | **0.9796** | **0.9695** | 0.9361 | **0.8548** | **0.8936** | 0.0314 |

**Hallazgos clave:**
- **Por qué los ensambles de árboles superan al modelo lineal (+0.12 ROC-AUC):** `min_brand_edit_distance` tiene una relación **no monótona** (`0` = dominio oficial legítimo, `1–3` = *typosquatting* altamente malicioso, `≥ 5` = dominios genéricos mixtos). Un clasificador lineal no puede aislar ese intervalo intermedio sin ingeniería adicional, mientras que los árboles dividen el espacio de forma natural.
- **Compromiso operativo Precision/FPR vs. Recall:** En prueba (`2,400` URLs), `HistGradientBoosting` detecta **718 de 840** enlaces de phishing (`85.48%` Recall) con **49 falsos positivos** (`3.14%` FPR). Si una política anti-phishing prioriza minimizar falsos positivos en umbral `0.50`, `Random Forest` ofrece `2.63%` FPR (41 FPs), o bien se puede elevar el umbral de bloqueo de `HistGradientBoosting` (ej. `0.70` para bloqueo automático y `0.35–0.70` para cuarentena/advertencia).

---

## Visualizaciones

### 1. Distribución de Rasgos Léxicos (Legítimas vs. Phishing)
![Distribución de características léxicas](docs/img/01_distribucion_features_phishing.png)

### 2. Curvas ROC y Precision-Recall Comparativas
![Curvas ROC y Precision-Recall](docs/img/02_curvas_roc_pr.png)

### 3. Matriz de Confusión del Modelo Ganador
![Matriz de confusión](docs/img/03_matriz_confusion.png)

### 4. Importancia de Características por Permutación (Δ ROC-AUC)
![Importancia de características](docs/img/04_importancia_caracteristicas.png)

---

## Uso del CLI (Scoring y Explicabilidad)

Tras ejecutar el pipeline (`python main.py`), puedes evaluar cualquier URL desde la terminal con explicación automática de las banderas rojas léxicas:

```bash
python -m src.predict --url "http://login.seguridad.bancocaribe.cuenta-alerta.xyz.example/verificar-clave?token=a8f9k2m1x7q"
```

Salida real obtenida:

```text
========================================================================
  DETECTOR DE PHISHING EN URLs (ML + ANALISIS LEXICO)
========================================================================
  URL evaluada       : http://login.seguridad.bancocaribe.cuenta-alerta.xyz.example/verificar-clave?token=a8f9k2m1x7q
  Modelo             : HistGradientBoosting
  Prob. de phishing  : 99.94% (0.9994)
  Nivel de riesgo    : ALTO
  Accion sugerida    : Bloquear enlace o enviar a cuarentena; alta probabilidad de phishing.
------------------------------------------------------------------------
  Banderas rojas lexicas detectadas:
    1. Marca protegida usada en subdominio/prefijo, pero el dominio real es 'cuenta-alerta'.
    2. Conexión sin cifrado HTTPS (esquema HTTP en texto plano).
    3. Exceso de subdominios encadenados (profundidad = 3).
    4. Múltiples términos de urgencia/credenciales (5): verificar, clave, alerta, seguridad, login.
    5. URL inusualmente extensa (94 caracteres).
    6. Alta entropía léxica (path=3.11, host=4.13), asociada a cadenas aleatorias u ofuscación.
========================================================================
```

Ejemplo sobre una URL legítima:

```bash
python -m src.predict --url "https://www.bancocaribe.example/personas/cuentas"
```

```text
  Prob. de phishing  : 0.03% (0.0003)
  Nivel de riesgo    : BAJO
  Accion sugerida    : Patrón léxico consistente con una URL legítima.
  Banderas rojas lexicas detectadas:
    - Sin banderas rojas lexicas relevantes detectadas.
```

También soporta salida estructurada con `--json` para integración con SIEM/SOAR.

---

## Instalación y Ejecución Rápida

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar pipeline completo (generar datos -> entrenar -> gráficos)
python main.py

# 3. Ejecutar pruebas unitarias
python -m pytest -v

# 4. Escaneo estático de seguridad (SAST)
pip install bandit
bandit -r src main.py -ll
```

---

## Estructura del Repositorio

```text
detector-phishing-urls-ml/
├── .github/
│   ├── workflows/ci.yml              # CI en Python 3.14: pytest + Bandit SAST
│   └── dependabot.yml                # Actualizaciones automáticas de pip y Actions
├── docs/img/                         # 4 gráficos analíticos embebidos en el README
├── reports/resumen_phishing.json     # Métricas reales versionadas del experimento
├── src/
│   ├── __init__.py
│   ├── generate_data.py              # Generador sintético seguro (.example / RFC 5737)
│   ├── features.py                   # 16 rasgos léxicos, Levenshtein y entropía
│   ├── train.py                      # CV 5-fold, evaluación y Permutation Importance
│   ├── predict.py                    # CLI de scoring + explicación de banderas rojas
│   └── charts.py                     # Generación de los 4 gráficos PNG
├── tests/test_phishing.py            # 6 pruebas unitarias (seguridad, rasgos, ML, CLI)
├── main.py                           # Orquestador único (generate -> train -> charts)
├── GUIA_APRENDIZAJE.md               # Guía técnica y 9 preguntas de entrevista
├── requirements.txt                  # Dependencias fijadas multiplataforma
└── LICENSE                           # Licencia MIT (2026 Orlando Mo Chen)
```

---

## Autor

**Orlando Mo Chen** — Estudiante de Ingeniería de Sistemas, Universidad de Cartagena (Colombia).  
Licencia [MIT](LICENSE).
