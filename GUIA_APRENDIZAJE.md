# Guía de Aprendizaje y Preparación de Entrevistas — Detector de Phishing en URLs (ML + Ciberseguridad)

Esta guía resume los fundamentos técnicos de ciberseguridad y Machine Learning detrás de `detector-phishing-urls-ml`, junto con **9 preguntas y respuestas de entrevista** respaldadas por las métricas reales obtenidas en `reports/resumen_phishing.json`.

---

## 1. ¿Por qué usar análisis léxico de URLs antes de inspeccionar la página?

En una arquitectura defensiva real (filtro de correo electrónico, proxy web seguro o SIEM/SOAR), existen tres niveles de inspección de URLs:

1. **Listas negras (*blocklists*):** rápidas, pero ciegas ante dominios recién registrados (*zero-hour phishing*).
2. **Análisis léxico y de dominio (este proyecto):** evalúa únicamente la cadena de texto de la URL en **microsegundos y sin tráfico de red**. No descarga HTML, no dispara *beacons* de seguimiento del atacante y no requiere sandbox de navegador.
3. **Inspección de contenido / reputación externa (WHOIS, certificados TLS, DOM):** más precisa para sitios comprometidos, pero más lenta y costosa.

Por eso el clasificador léxico funciona como **primera línea rápida de triaje**: bloquea automáticamente el riesgo `ALTO`, envía a revisión/sandbox el riesgo `MEDIO` y deja pasar sin fricción el riesgo `BAJO`.

---

## 2. Las 16 características léxicas y qué patrón de ataque capturan

| Característica | Qué mide | Señal de phishing asociada |
|---|---|---|
| `min_brand_edit_distance` | Distancia mínima de Levenshtein del dominio registrable a las 8 marcas protegidas | **Typosquatting** (`distancia 1–3`: `banc0caribe`, `bancocaribee`, `banco-caribe`) |
| `brand_in_subdomain_not_domain` | Marca protegida en subdominio o antes de `@`, pero ausente como dominio real | **Suplantación por subdominio** (`bancocaribe.cuenta-alerta.xyz.example`) |
| `subdomain_depth` | Número de niveles de subdominio antes del dominio registrable | Cadenas largas para ocultar el dominio real en pantallas móviles |
| `suspicious_keyword_count` | Conteo de términos señuelo (`verificar`, `clave`, `desbloqueo`, `alerta`, `login`, etc.) | Ingeniería social orientada a urgencia y robo de credenciales |
| `has_ip_host` | Si el host es una IP literal (`192.0.2.x`) | Infraestructura efímera sin dominio registrado |
| `is_https` | Si usa esquema `https://` | Aunque el phishing moderno ya usa HTTPS (Let's Encrypt), HTTP plano sigue siendo más frecuente en kits maliciosos |
| `has_at_symbol` | Presencia de `@` en la URL | Ofuscación de destino: el navegador ignora el *userinfo* antes de `@` |
| `path_entropy` / `host_entropy` | Entropía de Shannon (bits/carácter) de ruta y host | Cadenas aleatorias, hashes de seguimiento o dominios generados algorítmicamente (DGA) |
| `url_length` / `host_length` / `query_length` | Longitud total, del host y de parámetros `?query` | URLs extensas con tokens ofuscados y redirecciones |
| `num_dots` / `num_hyphens` / `num_digits` / `digit_ratio` | Conteos y proporción de puntuación y números | Dominios con guiones múltiples (`banco-caribe-alerta-24h`) o dígitos sustitutos |

---

## 3. Distancia de Levenshtein para Typosquatting

La **distancia de Levenshtein** mide el número mínimo de ediciones de un carácter (**inserción**, **eliminación** o **sustitución**) para transformar una cadena en otra:

- `levenshtein("bancocaribe", "bancocaribe") = 0` → dominio exacto de la marca.
- `levenshtein("bancocaribe", "banc0caribe") = 1` → sustitución homógrafa (`o` → `0`).
- `levenshtein("bancocaribe", "bancocaribee") = 1` → inserción de carácter duplicado.
- `levenshtein("bancocaribe", "banco-caribe") = 1` → inserción de guion.
- `levenshtein("bancocaribe", "noticiascaribe") = 5` → dominio diferente.

### Insight clave de Machine Learning (por qué los árboles aplastaron al modelo lineal)
Observa los resultados reales del proyecto:
- **Regresión Logística:** `ROC-AUC = 0.8580`, `F1 = 0.7152`
- **Random Forest:** `ROC-AUC = 0.9763`, `F1 = 0.8918`
- **HistGradientBoosting:** `ROC-AUC = 0.9796`, `F1 = 0.8936`

¿Por qué hubo un salto de **+0.1216 puntos en ROC-AUC**? Porque `min_brand_edit_distance` (el rasgo #1 con **0.15630** de importancia por permutación) tiene una relación **no monótona** con la probabilidad de phishing:
- Distancia **0** → casi siempre **legítima** (dominio oficial de la marca).
- Distancia **1 a 3** → fuertemente **phishing** (*typosquatting*).
- Distancia **≥ 5** → **mixta** (dominios legítimos generales y sitios comprometidos).

Un modelo lineal solo puede asignar un único coeficiente (positivo o negativo) a esa variable, por lo que falla al separar la franja `[1, 3]` del `0` y de `≥ 5`. En cambio, los árboles de decisión en `Random Forest` y `HistGradientBoosting` aprenden particiones `dist >= 1` y `dist <= 3` de manera nativa, además de capturar interacciones como `suspicious_keyword_count >= 2` combinado con `min_brand_edit_distance != 0`.

---

## 4. Entropía de Shannon en URLs

La entropía de Shannon mide la impredecibilidad promedio (en bits por carácter) de una cadena:

$$H(X) = -\sum_{i} p(x_i) \log_2 p(x_i)$$

- Una ruta legible y repetitiva como `/personas/cuentas` tiene entropía moderada (~3.2 bits/carácter).
- Una cadena aleatoria/ofuscada como `/auth/8f3k9a2m1x7qWzP4` tiene distribución casi uniforme de caracteres y entropía más alta (~4.1–4.8 bits/carácter).

**Cuidado con los falsos positivos:** portales legítimos con OAuth (`?session=k8P2mX7vR4nL`) o enlaces de marketing con `utm_source` y `cid` también presentan entropía alta. Por eso la entropía funciona mejor **combinada** con señales de dominio y subdominios, nunca como regla aislada.

---

## 5. Por qué la Tasa de Falsos Positivos (FPR) es crítica en seguridad

En filtros de correo y proxies corporativos, un **Falso Positivo (FP)** significa **bloquear un enlace legítimo** (por ejemplo, el portal real de nómina, un enlace de restablecimiento de clave o una factura de un proveedor).

$$\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$

Si una organización procesa 100,000 URLs legítimas al día:
- Un FPR del **8.33%** (como nuestra Regresión Logística) bloquearía **8,330 enlaces válidos al día** → parálisis operativa, avalancha de tickets en mesa de ayuda y usuarios buscando evadir el filtro.
- Un FPR del **3.14%** (`HistGradientBoosting`: 49 FPs de 1,560 legítimas en test) reduce los bloqueos erróneos a casi un tercio, y en producción se controla aún más mediante **políticas por bandas de riesgo**:
  - `prob ≥ 0.70` (**ALTO**): bloqueo automático / cuarentena.
  - `0.35 ≤ prob < 0.70` (**MEDIO**): banner de advertencia (*click-time warning*) o análisis en sandbox.
  - `prob < 0.35` (**BAJO**): entrega normal.

---

## 6. Interpretabilidad del modelo para analistas de SOC

Un analista de ciberseguridad no puede justificar el bloqueo de un dominio solo diciendo *"el modelo arrojó 0.99"*. Este proyecto combina dos capas de explicabilidad:

1. **Interpretabilidad global (`permutation_importance`):** mide cuánto cae el `ROC-AUC` en el conjunto de prueba cuando se desordena aleatoriamente cada característica (10 repeticiones). Los 5 rasgos más influyentes en `HistGradientBoosting` fueron:
   1. `min_brand_edit_distance` (`0.1563 ± 0.0093`)
   2. `subdomain_depth` (`0.1202 ± 0.0036`)
   3. `query_length` (`0.0452 ± 0.0038`)
   4. `brand_in_subdomain_not_domain` (`0.0364 ± 0.0013`)
   5. `suspicious_keyword_count` (`0.0348 ± 0.0020`)
2. **Explicabilidad local en el CLI (`explain_url_flags`):** traduce las características activadas en una lista legible de banderas rojas (marca en subdominio, distancia Levenshtein exacta y marca imitada, HTTP sin cifrado, profundidad de subdominios, términos señuelo y entropía).

---

## 7. Nueve Preguntas y Respuestas de Entrevista (con Datos Reales)

### P1. ¿Por qué creaste un dataset sintético en lugar de descargar URLs reales de PhishTank o OpenPhish?
**R:** Para garantizar un repositorio **100% seguro, reproducible y libre de enlaces maliciosos activos o infracción de marcas reales**. Todos los hostnames se restringen estrictamente a `.example` (RFC 2606) e IPs `192.0.2.0/24` (RFC 5737), verificado automáticamente por una prueba unitaria en CI. Además, diseñé un generador combinatorio con miles de dominios únicos, *hard negatives* legítimos (portales de login/SSO y campañas con alta entropía) y *hard positives* (sitios comprometidos con HTTPS) para evitar el error común de datasets sintéticos triviales con ROC-AUC 1.000.

### P2. ¿Por qué `HistGradientBoosting` (ROC-AUC 0.9796) superó tan ampliamente a la Regresión Logística (0.8580)?
**R:** Principalmente por no linealidades e interacciones entre rasgos. La característica más importante, `min_brand_edit_distance` (importancia por permutación `0.1563`), es no monótona: distancia `0` suele ser legítima, `1–3` indica *typosquatting* y `≥ 5` abarca dominios generales de ambas clases. Además, palabras como `login` o `verificar` son normales en el dominio oficial (`distance == 0`), pero altamente sospechosas cuando `brand_in_subdomain_not_domain == 1`. Los árboles con boosting modelan esas interacciones sin requerir cruces manuales.

### P3. Si `Random Forest` tuvo menor FPR (2.63% vs. 3.14%) y mayor Precision (94.53% vs. 93.61%), ¿por qué seleccionaste `HistGradientBoosting`?
**R:** La selección del modelo se hizo por **ROC-AUC promedio en validación cruzada 5-fold** (`0.9800` vs. `0.9769`) para evitar sobreajustar la decisión al conjunto de prueba. Además, `HistGradientBoosting` obtuvo mejor **PR-AUC** (`0.9695` vs. `0.9649`), mayor **Recall** (`85.48%` vs. `84.40%`) y mejor **F1** (`0.8936` vs. `0.8918`). Al tener una mejor curva ROC/PR global, puedo ajustar su umbral de decisión por encima de `0.50` para igualar o mejorar el FPR de Random Forest manteniendo un Recall competitivo.

### P4. ¿Por qué `has_ip_host` y `has_at_symbol` aparecieron con importancia por permutación cercana a 0.000 si son señales clásicas de phishing?
**R:** Excelente observación sobre **colinealidad y prevalencia**. Primero, representan fracciones minoritarias del dataset (~8% IP literal y un subconjunto de ofuscación con `@`), por lo que permutarlas afecta pocas filas del conjunto de prueba. Segundo, las URLs con IP literal o `@` suelen presentar simultáneamente otras señales fuertes correlacionadas (`digit_ratio` alto, `is_https == 0`, `subdomain_depth == 0`, `brand_in_subdomain_not_domain == 1`, `suspicious_keyword_count` elevado), de modo que el árbol conserva casi todo su poder discriminativo aun si esa única columna se permuta.

### P5. ¿Cuál es la mayor limitación de un detector puramente léxico y cómo se evidencia en tus resultados?
**R:** Los **sitios legítimos comprometidos** (*compromised websites*). En nuestro test de 2,400 URLs, `HistGradientBoosting` tuvo **122 falsos negativos** (`Recall = 85.48%`), concentrados principalmente en la categoría `phish_sitio_comprometido`: enlaces con HTTPS, dominio genérico normal y ruta corta donde el texto de la URL es casi indistinguible de una página legítima. En producción, esto se complementa con telemetría fuera de la URL: edad del dominio (WHOIS), reputación ASN/IP, certificados recién emitidos y análisis del DOM/formulario de credenciales.

### P6. ¿Por qué evaluaste PR-AUC además de ROC-AUC?
**R:** Porque los problemas de seguridad están desbalanceados (en este proyecto 35% phishing; en tráfico corporativo real suele ser < 1–5%). El `ROC-AUC` puede verse optimista cuando hay muchos verdaderos negativos (`TN`), mientras que **Precision-Recall AUC (`0.9695` frente a una base de prevalencia de `0.35`)** mide directamente la calidad de las alertas positivas y penaliza con fuerza los falsos positivos.

### P7. ¿Cómo evitaste la fuga de datos (*data leakage*) en tu pipeline?
**R:** Tres medidas concretas: (1) la columna `category` del generador se usa únicamente para diagnóstico y jamás entra en `X`; (2) `StandardScaler` está encapsulado dentro de un `sklearn.pipeline.Pipeline`, por lo que su media y desviación estándar se ajustan únicamente sobre cada fold de entrenamiento; y (3) la elección del modelo ganador se basa en 5-fold `StratifiedKFold` sobre el 80% de entrenamiento, reservando el 20% de prueba exclusivamente para la evaluación final.

### P8. ¿Cómo funciona tu detección de `brand_in_subdomain_not_domain` frente a sufijos de dos niveles como `.com.example` o `.com.co`?
**R:** Si simplemente tomáramos la penúltima etiqueta del host, en `www.bancocaribe.com.co` el dominio registrable quedaría erróneamente como `com`. Por eso `split_domain_parts` contempla sufijos compuestos de dos niveles (`.com.example`, `.edu.example`, `.com.co`, etc.) para extraer correctamente el dominio registrable (`bancocaribe`) y separar los subdominios previos (y el *userinfo* antes de `@`). En producción con tráfico real de Internet se reemplazaría esa tabla por la **Public Suffix List** (`tldextract`).

### P9. ¿Qué prácticas de DevSecOps incluiste en el repositorio?
**R:** Dos controles automatizados: (1) un pipeline de **GitHub Actions** (`.github/workflows/ci.yml`) que ejecuta las 6 pruebas unitarias (`pytest`) —incluyendo una prueba de seguridad que valida que el 100% de las URLs generadas sean `.example` o RFC 5737— y un escaneo **SAST con Bandit** (`bandit -r src main.py -ll`) con cero hallazgos medios/altos; y (2) **Dependabot** (`.github/dependabot.yml`) para vigilar vulnerabilidades en dependencias de `pip` y GitHub Actions, además de excluir artefactos binarios (`.joblib`) y CSV generados mediante `.gitignore`.
