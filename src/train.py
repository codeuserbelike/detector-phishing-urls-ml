"""Entrenamiento, validación cruzada y evaluación de detectores de phishing.

Compara tres familias de modelos sobre las 16 características léxicas:
- Regresión Logística (con StandardScaler)
- Random Forest
- HistGradientBoostingClassifier

Guarda el mejor modelo en `models/phishing_model.joblib` (ignorado por Git) y
las métricas completas en `reports/resumen_phishing.json` (versionado en Git).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_NAMES, extract_features_dataframe
from src.generate_data import (
    DEFAULT_OUTPUT_PATH,
    PROJECT_ROOT,
    SEED,
    save_synthetic_dataset,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishing_model.joblib"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "resumen_phishing.json"


def build_candidate_models(seed: int = SEED) -> dict[str, Any]:
    """Construye el diccionario de modelos candidatos con semilla fija."""
    return {
        "Regresion Logistica": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_depth=6,
            l2_regularization=1.0,
            random_state=seed,
        ),
    }


def _evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calcula métricas clave de clasificación binaria y matriz de confusión."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def train_and_evaluate(
    df: pd.DataFrame | None = None,
    data_path: Path = DEFAULT_OUTPUT_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    seed: int = SEED,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Ejecuta extracción de rasgos, split 80/20, CV 5-fold y evaluación en test."""
    if df is None:
        data_path = Path(data_path)
        if data_path.exists():
            df = pd.read_csv(data_path)
        else:
            df = save_synthetic_dataset(output_path=data_path, seed=seed)

    X_full = extract_features_dataframe(df["url"])
    y_full = df["label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_full,
        y_full,
        test_size=0.20,
        stratify=y_full,
        random_state=seed,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    models = build_candidate_models(seed=seed)

    model_summaries: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Any] = {}
    test_probas: dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        cv_scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=1,
        )

        estimator.fit(X_train, y_train)
        y_prob = estimator.predict_proba(X_test)[:, 1]
        test_metrics = _evaluate_binary_predictions(y_test, y_prob, threshold=0.5)

        model_summaries[name] = {
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "cv_pr_auc_mean": round(float(np.mean(cv_scores["test_pr_auc"])), 4),
            "cv_pr_auc_std": round(float(np.std(cv_scores["test_pr_auc"])), 4),
            **test_metrics,
        }
        fitted_models[name] = estimator
        test_probas[name] = y_prob

    # Selección del mejor modelo basada en ROC-AUC de validación cruzada (sin fuga del test)
    best_model_name = max(
        model_summaries,
        key=lambda m: (
            model_summaries[m]["cv_roc_auc_mean"],
            model_summaries[m]["cv_pr_auc_mean"],
        ),
    )
    best_model = fitted_models[best_model_name]
    best_y_prob = test_probas[best_model_name]
    best_y_pred = (best_y_prob >= 0.5).astype(int)

    # Importancia por permutación sobre el conjunto de prueba (métrica ROC-AUC)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=seed,
        n_jobs=1,
    )
    importances = sorted(
        [
            {
                "feature": feat,
                "importance_mean": round(float(mean_val), 5),
                "importance_std": round(float(std_val), 5),
            }
            for feat, mean_val, std_val in zip(
                FEATURE_NAMES,
                perm.importances_mean,
                perm.importances_std,
            )
        ],
        key=lambda item: item["importance_mean"],
        reverse=True,
    )

    category_counts = (
        df["category"].value_counts().to_dict() if "category" in df.columns else {}
    )

    summary: dict[str, Any] = {
        "dataset": {
            "total_urls": int(len(df)),
            "legitimas": int((y_full == 0).sum()),
            "phishing": int((y_full == 1).sum()),
            "tasa_phishing": round(float(y_full.mean()), 4),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "seed": int(seed),
            "categorias": {str(k): int(v) for k, v in category_counts.items()},
        },
        "modelos": model_summaries,
        "mejor_modelo": {
            "nombre": best_model_name,
            "criterio_seleccion": "Mayor ROC-AUC promedio en StratifiedKFold (5 folds)",
            "umbral_clasificacion": 0.5,
            **model_summaries[best_model_name],
        },
        "importancia_permutacion": importances,
    }

    if save_artifacts:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_bundle = {
            "model": best_model,
            "model_name": best_model_name,
            "feature_names": list(FEATURE_NAMES),
            "threshold": 0.5,
            "metrics": model_summaries[best_model_name],
        }
        joblib.dump(model_bundle, model_path)

        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "summary": summary,
        "X_full": X_full,
        "y_full": y_full,
        "X_test": X_test,
        "y_test": y_test,
        "test_probas": test_probas,
        "best_model": best_model,
        "best_model_name": best_model_name,
        "best_y_pred": best_y_pred,
    }


if __name__ == "__main__":
    result = train_and_evaluate()
    best = result["summary"]["mejor_modelo"]
    print(
        f"Mejor modelo: {best['nombre']} | "
        f"Test ROC-AUC={best['roc_auc']:.4f} | "
        f"PR-AUC={best['pr_auc']:.4f} | "
        f"F1={best['f1']:.4f} | "
        f"FPR={best['fpr']:.4f}"
    )
