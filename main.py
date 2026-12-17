"""Punto de entrada único del pipeline de detección de phishing en URLs.

Ejecuta en secuencia:
1. Generación del dataset sintético 100% seguro (`data/raw/urls_phishing_sintetico.csv`).
2. Entrenamiento, validación cruzada 5-fold y evaluación de modelos (`models/` + `reports/`).
3. Generación de los 4 gráficos analíticos en `docs/img/`.
"""

from __future__ import annotations

from src.charts import generate_all_charts
from src.generate_data import DEFAULT_OUTPUT_PATH, save_synthetic_dataset
from src.train import DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH, train_and_evaluate


def run_pipeline() -> dict:
    """Ejecuta el flujo completo generate -> train -> charts."""
    print("[1/3] Generando dataset sintético seguro de URLs...")
    df = save_synthetic_dataset(output_path=DEFAULT_OUTPUT_PATH)
    print(
        f"      Guardado en {DEFAULT_OUTPUT_PATH.relative_to(DEFAULT_OUTPUT_PATH.parents[2])} "
        f"({len(df):,} URLs | {df['label'].mean() * 100:.1f}% phishing)"
    )

    print("[2/3] Entrenando modelos (CV 5-fold estratificada + evaluación en test 20%)...")
    eval_bundle = train_and_evaluate(
        df=df,
        model_path=DEFAULT_MODEL_PATH,
        report_path=DEFAULT_REPORT_PATH,
        save_artifacts=True,
    )

    summary = eval_bundle["summary"]
    print("\nResultados comparativos (conjunto de prueba):")
    header = (
        f"  {'Modelo':<22} {'CV ROC-AUC':>11} {'ROC-AUC':>9} {'PR-AUC':>9} "
        f"{'Prec':>8} {'Recall':>8} {'F1':>8} {'FPR':>8}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, metrics in summary["modelos"].items():
        marker = "*" if name == summary["mejor_modelo"]["nombre"] else " "
        print(
            f"{marker} {name:<22} {metrics['cv_roc_auc_mean']:>11.4f} "
            f"{metrics['roc_auc']:>9.4f} {metrics['pr_auc']:>9.4f} "
            f"{metrics['precision']:>8.4f} {metrics['recall']:>8.4f} "
            f"{metrics['f1']:>8.4f} {metrics['fpr']:>8.4f}"
        )

    best = summary["mejor_modelo"]
    print(f"\n  * Modelo ganador: {best['nombre']} (guardado en models/phishing_model.joblib)")
    print("  * Reporte JSON : reports/resumen_phishing.json")

    print("\n[3/3] Generando gráficos analíticos en docs/img/...")
    chart_paths = generate_all_charts(eval_bundle=eval_bundle)
    for path in chart_paths:
        print(f"      - {path.name}")

    print("\nPipeline completado exitosamente.")
    return eval_bundle


if __name__ == "__main__":
    run_pipeline()
