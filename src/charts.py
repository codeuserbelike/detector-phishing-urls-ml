"""Generación de 4 gráficos de análisis y evaluación en `docs/img/`.

Gráficos producidos:
1. `01_distribucion_features_phishing.png`: Distribución de 4 rasgos léxicos clave.
2. `02_curvas_roc_pr.png`: Curvas ROC y Precision-Recall comparando los 3 modelos.
3. `03_matriz_confusion.png`: Matriz de confusión y métricas clave del modelo ganador.
4. `04_importancia_caracteristicas.png`: Importancia por permutación (Δ ROC-AUC).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from src.generate_data import PROJECT_ROOT
from src.train import train_and_evaluate

DEFAULT_IMG_DIR = PROJECT_ROOT / "docs" / "img"

COLOR_LEGIT = "#1E4E79"
COLOR_PHISH = "#C0392B"
COLOR_MODELS = {
    "Regresion Logistica": "#64748B",
    "Random Forest": "#0E7C7B",
    "HistGradientBoosting": "#C0392B",
}


def _configure_style() -> None:
    """Aplica estilo limpio y uniforme a todos los gráficos."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def plot_feature_distributions(
    X_full: Any,
    y_full: np.ndarray,
    output_path: Path,
) -> Path:
    """Gráfico 1: Comparación de 4 rasgos léxicos clave entre URLs legítimas y phishing."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), dpi=150)

    legit_mask = y_full == 0
    phish_mask = y_full == 1

    panels = [
        ("url_length", "Longitud total de la URL (caracteres)", np.linspace(15, 160, 30)),
        (
            "min_brand_edit_distance",
            "Distancia Levenshtein mínima a marca protegida",
            np.arange(-0.5, 15.5, 1.0),
        ),
        ("path_entropy", "Entropía de Shannon de la ruta (bits/carácter)", np.linspace(0, 5.2, 26)),
        (
            "suspicious_keyword_count",
            "Conteo de términos sensibles/señuelo",
            np.arange(-0.5, 6.5, 1.0),
        ),
    ]

    for ax, (col, title, bins) in zip(axes.flat, panels):
        legit_vals = X_full.loc[legit_mask, col].to_numpy()
        phish_vals = X_full.loc[phish_mask, col].to_numpy()

        ax.hist(
            legit_vals,
            bins=bins,
            density=True,
            alpha=0.62,
            color=COLOR_LEGIT,
            edgecolor="white",
            label="Legítimas (0)",
        )
        ax.hist(
            phish_vals,
            bins=bins,
            density=True,
            alpha=0.58,
            color=COLOR_PHISH,
            edgecolor="white",
            label="Phishing (1)",
        )
        ax.set_title(title)
        ax.set_ylabel("Densidad")
        ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)

    fig.suptitle(
        "Distribución de Características Léxicas: URLs Legítimas vs. Phishing Sintético",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_pr_curves(
    y_test: np.ndarray,
    test_probas: dict[str, np.ndarray],
    model_metrics: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Gráfico 2: Curvas ROC y Precision-Recall en test para los 3 modelos."""
    _configure_style()
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=150)

    for name, y_prob in test_probas.items():
        color = COLOR_MODELS.get(name, "#1E4E79")
        metrics = model_metrics[name]

        fpr_vals, tpr_vals, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(
            fpr_vals,
            tpr_vals,
            linewidth=2.2,
            color=color,
            label=f"{name} (AUC = {metrics['roc_auc']:.4f})",
        )

        prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_prob)
        ax_pr.plot(
            rec_vals,
            prec_vals,
            linewidth=2.2,
            color=color,
            label=f"{name} (PR-AUC = {metrics['pr_auc']:.4f})",
        )

    ax_roc.plot([0, 1], [0, 1], linestyle=":", color="#94A3B8", linewidth=1.5, label="Azar (0.50)")
    ax_roc.set_title("Curva ROC (Conjunto de Prueba)")
    ax_roc.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax_roc.set_ylabel("Tasa de Verdaderos Positivos (Recall)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.03)
    ax_roc.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)

    baseline = float(np.mean(y_test))
    ax_pr.axhline(
        baseline,
        linestyle=":",
        color="#94A3B8",
        linewidth=1.5,
        label=f"Base prevalencia ({baseline:.2f})",
    )
    ax_pr.set_title("Curva Precision-Recall (Conjunto de Prueba)")
    ax_pr.set_xlabel("Recall (Sensibilidad)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.03)
    ax_pr.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)

    fig.suptitle(
        "Comparación de Modelos de Detección de Phishing en URLs",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix_chart(
    best_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Gráfico 3: Matriz de confusión anotada del modelo ganador en test."""
    _configure_style()
    cm_dict = best_summary["confusion_matrix"]
    matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    total = matrix.sum()

    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=150)
    im = ax.imshow(matrix, cmap="Blues", aspect="equal")
    ax.grid(False)

    cell_labels = [
        ["Verdadero Negativo\n(Legítima OK)", "Falso Positivo\n(Enlace legítimo bloqueado)"],
        ["Falso Negativo\n(Phishing omitido)", "Verdadero Positivo\n(Phishing bloqueado)"],
    ]

    threshold = matrix.max() * 0.55
    for i in range(2):
        for j in range(2):
            count = matrix[i, j]
            pct = (count / total) * 100 if total > 0 else 0.0
            txt_color = "white" if count > threshold else "#0F172A"
            ax.text(
                j,
                i,
                f"{count:,}\n({pct:.1f}%)\n{cell_labels[i][j]}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicho: Legítima (0)", "Predicho: Phishing (1)"])
    ax.set_yticklabels(["Real: Legítima (0)", "Real: Phishing (1)"])
    ax.set_xlabel("Predicción del modelo (umbral = 0.50)", labelpad=10)
    ax.set_ylabel("Clase real", labelpad=10)

    subtitle = (
        f"Precision: {best_summary['precision']:.4f}  |  "
        f"Recall: {best_summary['recall']:.4f}  |  "
        f"F1: {best_summary['f1']:.4f}  |  "
        f"FPR: {best_summary['fpr']:.4f}"
    )
    ax.set_title(
        f"Matriz de Confusión — {best_summary['nombre']}\n{subtitle}",
        pad=14,
        fontsize=11,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cantidad de URLs")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_importance_chart(
    importances: list[dict[str, Any]],
    model_name: str,
    output_path: Path,
) -> Path:
    """Gráfico 4: Importancia por permutación (caída de ROC-AUC en test)."""
    _configure_style()
    top_items = list(reversed(importances[:12]))
    names = [item["feature"] for item in top_items]
    means = [item["importance_mean"] for item in top_items]
    stds = [item["importance_std"] for item in top_items]

    fig, ax = plt.subplots(figsize=(9.6, 6.2), dpi=150)
    y_pos = np.arange(len(names))
    colors = [COLOR_PHISH if idx >= len(names) - 4 else COLOR_LEGIT for idx in range(len(names))]

    bars = ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=colors,
        alpha=0.88,
        edgecolor="white",
        capsize=3,
        ecolor="#334155",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Disminución media en ROC-AUC al permutar la característica")
    ax.set_title(
        f"Top 12 Características Más Influyentes (Importancia por Permutación — {model_name})"
    )

    max_right = max((m + s for m, s in zip(means, stds)), default=0.01)
    ax.set_xlim(0, max_right * 1.24)
    for bar, mean_val, std_val in zip(bars, means, stds):
        ax.text(
            max(mean_val + std_val, 0.0) + max_right * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{mean_val:.4f}",
            va="center",
            fontsize=8.8,
            color="#1E293B",
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_charts(
    eval_bundle: dict[str, Any] | None = None,
    img_dir: Path = DEFAULT_IMG_DIR,
) -> list[Path]:
    """Genera los 4 gráficos PNG del proyecto en `docs/img/`."""
    if eval_bundle is None:
        eval_bundle = train_and_evaluate(save_artifacts=False)

    img_dir = Path(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    summary = eval_bundle["summary"]
    paths = [
        plot_feature_distributions(
            eval_bundle["X_full"],
            eval_bundle["y_full"],
            img_dir / "01_distribucion_features_phishing.png",
        ),
        plot_roc_pr_curves(
            eval_bundle["y_test"],
            eval_bundle["test_probas"],
            summary["modelos"],
            img_dir / "02_curvas_roc_pr.png",
        ),
        plot_confusion_matrix_chart(
            summary["mejor_modelo"],
            img_dir / "03_matriz_confusion.png",
        ),
        plot_feature_importance_chart(
            summary["importancia_permutacion"],
            summary["mejor_modelo"]["nombre"],
            img_dir / "04_importancia_caracteristicas.png",
        ),
    ]
    return paths


if __name__ == "__main__":
    generated = generate_all_charts()
    print("Gráficos generados:")
    for chart_path in generated:
        print(f"  - {chart_path}")
