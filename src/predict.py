"""CLI para evaluar el riesgo de phishing de una URL individual.

Ejemplo de uso:
    python -m src.predict --url "http://login.seguridad.bancocaribe.cuenta-alerta.xyz.example/verificar-clave"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd

from src.features import FEATURE_NAMES, explain_url_flags, extract_url_features
from src.train import DEFAULT_MODEL_PATH


def classify_risk_level(probability: float) -> tuple[str, str]:
    """Asigna nivel de riesgo operativo (ALTO / MEDIO / BAJO) y acción sugerida."""
    if probability >= 0.70:
        return (
            "ALTO",
            "Bloquear enlace o enviar a cuarentena; alta probabilidad de phishing.",
        )
    if probability >= 0.35:
        return (
            "MEDIO",
            "Mostrar advertencia al usuario y escalar a revisión analítica.",
        )
    return (
        "BAJO",
        "Patrón léxico consistente con una URL legítima.",
    )


def predict_url(url: str, model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Puntúa una URL con el modelo entrenado y explica sus señales léxicas."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en '{model_path}'. "
            "Ejecuta primero `python main.py` para entrenar y guardar el modelo."
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    model_name = bundle.get("model_name", type(model).__name__)
    feature_names = bundle.get("feature_names", list(FEATURE_NAMES))

    features = extract_url_features(url)
    row = pd.DataFrame([features], columns=feature_names)
    prob = float(model.predict_proba(row)[0, 1])

    risk_level, action = classify_risk_level(prob)
    flags = explain_url_flags(url, features=features)

    return {
        "url": url,
        "modelo": model_name,
        "probabilidad_phishing": round(prob, 4),
        "nivel_riesgo": risk_level,
        "accion_sugerida": action,
        "senales_detectadas": flags,
        "caracteristicas": features,
    }


def format_prediction_report(result: dict[str, Any]) -> str:
    """Formatea la predicción como reporte legible para consola."""
    prob_pct = result["probabilidad_phishing"] * 100
    lines = [
        "=" * 72,
        "  DETECTOR DE PHISHING EN URLs (ML + ANALISIS LEXICO)",
        "=" * 72,
        f"  URL evaluada       : {result['url']}",
        f"  Modelo             : {result['modelo']}",
        f"  Prob. de phishing  : {prob_pct:.2f}% ({result['probabilidad_phishing']:.4f})",
        f"  Nivel de riesgo    : {result['nivel_riesgo']}",
        f"  Accion sugerida    : {result['accion_sugerida']}",
        "-" * 72,
        "  Banderas rojas lexicas detectadas:",
    ]

    flags = result["senales_detectadas"]
    if flags:
        for idx, flag in enumerate(flags[:6], start=1):
            lines.append(f"    {idx}. {flag}")
    else:
        lines.append("    - Sin banderas rojas lexicas relevantes detectadas.")

    lines.append("=" * 72)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos del CLI."""
    parser = argparse.ArgumentParser(
        description="Evalúa el riesgo de phishing de una URL usando análisis léxico y ML."
    )
    parser.add_argument(
        "--url",
        required=True,
        help="URL a analizar (ej. 'http://192.0.2.44/login/verificar-clave').",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Ruta al artefacto .joblib entrenado (opcional).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime el resultado estructurado en formato JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del CLI de predicción individual."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        result = predict_url(args.url, model_path=args.model)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_prediction_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
