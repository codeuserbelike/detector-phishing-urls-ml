"""Pruebas unitarias para el detector de phishing en URLs."""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest

from src.features import (
    FEATURE_NAMES,
    extract_features_dataframe,
    extract_url_features,
    levenshtein_distance,
)
from src.generate_data import generate_synthetic_dataset
from src.predict import main as predict_cli_main
from src.predict import predict_url
from src.train import build_candidate_models, train_and_evaluate

RFC5737_TEST_NET_1 = ipaddress.ip_network("192.0.2.0/24")
FORBIDDEN_REAL_BRANDS = (
    "bancolombia",
    "davivienda",
    "nequi",
    "daviplata",
    "bbva",
    "scotiabank",
    "citibank",
    "paypal",
)


def test_levenshtein_distance_accuracy() -> None:
    """Verifica el cálculo exacto de distancia de Levenshtein para typosquatting."""
    assert levenshtein_distance("bancocaribe", "bancocaribe") == 0
    assert levenshtein_distance("bancocaribe", "banc0caribe") == 1  # sustitución
    assert levenshtein_distance("bancocaribe", "bancocaribee") == 1  # inserción
    assert levenshtein_distance("bancocaribe", "bancocarib") == 1  # eliminación
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance("pagoseguro", "pag0segur0") == levenshtein_distance(
        "pag0segur0", "pagoseguro"
    )


def test_extract_url_features_legit_vs_phishing() -> None:
    """Compara rasgos léxicos extraídos de URLs legítimas frente a patrones de phishing."""
    legit_url = "https://www.bancocaribe.example/personas/cuentas"
    phish_sub_url = (
        "http://login.seguridad.bancocaribe.cuenta-alerta.xyz.example/"
        "verificar-clave?token=a8f9k2m1x7q9z4"
    )
    phish_ip_url = "http://192.0.2.44/login/verificar-clave"
    phish_typo_url = "https://banc0caribe.com.example/desbloqueo"

    legit_f = extract_url_features(legit_url)
    phish_sub_f = extract_url_features(phish_sub_url)
    phish_ip_f = extract_url_features(phish_ip_url)
    phish_typo_f = extract_url_features(phish_typo_url)

    assert tuple(legit_f.keys()) == FEATURE_NAMES
    assert legit_f["is_https"] == 1.0
    assert legit_f["has_ip_host"] == 0.0
    assert legit_f["min_brand_edit_distance"] == 0.0
    assert legit_f["brand_in_subdomain_not_domain"] == 0.0

    assert phish_sub_f["is_https"] == 0.0
    assert phish_sub_f["brand_in_subdomain_not_domain"] == 1.0
    assert phish_sub_f["subdomain_depth"] >= 3.0
    assert phish_sub_f["suspicious_keyword_count"] > legit_f["suspicious_keyword_count"]
    assert phish_sub_f["url_length"] > legit_f["url_length"]

    assert phish_ip_f["has_ip_host"] == 1.0
    assert phish_typo_f["min_brand_edit_distance"] == 1.0


def test_dataset_schema_and_safety() -> None:
    """Garantiza esquema válido y que 100% de URLs sean sintéticas (.example o RFC 5737)."""
    df = generate_synthetic_dataset(n_samples=1_500, phishing_ratio=0.35, seed=42)

    assert list(df.columns) == ["url", "label", "category"]
    assert len(df) == 1_500
    assert not df.isna().any().any()
    assert set(df["label"].unique()) == {0, 1}
    assert 0.33 <= df["label"].mean() <= 0.37

    for url in df["url"]:
        lower_url = url.lower()
        for forbidden in FORBIDDEN_REAL_BRANDS:
            assert forbidden not in lower_url, f"Marca real prohibida detectada: {url}"

        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        assert host, f"URL sin hostname válido: {url}"

        if host.endswith(".example"):
            continue

        ip_obj = ipaddress.ip_address(host)
        assert ip_obj in RFC5737_TEST_NET_1, (
            f"Host inseguro fuera de .example y RFC 5737 (192.0.2.0/24): {url}"
        )


def test_pipeline_fit_predict_bounds() -> None:
    """Verifica que los 3 modelos entrenen y devuelvan probabilidades válidas en [0, 1]."""
    df = generate_synthetic_dataset(n_samples=600, phishing_ratio=0.35, seed=42)
    X = extract_features_dataframe(df["url"])
    y = df["label"].to_numpy(dtype=int)

    for name, model in build_candidate_models(seed=42).items():
        model.fit(X.iloc[:450], y[:450])
        probs = model.predict_proba(X.iloc[450:])[:, 1]
        preds = model.predict(X.iloc[450:])

        assert probs.shape == (150,), f"Forma inesperada en {name}"
        assert np.all((probs >= 0.0) & (probs <= 1.0)), f"Probabilidades fuera de [0, 1] en {name}"
        assert set(np.unique(preds)).issubset({0, 1}), f"Predicciones no binarias en {name}"


def test_model_roc_auc_above_threshold(tmp_path: Path) -> None:
    """Comprueba que el modelo ganador supere ROC-AUC > 0.90 en conjunto de prueba."""
    df = generate_synthetic_dataset(n_samples=2_500, phishing_ratio=0.35, seed=42)
    eval_bundle = train_and_evaluate(
        df=df,
        model_path=tmp_path / "model.joblib",
        report_path=tmp_path / "resumen.json",
        seed=42,
        save_artifacts=True,
    )

    best = eval_bundle["summary"]["mejor_modelo"]
    assert best["roc_auc"] > 0.90
    assert best["pr_auc"] > 0.85
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "resumen.json").exists()


def test_cli_single_url_explanation_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifica el CLI de predicción individual, nivel de riesgo y banderas léxicas."""
    df = generate_synthetic_dataset(n_samples=2_000, phishing_ratio=0.35, seed=42)
    model_file = tmp_path / "phishing_model.joblib"
    train_and_evaluate(
        df=df,
        model_path=model_file,
        report_path=tmp_path / "report.json",
        seed=42,
        save_artifacts=True,
    )

    suspicious_url = (
        "http://login.seguridad.bancocaribe.cuenta-alerta.xyz.example/verificar-clave"
    )
    exit_code = predict_cli_main(["--url", suspicious_url, "--model", str(model_file)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Prob. de phishing" in captured.out
    assert "Nivel de riesgo" in captured.out
    assert "ALTO" in captured.out
    assert "Banderas rojas lexicas detectadas" in captured.out

    # Verifica también salida estructurada JSON y comportamiento sobre URL legítima
    exit_json = predict_cli_main(
        [
            "--url",
            "https://www.bancocaribe.example/personas/cuentas",
            "--model",
            str(model_file),
            "--json",
        ]
    )
    json_out = capsys.readouterr().out
    assert exit_json == 0
    payload = json.loads(json_out)
    assert payload["nivel_riesgo"] in {"BAJO", "MEDIO", "ALTO"}
    assert 0.0 <= payload["probabilidad_phishing"] <= 1.0

    direct = predict_url(suspicious_url, model_path=model_file)
    assert direct["nivel_riesgo"] == "ALTO"
    assert len(direct["senales_detectadas"]) >= 2
