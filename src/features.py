"""Extracción léxica y similitud de marca para detección de phishing en URLs.

Todas las características se calculan en Python puro (sin peticiones de red ni
resolución DNS) a partir de la estructura sintáctica de la URL y la distancia
de edición (Levenshtein) frente a marcas ficticias protegidas.
"""

from __future__ import annotations

from collections import Counter
import ipaddress
import math
from typing import Iterable
from urllib.parse import urlsplit

import pandas as pd

# Marcas bancarias y académicas estrictamente ficticias (sin marcas reales).
PROTECTED_BRANDS: tuple[str, ...] = (
    "bancocaribe",
    "pagoseguro",
    "billeteradigital",
    "unicartagena-demo",
    "coopandina",
    "credifacil",
    "ahorroseguro",
    "banconorte-demo",
)

# Términos léxicos frecuentes en señuelos de robo de credenciales (español/inglés).
SUSPICIOUS_URL_TERMS: tuple[str, ...] = (
    "verificar",
    "verificacion",
    "clave",
    "desbloqueo",
    "desbloquear",
    "actualizar",
    "alerta",
    "seguridad",
    "login",
    "confirmar",
    "suspendida",
    "bloqueo",
    "validar",
    "recuperar",
    "urgente",
    "identidad",
    "credencial",
    "restablecer",
    "caducada",
    "autenticacion",
)

# Sufijos de dos niveles reconocidos para separar dominio registrable y subdominios.
TWO_LEVEL_SUFFIXES: frozenset[str] = frozenset(
    {
        "com.example",
        "edu.example",
        "org.example",
        "co.example",
        "net.example",
        "xyz.example",
        "info.example",
        "gov.example",
        "com.co",
        "edu.co",
        "org.co",
        "gov.co",
        "co.uk",
        "com.mx",
        "com.br",
    }
)

# Orden fijo de las 16 características numéricas usadas por los modelos.
FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "host_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "has_ip_host",
    "is_https",
    "has_at_symbol",
    "subdomain_depth",
    "path_entropy",
    "host_entropy",
    "suspicious_keyword_count",
    "min_brand_edit_distance",
    "brand_in_subdomain_not_domain",
    "query_length",
    "digit_ratio",
)


def levenshtein_distance(source: str, target: str) -> int:
    """Calcula la distancia de edición de Levenshtein entre dos cadenas.

    Implementación en Python puro (algoritmo de Wagner-Fischer con memoria
    O(min(len(source), len(target)))) para detectar typosquatting.
    """
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)

    # Garantiza que target sea la cadena más corta para reducir memoria.
    if len(source) < len(target):
        source, target = target, source

    previous_row = list(range(len(target) + 1))
    for i, src_char in enumerate(source, start=1):
        current_row = [i]
        for j, tgt_char in enumerate(target, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if src_char == tgt_char else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row

    return previous_row[-1]


def shannon_entropy(text: str) -> float:
    """Calcula la entropía de Shannon (en bits por carácter) de una cadena."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def is_ip_address(hostname: str) -> bool:
    """Indica si el host corresponde a una dirección IPv4 o IPv6 literal."""
    if not hostname:
        return False
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _normalize_url(url: str) -> str:
    """Asegura un esquema explícito para que urlsplit separe correctamente el host."""
    cleaned = url.strip()
    if "://" not in cleaned:
        return f"http://{cleaned}"
    return cleaned


def split_domain_parts(hostname: str) -> tuple[list[str], str]:
    """Separa un hostname en lista de subdominios y etiqueta del dominio registrable.

    Ejemplo:
        'login.seguridad.bancocaribe.com.example' -> (['login', 'seguridad'], 'bancocaribe')
    """
    host = hostname.lower().strip(".")
    if not host or is_ip_address(host):
        return [], host

    labels = [part for part in host.split(".") if part]
    if len(labels) < 2:
        return [], host

    last_two = f"{labels[-2]}.{labels[-1]}"
    if last_two in TWO_LEVEL_SUFFIXES and len(labels) >= 3:
        return labels[:-3], labels[-3]

    return labels[:-2], labels[-2]


def closest_protected_brand(
    registered_label: str,
    brands: tuple[str, ...] = PROTECTED_BRANDS,
) -> tuple[str, int]:
    """Devuelve la marca protegida más cercana y su distancia de Levenshtein."""
    label = registered_label.lower()
    best_brand = brands[0]
    best_distance = levenshtein_distance(label, best_brand)
    for brand in brands[1:]:
        dist = levenshtein_distance(label, brand)
        if dist < best_distance:
            best_brand = brand
            best_distance = dist
    return best_brand, best_distance


def extract_url_features(url: str) -> dict[str, float]:
    """Extrae las 16 características léxicas y de suplantación de marca de una URL."""
    raw_url = url.strip()
    normalized = _normalize_url(raw_url)
    parsed = urlsplit(normalized)

    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    netloc = parsed.netloc or ""

    url_length = len(raw_url)
    host_length = len(hostname)
    num_dots = raw_url.count(".")
    num_hyphens = raw_url.count("-")
    num_digits = sum(ch.isdigit() for ch in raw_url)

    ip_host = is_ip_address(hostname)
    has_ip_host = 1 if ip_host else 0
    is_https = 1 if scheme == "https" else 0
    has_at_symbol = 1 if ("@" in netloc or "@" in raw_url) else 0

    subdomains, registered_label = split_domain_parts(hostname)
    subdomain_depth = 0 if ip_host else len(subdomains)

    path_clean = path.strip("/")
    path_entropy = round(shannon_entropy(path_clean), 4)
    host_entropy = round(shannon_entropy(hostname), 4)

    lower_content = f"{hostname}{path}?{query}".lower()
    suspicious_keyword_count = sum(
        1 for term in SUSPICIOUS_URL_TERMS if term in lower_content
    )

    _, min_brand_edit_distance = closest_protected_brand(registered_label)

    # Detecta si una marca protegida aparece en subdominios o en userinfo (@),
    # pero NO es el dominio registrable real (suplantación por subdominio).
    userinfo = (parsed.username or "").lower()
    subdomain_context = ".".join(subdomains)
    combined_prefix = f"{userinfo}.{subdomain_context}"
    brand_in_prefix = any(brand in combined_prefix for brand in PROTECTED_BRANDS)
    brand_is_registered = registered_label in PROTECTED_BRANDS
    brand_in_subdomain_not_domain = 1 if (brand_in_prefix and not brand_is_registered) else 0

    query_length = len(query)
    digit_ratio = round(num_digits / url_length, 4) if url_length > 0 else 0.0

    return {
        "url_length": float(url_length),
        "host_length": float(host_length),
        "num_dots": float(num_dots),
        "num_hyphens": float(num_hyphens),
        "num_digits": float(num_digits),
        "has_ip_host": float(has_ip_host),
        "is_https": float(is_https),
        "has_at_symbol": float(has_at_symbol),
        "subdomain_depth": float(subdomain_depth),
        "path_entropy": float(path_entropy),
        "host_entropy": float(host_entropy),
        "suspicious_keyword_count": float(suspicious_keyword_count),
        "min_brand_edit_distance": float(min_brand_edit_distance),
        "brand_in_subdomain_not_domain": float(brand_in_subdomain_not_domain),
        "query_length": float(query_length),
        "digit_ratio": float(digit_ratio),
    }


def extract_features_dataframe(urls: Iterable[str]) -> pd.DataFrame:
    """Convierte una colección de URLs en un DataFrame con las 16 columnas numéricas."""
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES))


def explain_url_flags(url: str, features: dict[str, float] | None = None) -> list[str]:
    """Genera explicaciones legibles en español de las señales léxicas activadas."""
    feats = features if features is not None else extract_url_features(url)
    normalized = _normalize_url(url.strip())
    parsed = urlsplit(normalized)
    hostname = (parsed.hostname or "").lower()
    _, registered_label = split_domain_parts(hostname)
    closest_brand, edit_dist = closest_protected_brand(registered_label)

    flags: list[str] = []

    if feats["has_ip_host"] >= 1.0:
        flags.append(
            f"Host con dirección IP literal ({hostname}) en lugar de un dominio institucional."
        )
    if feats["has_at_symbol"] >= 1.0:
        flags.append(
            "Contiene símbolo '@' en la URL (técnica de ofuscación de destino real)."
        )
    if feats["brand_in_subdomain_not_domain"] >= 1.0:
        flags.append(
            f"Marca protegida usada en subdominio/prefijo, pero el dominio real es '{registered_label}'."
        )
    if 1 <= edit_dist <= 3 and feats["has_ip_host"] < 1.0:
        flags.append(
            f"Posible typosquatting: '{registered_label}' está a distancia Levenshtein "
            f"{edit_dist} de la marca protegida '{closest_brand}'."
        )
    if feats["is_https"] < 1.0:
        flags.append("Conexión sin cifrado HTTPS (esquema HTTP en texto plano).")
    if feats["subdomain_depth"] >= 3.0:
        flags.append(
            f"Exceso de subdominios encadenados (profundidad = {int(feats['subdomain_depth'])})."
        )
    if feats["suspicious_keyword_count"] >= 2.0:
        lower_url = url.lower()
        matched = [t for t in SUSPICIOUS_URL_TERMS if t in lower_url][:5]
        flags.append(
            f"Múltiples términos de urgencia/credenciales ({int(feats['suspicious_keyword_count'])}): "
            f"{', '.join(matched)}."
        )
    elif feats["suspicious_keyword_count"] == 1.0:
        lower_url = url.lower()
        matched = [t for t in SUSPICIOUS_URL_TERMS if t in lower_url]
        flags.append(f"Presencia de término sensible en la ruta/host: {', '.join(matched)}.")
    if feats["url_length"] >= 75.0:
        flags.append(f"URL inusualmente extensa ({int(feats['url_length'])} caracteres).")
    if feats["num_hyphens"] >= 4.0:
        flags.append(f"Uso elevado de guiones ({int(feats['num_hyphens'])} guiones).")
    if feats["path_entropy"] >= 3.8 or feats["host_entropy"] >= 3.8:
        flags.append(
            f"Alta entropía léxica (path={feats['path_entropy']:.2f}, host={feats['host_entropy']:.2f}), "
            "asociada a cadenas aleatorias u ofuscación."
        )
    if feats["query_length"] >= 35.0:
        flags.append(
            f"Parámetros de consulta extensos ({int(feats['query_length'])} caracteres)."
        )
    if feats["digit_ratio"] >= 0.18:
        flags.append(
            f"Alta proporción de dígitos en la URL ({feats['digit_ratio'] * 100:.1f}%)."
        )

    return flags
