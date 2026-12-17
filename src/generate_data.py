"""Generador reproducible de dataset sintético de URLs legítimas y de phishing.

Seguridad y ética:
- 100% sintético y defensivo: todos los dominios utilizan el TLD reservado
  `.example` (RFC 2606) o direcciones IP del bloque de documentación
  `192.0.2.0/24` (RFC 5737 TEST-NET-1).
- No incluye URLs reales de phishing ni marcas comerciales reales.
- Utiliza un generador combinatorio de miles de dominios únicos y solapamiento
  realista (sitios legítimos con portales de autenticación/tracking y campañas
  de phishing sigiloso sobre sitios comprometidos con HTTPS) para evitar
  métricas triviales de 1.000 y reflejar el rendimiento real en producción.
"""

from __future__ import annotations

from pathlib import Path
import string

import numpy as np
import pandas as pd

from src.features import PROTECTED_BRANDS

SEED = 42
DEFAULT_N_SAMPLES = 12_000
DEFAULT_PHISHING_RATIO = 0.35

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "urls_phishing_sintetico.csv"

ALL_SAFE_TLDS = (
    ".example",
    ".com.example",
    ".co.example",
    ".org.example",
    ".edu.example",
    ".net.example",
    ".xyz.example",
    ".info.example",
)

LEGIT_TLD_PROBS = (0.24, 0.34, 0.18, 0.10, 0.07, 0.05, 0.01, 0.01)
PHISH_TLD_PROBS = (0.14, 0.24, 0.14, 0.04, 0.02, 0.16, 0.14, 0.12)

# Bancos de palabras combinatorias (> 1,200 combinaciones base x variantes)
# compartidos entre sitios legítimos generales y dominios comprometidos/sigilosos.
DOMAIN_PREFIX_WORDS = (
    "portal",
    "centro",
    "grupo",
    "red",
    "servicios",
    "comercio",
    "gestion",
    "soluciones",
    "sistema",
    "oficina",
    "canal",
    "mundo",
    "espacio",
    "zona",
    "linea",
    "punto",
    "mercado",
    "alianza",
    "consultas",
    "proyectos",
    "noticias",
    "cultura",
    "viajes",
    "clinica",
    "tienda",
    "biblioteca",
    "agenda",
    "directorio",
    "comunidad",
    "soporte",
    "enlace",
    "banca",
    "clientes",
    "usuarios",
    "atencion",
)

DOMAIN_SUFFIX_WORDS = (
    "web",
    "digital",
    "online",
    "caribe",
    "andino",
    "costa",
    "norte",
    "sur",
    "local",
    "ciudad",
    "regional",
    "integral",
    "directo",
    "facil",
    "activo",
    "central",
    "movil",
    "virtual",
    "express",
    "plus",
    "docs",
    "datos",
    "ayuda",
    "info",
    "pagos",
    "linea",
    "global",
    "hub",
    "app",
    "net",
    "24",
    "365",
    "seguro",
    "alerta",
    "acceso",
)

LEGIT_SUBDOMAINS = (
    "www",
    "portal",
    "personas",
    "empresas",
    "campus",
    "ayuda",
    "docs",
    "blog",
    "clientes",
    "app",
    "mi",
    "web",
)

AUTH_SUBDOMAINS = (
    "auth",
    "acceso",
    "seguridad",
    "sso",
    "mi-cuenta",
    "soporte",
    "portal-seguro",
    "identidad",
    "clientes",
    "login",
    "validacion",
)

CLEAN_PATH_HEADS = (
    "personas",
    "empresas",
    "ayuda",
    "productos",
    "servicios",
    "noticias",
    "estudiantes",
    "contacto",
    "beneficios",
    "guias",
    "sucursales",
    "campanas",
    "referencia",
    "eventos",
    "portal",
    "inicio",
    "mi-cuenta",
    "consultas",
)

CLEAN_PATH_TAILS = (
    "cuentas",
    "pagos",
    "tarifas",
    "ahorro",
    "creditos",
    "horarios",
    "comunicado",
    "calendario",
    "transferencias",
    "canales",
    "comercios",
    "resumen",
    "ingresar",
    "saldo",
    "estado",
    "preguntas",
    "documentos",
    "perfil",
)

LURE_PATH_SEGMENTS = (
    "verificar-clave",
    "login/verificar-cuenta",
    "desbloqueo/urgente",
    "actualizar/token",
    "alerta/cuenta-suspendida",
    "seguridad/validar-identidad",
    "confirmar/bloqueo",
    "recuperar/credencial",
    "acceso/verificacion",
    "soporte/desbloquear",
    "auth/caducada/actualizar",
    "login/seguridad",
    "cuenta/actualizar-datos",
    "portal/confirmar",
    "validar/acceso",
)

PHISH_SUBDOMAIN_PREFIXES = (
    "login",
    "seguridad",
    "verificar",
    "alerta",
    "soporte",
    "acceso",
    "mi-cuenta",
    "validacion",
    "clientes",
    "actualizacion",
    "auth",
    "portal",
)

HOMOGLYPH_MAP = {"o": "0", "i": "1", "l": "1", "e": "3", "a": "4", "s": "5"}
ALNUM_CHARS = list(string.ascii_lowercase + string.digits)
HEX_CHARS = list("0123456789abcdef")
MIXED_CHARS = list(string.ascii_letters + string.digits)


def _rand_token(rng: np.random.Generator, length: int, alphabet: list[str]) -> str:
    """Genera una cadena aleatoria reproducible usando el generador de NumPy."""
    indices = rng.integers(0, len(alphabet), size=length)
    return "".join(alphabet[int(idx)] for idx in indices)


def _sample_generic_domain(
    rng: np.random.Generator,
    hyphen_prob: float = 0.45,
    digit_prob: float = 0.22,
) -> str:
    """Construye un nombre de dominio genérico combinatorio con alta variedad."""
    w1 = str(rng.choice(DOMAIN_PREFIX_WORDS))
    w2 = str(rng.choice(DOMAIN_SUFFIX_WORDS))
    sep = "-" if rng.random() < hyphen_prob else ""
    label = f"{w1}{sep}{w2}"
    if rng.random() < 0.18:
        w3 = str(rng.choice(["co", "web", "app", "pro", "info", "lat", "2026"]))
        label = f"{label}-{w3}" if rng.random() < 0.7 else f"{label}{w3}"
    elif rng.random() < digit_prob:
        num = int(rng.integers(1, 999))
        label = f"{label}-{num}" if rng.random() < 0.4 else f"{label}{num}"
    return label


def _apply_typosquat(brand: str, rng: np.random.Generator) -> str:
    """Genera una variante typosquatting (distancia Levenshtein 1 a 3) de una marca."""
    variant_type = str(
        rng.choice(["homoglyph", "duplicate", "omit", "swap", "hyphen", "suffix"])
    )
    chars = list(brand)

    if variant_type == "homoglyph":
        replaceable = [i for i, ch in enumerate(chars) if ch in HOMOGLYPH_MAP]
        if replaceable:
            idx = int(rng.choice(replaceable))
            chars[idx] = HOMOGLYPH_MAP[chars[idx]]
            remaining = [i for i in replaceable if i != idx]
            if rng.random() < 0.28 and remaining:
                idx2 = int(rng.choice(remaining))
                chars[idx2] = HOMOGLYPH_MAP[chars[idx2]]
            return "".join(chars)

    if variant_type == "duplicate" and len(chars) >= 4:
        idx = int(rng.integers(1, len(chars)))
        chars.insert(idx, chars[idx])
        return "".join(chars)

    if variant_type == "omit" and len(chars) >= 6:
        idx = int(rng.integers(1, len(chars) - 1))
        del chars[idx]
        return "".join(chars)

    if variant_type == "swap" and len(chars) >= 5:
        idx = int(rng.integers(1, len(chars) - 2))
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        if "".join(chars) != brand:
            return "".join(chars)

    if variant_type == "hyphen" and "-" not in brand and len(brand) >= 6:
        split_at = int(rng.integers(3, len(brand) - 2))
        return f"{brand[:split_at]}-{brand[split_at:]}"

    suffix = str(rng.choice(["s", "e", "x", "1", "24", "co", "app"]))
    return f"{brand}{suffix}"


def _sample_clean_path(rng: np.random.Generator) -> str:
    """Construye una ruta navegacional natural con longitud y profundidad variables."""
    head = str(rng.choice(CLEAN_PATH_HEADS))
    tail = str(rng.choice(CLEAN_PATH_TAILS))
    if rng.random() < 0.25:
        return f"/{head}"
    path = f"/{head}/{tail}"
    if rng.random() < 0.28:
        path = f"{path}/{int(rng.integers(10, 99999))}"
    elif rng.random() < 0.14:
        path = f"{path}/{_rand_token(rng, int(rng.integers(8, 16)), HEX_CHARS)}"
    return path


def _build_legit_standard(rng: np.random.Generator) -> str:
    """URL legítima convencional de portal bancario, universitario o general."""
    use_brand = rng.random() < 0.34
    domain = (
        str(rng.choice(PROTECTED_BRANDS))
        if use_brand
        else _sample_generic_domain(rng, hyphen_prob=0.42, digit_prob=0.20)
    )
    tld = (
        ".edu.example"
        if "unicartagena" in domain
        else str(rng.choice(ALL_SAFE_TLDS, p=LEGIT_TLD_PROBS))
    )

    sub_roll = rng.random()
    if sub_roll < 0.36:
        host = f"{domain}{tld}"
    elif sub_roll < 0.84:
        host = f"{rng.choice(LEGIT_SUBDOMAINS)}.{domain}{tld}"
    else:
        host = f"{rng.choice(LEGIT_SUBDOMAINS)}.{rng.choice(['v2', 'co', 'web', 'app'])}.{domain}{tld}"

    scheme = "http" if rng.random() < 0.07 else "https"
    path = _sample_clean_path(rng)

    query = ""
    if rng.random() < 0.26:
        if rng.random() < 0.55:
            query = f"?ref={int(rng.integers(100, 999999))}"
        else:
            query = f"?id={_rand_token(rng, int(rng.integers(8, 22)), ALNUM_CHARS)}"
    return f"{scheme}://{host}{path}{query}"


def _build_legit_auth_hard_negative(rng: np.random.Generator) -> str:
    """URL legítima de autenticación, soporte o SSO (hard negative realista)."""
    use_brand = rng.random() < 0.48
    domain = (
        str(rng.choice(PROTECTED_BRANDS))
        if use_brand
        else _sample_generic_domain(rng, hyphen_prob=0.50, digit_prob=0.22)
    )
    tld = str(rng.choice(ALL_SAFE_TLDS, p=LEGIT_TLD_PROBS))

    sub_roll = rng.random()
    if sub_roll < 0.55:
        host = f"{rng.choice(AUTH_SUBDOMAINS)}.{domain}{tld}"
    elif sub_roll < 0.88:
        host = f"{rng.choice(AUTH_SUBDOMAINS)}.{rng.choice(LEGIT_SUBDOMAINS)}.{domain}{tld}"
    else:
        host = (
            f"{rng.choice(AUTH_SUBDOMAINS)}."
            f"{rng.choice(['sso', 'v2', 'clientes'])}."
            f"{rng.choice(LEGIT_SUBDOMAINS)}.{domain}{tld}"
        )

    scheme = "http" if rng.random() < 0.08 else "https"
    lure_like_legit = str(
        rng.choice(
            [
                "login",
                "login/seguridad",
                "acceso/seguridad",
                "cuenta/actualizar-datos",
                "soporte/recuperar-clave",
                "portal/confirmar",
                "seguridad/validar-identidad",
                "auth/restablecer",
                "login/verificar-cuenta",
            ]
        )
    )
    path = f"/{lure_like_legit}"
    if rng.random() < 0.25:
        path = f"{path}/{_rand_token(rng, int(rng.integers(8, 16)), MIXED_CHARS)}"

    query = ""
    if rng.random() < 0.58:
        state = _rand_token(rng, int(rng.integers(12, 34)), MIXED_CHARS)
        query = f"?session={state}&lang=es"
    return f"{scheme}://{host}{path}{query}"


def _build_legit_partner_campaign(rng: np.random.Generator) -> str:
    """URL legítima de aliado, campaña o portal marca blanca (hard negative)."""
    domain = _sample_generic_domain(rng, hyphen_prob=0.55, digit_prob=0.30)
    tld = str(rng.choice(ALL_SAFE_TLDS, p=LEGIT_TLD_PROBS))

    roll = rng.random()
    if roll < 0.14:
        # Portal legítimo de aliado/marca blanca que incluye el nombre de la marca en subdominio
        brand = str(rng.choice(PROTECTED_BRANDS))
        host = f"{brand}.aliados.{domain}{tld}"
    elif roll < 0.55:
        host = f"promo-{int(rng.choice([2025, 2026]))}.{domain}{tld}"
    else:
        host = f"docs.api.v{int(rng.integers(1, 4))}.{domain}{tld}"

    scheme = "http" if rng.random() < 0.10 else "https"
    if rng.random() < 0.35:
        path = f"/{rng.choice(LURE_PATH_SEGMENTS)}"
    else:
        path = _sample_clean_path(rng)

    if rng.random() < 0.40:
        path = f"{path}/{_rand_token(rng, int(rng.integers(10, 20)), MIXED_CHARS)}"

    query = ""
    if rng.random() < 0.65:
        cid = _rand_token(rng, int(rng.integers(12, 32)), MIXED_CHARS)
        query = f"?utm_source=boletin&cid={cid}"
    return f"{scheme}://{host}{path}{query}"


def _build_legit_internal_lab(rng: np.random.Generator) -> str:
    """URL legítima poco frecuente: IP de laboratorio RFC 5737 o intranet HTTP."""
    if rng.random() < 0.45:
        octet = int(rng.integers(1, 255))
        path = str(rng.choice(["/health", "/status", "/metrics", "/api/v1/ping", "/login"]))
        return f"http://192.0.2.{octet}{path}"

    brand = str(rng.choice(PROTECTED_BRANDS))
    if rng.random() < 0.35:
        # Nombre corporativo legítimo parecido (distancia 1-2, ej. filial plural/regional)
        near_name = f"{brand}s" if not brand.endswith("s") else f"{brand}co"
        return f"https://www.{near_name}.example{_sample_clean_path(rng)}"

    path = str(rng.choice(["/intranet/manuales", "/boletin/2026/archivo", "/estado/servicios"]))
    return f"http://intranet.{brand}.example{path}"


def _build_phish_typosquat(rng: np.random.Generator) -> str:
    """Phishing por typosquatting (pequeña distancia Levenshtein a marca protegida)."""
    brand = str(rng.choice(PROTECTED_BRANDS))
    spoofed = _apply_typosquat(brand, rng)
    tld = str(rng.choice(ALL_SAFE_TLDS, p=PHISH_TLD_PROBS))

    sub_roll = rng.random()
    if sub_roll < 0.42:
        host = f"{spoofed}{tld}"
    elif sub_roll < 0.78:
        host = f"{rng.choice(PHISH_SUBDOMAIN_PREFIXES)}.{spoofed}{tld}"
    else:
        host = (
            f"{rng.choice(PHISH_SUBDOMAIN_PREFIXES)}."
            f"{rng.choice(['web', 'seguro', 'online'])}.{spoofed}{tld}"
        )

    scheme = "https" if rng.random() < 0.56 else "http"
    path = (
        f"/{rng.choice(LURE_PATH_SEGMENTS)}"
        if rng.random() < 0.65
        else _sample_clean_path(rng)
    )

    query = ""
    if rng.random() < 0.48:
        tok = _rand_token(rng, int(rng.integers(10, 34)), MIXED_CHARS)
        query = f"?id={tok}"
    return f"{scheme}://{host}{path}{query}"


def _build_phish_brand_subdomain(rng: np.random.Generator) -> str:
    """Phishing ocultando la marca real en subdominios sobre un dominio atacante."""
    brand = str(rng.choice(PROTECTED_BRANDS))
    attacker_domain = _sample_generic_domain(rng, hyphen_prob=0.60, digit_prob=0.25)
    tld = str(rng.choice(ALL_SAFE_TLDS, p=PHISH_TLD_PROBS))

    prefix_count = int(rng.choice([1, 2, 3], p=[0.30, 0.48, 0.22]))
    prefixes = [str(rng.choice(PHISH_SUBDOMAIN_PREFIXES)) for _ in range(prefix_count)]
    insert_pos = int(rng.integers(0, len(prefixes) + 1))
    prefixes.insert(insert_pos, brand)
    host = f"{'.'.join(prefixes)}.{attacker_domain}{tld}"

    scheme = "https" if rng.random() < 0.50 else "http"
    path = (
        f"/{rng.choice(LURE_PATH_SEGMENTS)}"
        if rng.random() < 0.74
        else _sample_clean_path(rng)
    )

    query = ""
    if rng.random() < 0.52:
        tok = _rand_token(rng, int(rng.integers(12, 38)), MIXED_CHARS)
        query = f"?verify={tok}&ref={int(rng.integers(1000, 999999))}"
    return f"{scheme}://{host}{path}{query}"


def _build_phish_ip_literal(rng: np.random.Generator) -> str:
    """Phishing servido directamente desde una IP literal RFC 5737 (192.0.2.x)."""
    octet = int(rng.integers(1, 255))
    brand = str(rng.choice(PROTECTED_BRANDS))
    scheme = "https" if rng.random() < 0.16 else "http"
    lure = str(rng.choice(LURE_PATH_SEGMENTS))

    path = f"/{brand}/{lure}" if rng.random() < 0.60 else f"/{lure}"

    query = ""
    if rng.random() < 0.50:
        query = f"?u={int(rng.integers(10000, 9999999))}&s={_rand_token(rng, 10, HEX_CHARS)}"
    return f"{scheme}://192.0.2.{octet}{path}{query}"


def _build_phish_obfuscated_lure(rng: np.random.Generator) -> str:
    """Phishing con truco '@', URL larga, guiones excesivos o alta entropía."""
    brand = str(rng.choice(PROTECTED_BRANDS))
    attacker_domain = _sample_generic_domain(rng, hyphen_prob=0.65, digit_prob=0.30)
    tld = str(rng.choice(ALL_SAFE_TLDS, p=PHISH_TLD_PROBS))
    scheme = "https" if rng.random() < 0.48 else "http"

    if rng.random() < 0.28:
        host_section = f"{brand}.example@{attacker_domain}{tld}"
    else:
        suffix_tag = str(rng.choice(["verificacion", "alerta-24h", "desbloqueo", "seguro"]))
        host_section = f"{brand}-{suffix_tag}{tld}"

    rand_seg = _rand_token(rng, int(rng.integers(12, 24)), MIXED_CHARS)
    lure = str(rng.choice(LURE_PATH_SEGMENTS))
    path = f"/{lure}/{rand_seg}"

    tok = _rand_token(rng, int(rng.integers(20, 48)), MIXED_CHARS)
    query = f"?auth={tok}&retry={int(rng.integers(1, 9))}"
    return f"{scheme}://{host_section}{path}{query}"


def _build_phish_compromised_stealthy(rng: np.random.Generator) -> str:
    """Phishing sigiloso o en sitio legítimo comprometido (hard positive realista).

    Comparte el espacio de dominios combinatorios con sitios legítimos,
    dificultando la clasificación exclusivamente por longitud o entropía del host.
    """
    domain = _sample_generic_domain(rng, hyphen_prob=0.45, digit_prob=0.22)
    tld = str(rng.choice(ALL_SAFE_TLDS, p=PHISH_TLD_PROBS))
    scheme = "https" if rng.random() < 0.74 else "http"

    sub_roll = rng.random()
    if sub_roll < 0.36:
        host = f"{domain}{tld}"
    elif sub_roll < 0.82:
        host = f"{rng.choice(LEGIT_SUBDOMAINS + AUTH_SUBDOMAINS)}.{domain}{tld}"
    else:
        host = f"{rng.choice(PHISH_SUBDOMAIN_PREFIXES)}.{rng.choice(['web', 'app', 'v2'])}.{domain}{tld}"

    if rng.random() < 0.48:
        path = f"/{rng.choice(LURE_PATH_SEGMENTS)}"
    else:
        path = _sample_clean_path(rng)

    if rng.random() < 0.30:
        path = f"{path}/{_rand_token(rng, int(rng.integers(8, 18)), MIXED_CHARS)}"

    query = ""
    if rng.random() < 0.42:
        query = f"?ref={_rand_token(rng, int(rng.integers(8, 28)), MIXED_CHARS)}"
    return f"{scheme}://{host}{path}{query}"


def generate_synthetic_dataset(
    n_samples: int = DEFAULT_N_SAMPLES,
    phishing_ratio: float = DEFAULT_PHISHING_RATIO,
    seed: int = SEED,
) -> pd.DataFrame:
    """Genera un DataFrame realista de URLs sintéticas legítimas y phishing."""
    rng = np.random.default_rng(seed)
    n_phishing = int(round(n_samples * phishing_ratio))
    n_legit = n_samples - n_phishing

    records: list[dict[str, object]] = []

    legit_builders = [
        ("legit_estandar", 0.44, _build_legit_standard),
        ("legit_autenticacion", 0.27, _build_legit_auth_hard_negative),
        ("legit_campana_aliado", 0.24, _build_legit_partner_campaign),
        ("legit_intranet_lab", 0.05, _build_legit_internal_lab),
    ]
    legit_probs = [item[1] for item in legit_builders]
    legit_choices = rng.choice(len(legit_builders), size=n_legit, p=legit_probs)
    for idx in legit_choices:
        category, _, builder = legit_builders[int(idx)]
        records.append({"url": builder(rng), "label": 0, "category": category})

    phish_builders = [
        ("phish_typosquatting", 0.19, _build_phish_typosquat),
        ("phish_subdominio_marca", 0.18, _build_phish_brand_subdomain),
        ("phish_ip_literal", 0.08, _build_phish_ip_literal),
        ("phish_ofuscacion_senuelo", 0.17, _build_phish_obfuscated_lure),
        ("phish_sitio_comprometido", 0.38, _build_phish_compromised_stealthy),
    ]
    phish_probs = [item[1] for item in phish_builders]
    phish_choices = rng.choice(len(phish_builders), size=n_phishing, p=phish_probs)
    for idx in phish_choices:
        category, _, builder = phish_builders[int(idx)]
        records.append({"url": builder(rng), "label": 1, "category": category})

    df = pd.DataFrame(records)
    order = rng.permutation(len(df))
    df = df.iloc[order].reset_index(drop=True)
    return df


def save_synthetic_dataset(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    n_samples: int = DEFAULT_N_SAMPLES,
    phishing_ratio: float = DEFAULT_PHISHING_RATIO,
    seed: int = SEED,
) -> pd.DataFrame:
    """Genera y guarda el dataset sintético en formato CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(
        n_samples=n_samples,
        phishing_ratio=phishing_ratio,
        seed=seed,
    )
    df.to_csv(output_path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    dataset = save_synthetic_dataset()
    phish_pct = dataset["label"].mean() * 100
    print(
        f"Dataset sintético generado en {DEFAULT_OUTPUT_PATH} "
        f"({len(dataset):,} URLs | {phish_pct:.1f}% phishing)."
    )
