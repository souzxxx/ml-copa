"""Módulo de ingestão, validação e normalização de dados de futebol internacional."""

from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS_RESULTS: set[str] = {
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "city",
    "country",
    "neutral",
}

# Mapeamento de variações conhecidas de nomes de seleções para nomes canônicos.
TEAM_NAME_MAPPING: dict[str, str] = {
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Türkiye": "Turkey",
    "Czechia": "Czech Republic",
    "China PR": "China",
    "United States": "USA",
    "Russian Federation": "Russia",
    "Eswatini": "Swaziland",
    "Cabo Verde": "Cape Verde",
    "Congo DR": "DR Congo",
    "Timor-Leste": "East Timor",
    "Brunei Darussalam": "Brunei",
    "Kyrgyz Republic": "Kyrgyzstan",
    "St Kitts and Nevis": "Saint Kitts and Nevis",
    "St Lucia": "Saint Lucia",
    "St Vincent and the Grenadines": "Saint Vincent and the Grenadines",
}


def load_results(
    path: Path,
    chunksize: int | None = None,
) -> pd.DataFrame:
    """Carrega CSV de resultados internacionais de futebol.

    Args:
        path: Caminho para o arquivo CSV.
        chunksize: Se fornecido, carrega em chunks e concatena.

    Returns:
        DataFrame validado e limpo.
    """
    read_kwargs: dict = {
        "parse_dates": ["date"],
        "dtype": {
            "home_score": "Int64",
            "away_score": "Int64",
        },
    }

    if chunksize is not None:
        chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(path, chunksize=chunksize, **read_kwargs):
            chunk = validate_results(chunk)
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.read_csv(path, **read_kwargs)
        df = validate_results(df)

    df = normalize_team_names(df, columns=["home_team", "away_team"])
    return df.sort_values("date").reset_index(drop=True)


def load_rankings(path: Path) -> pd.DataFrame:
    """Carrega CSV de rankings FIFA.

    Args:
        path: Caminho para o arquivo CSV.

    Returns:
        DataFrame com rankings normalizados.
    """
    df = pd.read_csv(path)

    # Detecta coluna de data (varia entre datasets)
    date_col: str | None = None
    for candidate in ["rank_date", "date", "Date"]:
        if candidate in df.columns:
            date_col = candidate
            break

    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col])

    # Detecta coluna de nome da seleção
    team_col: str | None = None
    for candidate in ["country_full", "team", "Team", "country"]:
        if candidate in df.columns:
            team_col = candidate
            break

    if team_col is not None:
        df = normalize_team_names(df, columns=[team_col])

    return df


def load_world_cup_matches(path: Path) -> pd.DataFrame:
    """Carrega CSV de partidas da Copa do Mundo.

    Args:
        path: Caminho para o arquivo CSV.

    Returns:
        DataFrame com partidas da Copa do Mundo.
    """
    df = pd.read_csv(path)

    # Tenta parsear colunas de data comuns
    for candidate in ["date", "Date", "Datetime"]:
        if candidate in df.columns:
            df[candidate] = pd.to_datetime(df[candidate], errors="coerce")
            break

    # Normaliza nomes de seleções em colunas detectadas
    team_columns: list[str] = [
        col for col in df.columns
        if any(kw in col.lower() for kw in ["team", "home", "away"])
        and df[col].dtype == object
    ]
    if team_columns:
        df = normalize_team_names(df, columns=team_columns)

    return df


def validate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Valida e limpa DataFrame de resultados internacionais.

    Args:
        df: DataFrame bruto.

    Returns:
        DataFrame validado.

    Raises:
        ValueError: Se colunas obrigatórias estiverem ausentes.
    """
    missing_columns = EXPECTED_COLUMNS_RESULTS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Colunas obrigatórias ausentes: {missing_columns}"
        )

    # Drop rows com scores nulos
    df = df.dropna(subset=["home_score", "away_score"]).copy()

    # Garante tipos corretos
    df["date"] = pd.to_datetime(df["date"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(bool)

    # Valida scores não-negativos
    invalid_scores = (df["home_score"] < 0) | (df["away_score"] < 0)
    if invalid_scores.any():
        df = df[~invalid_scores]

    return df


def normalize_team_names(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Normaliza nomes de seleções usando mapeamento canônico.

    Args:
        df: DataFrame com colunas de nomes de seleções.
        columns: Lista de colunas para normalizar.

    Returns:
        DataFrame com nomes normalizados.
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].replace(TEAM_NAME_MAPPING)
    return df
