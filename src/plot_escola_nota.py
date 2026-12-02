
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import unicodedata

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR = BASE_DIR / "encoders"
EDA_OUT_DIR = BASE_DIR / "outputs" / "eda"

# Mapeamento oficial do INEP para TP_ESCOLA
MAPA_ESCOLA_INEP = {
    1: "Não Respondeu",
    2: "Pública",
    3: "Privada",
}

ORDEM_ESCOLA = [
    "Privada",
    "Pública",
    "Não Respondeu",
]

# Cores fixas para cada categoria
CORES_ESCOLA = {
    "Privada": "#1f77b4",        # Azul
    "Pública": "#2ca02c",        # Verde
    "Não Respondeu": "#ff00ea",  # Magenta
}


def normalizar_texto(valor):
    """Normaliza textos para evitar diferenças de acentuação e capitalização."""
    if pd.isna(valor):
        return valor

    texto = str(valor).strip().lower()

    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        c for c in texto
        if not unicodedata.combining(c)
    )

    return texto


def _detectar_coluna_escola(
    df: pd.DataFrame,
    coluna_preferencial: str | None = None
) -> str:

    candidatos = [
        coluna_preferencial,
        "TP_ESCOLA",
        "TIPO_ESCOLA",
        "TP_DEPENDENCIA_ADM_ESC",
    ]

    for col in candidatos:
        if col and col in df.columns:
            return col

    raise ValueError(
        "Nenhuma coluna de escola encontrada na base de EDA."
    )


def _preparar_coluna_escola(
    df: pd.DataFrame,
    coluna: str
) -> pd.Series:

    serie = df[coluna]

    # Decodificação de valores numéricos
    if pd.api.types.is_numeric_dtype(serie):

        serie_num = pd.to_numeric(
            serie,
            errors="coerce"
        ).round().astype("Int64")

        le_path = ENCODERS_DIR / "label_encoders.joblib"

        if le_path.exists():

            encoders = joblib.load(le_path)

            if isinstance(encoders, dict) and coluna in encoders:

                le = encoders[coluna]
                classes = list(getattr(le, "classes_", []))

                mapa_le = {
                    i: rotulo
                    for i, rotulo in enumerate(classes)
                }

                serie = serie_num.map(mapa_le)

        # Caso ainda sejam códigos numéricos, utiliza o mapa do INEP
        if pd.api.types.is_numeric_dtype(serie):

            serie_cod = pd.to_numeric(
                serie,
                errors="coerce"
            ).round().astype("Int64")

            serie = serie_cod.map(MAPA_ESCOLA_INEP)

    # Normalização das categorias textuais
    serie = serie.astype("string").str.strip()

    mapa_normalizado = {
        "privada": "Privada",
        "escola privada": "Privada",
        "publica": "Pública",
        "escola publica": "Pública",
        "nao respondeu": "Não Respondeu",
        "nao respondeu a questao": "Não Respondeu",
        "não respondeu": "Não Respondeu",
        "não respondeu a questão": "Não Respondeu",
    }

    resultado = serie.map(
        lambda x: mapa_normalizado.get(
            normalizar_texto(x),
            x
        ) if pd.notna(x) else pd.NA
    )

    return resultado.astype("string")


def plotar_media_nota_por_escola_anual(
    df_eda: pd.DataFrame | None = None,
    anos=range(2019, 2026),
    coluna_escola: str | None = None,
    ordem_categorias: list[str] | None = ORDEM_ESCOLA,
    salvar_em: Path | None = None,
):

    EDA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if df_eda is None:

        caminho_base = (
            DADOS_DIR / "base_eda_enem_2019_2025.csv"
        )

        if not caminho_base.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {caminho_base}"
            )

        df_eda = pd.read_csv(
            caminho_base,
            sep=";",
            encoding="utf-8",
            low_memory=False
        )

    col_escola = _detectar_coluna_escola(
        df_eda,
        coluna_preferencial=coluna_escola
    )

    colunas_necessarias = {
        "ANO_ENEM",
        col_escola,
        "Nota"
    }

    faltantes = colunas_necessarias - set(df_eda.columns)

    if faltantes:
        raise ValueError(
            f"Colunas ausentes na base de EDA: {sorted(faltantes)}"
        )

    df_plot = df_eda[
        ["ANO_ENEM", col_escola, "Nota"]
    ].copy()

    df_plot["TIPO_ESCOLA"] = _preparar_coluna_escola(
        df_plot,
        coluna=col_escola
    )

    df_plot["ANO_ENEM"] = pd.to_numeric(
        df_plot["ANO_ENEM"],
        errors="coerce"
    )

    df_plot["Nota"] = pd.to_numeric(
        df_plot["Nota"],
        errors="coerce"
    )

    anos_lista = sorted(list(anos))

    df_plot = df_plot[
        df_plot["ANO_ENEM"].isin(anos_lista)
        & df_plot["TIPO_ESCOLA"].notna()
        & df_plot["Nota"].notna()
    ]

    if df_plot.empty:
        print(
            "[AVISO] Nenhum dado válido encontrado "
            "para plotar média de nota por escola."
        )
        return None

    # Verifica categorias encontradas
    presentes = set(df_plot["TIPO_ESCOLA"].unique())

    if ordem_categorias is None:
        categorias = sorted(presentes)
    else:
        categorias = [
            c for c in ordem_categorias
            if c in presentes
        ]

        extras = [
            c for c in sorted(presentes)
            if c not in categorias
        ]

        categorias.extend(extras)

    print("\nCategorias encontradas:")
    for categoria in categorias:
        print(
            f"{categoria}: {CORES_ESCOLA.get(categoria, 'SEM COR DEFINIDA')}"
        )

    # Calcula médias
    tabela_media = (
        df_plot.groupby(
            ["ANO_ENEM", "TIPO_ESCOLA"]
        )["Nota"]
        .mean()
        .unstack("TIPO_ESCOLA")
        .reindex(
            index=anos_lista,
            columns=categorias
        )
    )

    tabela_media.round(2).to_csv(
        EDA_OUT_DIR / "media_nota_escola_2019_2025.csv",
        sep=";",
        encoding="utf-8"
    )

    # Geração do gráfico
    fig, ax = plt.subplots(figsize=(10, 6))

    for cat in categorias:

        if cat not in tabela_media.columns:
            continue

        serie = tabela_media[cat].dropna()

        # Obtém a cor fixa da categoria
        cor = CORES_ESCOLA.get(cat, "#808080")

        ax.plot(
            serie.index.astype(int),
            serie.values,
            marker="o",
            linewidth=2.2,
            color=cor,
            label=cat
        )

    ax.set_title(
        "Evolução da Média de Nota por Tipo de Escola (2019–2025)"
    )

    ax.set_xlabel("Ano do ENEM")
    ax.set_ylabel("Média da Nota")

    ax.set_xticks(anos_lista)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    ax.legend(
        title="Tipo de Escola",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.tight_layout()

    destino = salvar_em or (
        EDA_OUT_DIR /
        "evolucao_media_nota_escola_2019_2025.png"
    )

    plt.savefig(
        destino,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nGráfico salvo em: {destino}")

    return tabela_media
