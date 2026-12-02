
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR = BASE_DIR / "encoders"
EDA_OUT_DIR = BASE_DIR / "outputs" / "eda"

# Mapeamento padrão de respostas de itens do questionário socioeconômico do ENEM
# Ex.: Q024 = computador, Q025 = internet
MAPA_ITEM_ENEM = {
    "A": "Não",
    "B": "Sim (um)",
    "C": "Sim (dois)",
    "D": "Sim (três)",
    "E": "Sim (quatro ou mais)",
}

ORDEM_ACESSO = [
    "Não",
    "Sim (um)",
    "Sim (dois)",
    "Sim (três)",
    "Sim (quatro ou mais)",
    "Sim",
]

CORES_ACESSO = {
    "Não": "#d62728",                  # Vermelho
    "Sim (um)": "#1f77b4",             # Azul
    "Sim (dois)": "#2ca02c",            # Verde
    "Sim (três)": "#ff7f0e",            # Laranja
    "Sim (quatro ou mais)": "#9467bd", # Roxo
    "Sim": "#1f77b4",                  # Azul
}


def _detectar_coluna(
    df: pd.DataFrame,
    candidatos: list[str],
    rotulo_amigavel: str
) -> str:
    """Encontra a primeira coluna existente na base de EDA."""

    for col in candidatos:
        if col in df.columns:
            return col

    raise ValueError(
        f"Nenhuma coluna de {rotulo_amigavel} encontrada na base de EDA. "
        f"Candidatas testadas: {candidatos}"
    )


def _preparar_coluna_acesso(
    df: pd.DataFrame,
    coluna: str
) -> pd.Series:
    """
    Garante que os valores de acesso a computador/internet fiquem
    em rótulos legíveis, decodificando encoders salvos quando necessário.
    """

    serie = df[coluna]

    if pd.api.types.is_numeric_dtype(serie):

        serie_num = pd.to_numeric(
            serie,
            errors="coerce"
        ).round().astype("Int64")

        # Tenta decodificar pelos encoders salvos
        for nome_encoder in (
            "ordinal_encoder.joblib",
            "label_encoders.joblib"
        ):

            enc_path = ENCODERS_DIR / nome_encoder

            if not enc_path.exists():
                continue

            enc = joblib.load(enc_path)

            # OrdinalEncoder
            if nome_encoder == "ordinal_encoder.joblib":

                colunas_oe = list(
                    getattr(enc, "feature_names_in_", [])
                )

                if coluna in colunas_oe:

                    idx = colunas_oe.index(coluna)

                    mapa = {
                        i: cat
                        for i, cat in enumerate(
                            enc.categories_[idx]
                        )
                    }

                    serie = serie_num.map(mapa)
                    break

            # LabelEncoder
            elif isinstance(enc, dict) and coluna in enc:

                le = enc[coluna]

                mapa = {
                    i: rotulo
                    for i, rotulo in enumerate(
                        getattr(le, "classes_", [])
                    )
                }

                serie = serie_num.map(mapa)
                break

    # Converte para string e remove espaços
    serie_str = serie.astype("string").str.strip()

    # Converte letras A, B, C, D e E do questionário
    serie_str = serie_str.replace(MAPA_ITEM_ENEM)

    # Normaliza variações comuns de Sim/Não
    normalizacoes = {
        "nao": "Não",
        "não": "Não",
        "sim": "Sim",
        "possui": "Sim",
        "nao possui": "Não",
        "não possui": "Não",
        "true": "Sim",
        "false": "Não",
    }

    serie_str = serie_str.replace(normalizacoes)

    return serie_str


def plotar_media_nota_por_acesso_digital(
    df_eda: pd.DataFrame | None = None,
    anos=range(2019, 2026),
    tipo_recurso: str = "computador",
    coluna_recurso: str | None = None,
    ordem_categorias: list[str] | None = ORDEM_ACESSO,
    salvar_em: Path | None = None,
):
    """
    Gera gráfico de linhas (2019–2025) da média da Nota por acesso
    a computador ou internet, cada curva com sua cor,
    e salva a tabela resumo em CSV.
    """

    if tipo_recurso not in {"computador", "internet"}:
        raise ValueError(
            "tipo_recurso deve ser 'computador' ou 'internet'."
        )

    EDA_OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Carrega a base caso não seja fornecida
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

    # Identifica a coluna do recurso
    if coluna_recurso:

        candidatos = [coluna_recurso]

    elif tipo_recurso == "computador":

        candidatos = [
            "Q024",
            "COMPUTADOR",
            "ACESSO_COMPUTADOR",
            "TEM_COMPUTADOR"
        ]

    else:

        candidatos = [
            "Q025",
            "INTERNET",
            "ACESSO_INTERNET",
            "TEM_INTERNET"
        ]

    col_alvo = _detectar_coluna(
        df_eda,
        candidatos=candidatos,
        rotulo_amigavel=tipo_recurso
    )

    # Verifica colunas necessárias
    colunas_necessarias = {
        "ANO_ENEM",
        col_alvo,
        "Nota"
    }

    faltantes = colunas_necessarias - set(df_eda.columns)

    if faltantes:
        raise ValueError(
            f"Colunas ausentes na base de EDA: {sorted(faltantes)}"
        )

    # Prepara os dados
    df_plot = df_eda[
        ["ANO_ENEM", col_alvo, "Nota"]
    ].copy()

    df_plot["ACESSO"] = _preparar_coluna_acesso(
        df_plot,
        coluna=col_alvo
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

    # Filtra os dados válidos
    df_plot = df_plot[
        df_plot["ANO_ENEM"].isin(anos_lista)
        & df_plot["ACESSO"].notna()
        & (df_plot["ACESSO"] != "<NA>")
        & (df_plot["ACESSO"] != "nan")
        & df_plot["Nota"].notna()
    ]

    if df_plot.empty:

        print(
            f"[AVISO] Nenhum dado válido encontrado "
            f"para plotar média de nota por {tipo_recurso}."
        )

        return None

    # Identifica categorias presentes
    presentes = set(
        df_plot["ACESSO"].unique()
    )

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

    # Calcula a média das notas
    tabela_media = (
        df_plot.groupby(
            ["ANO_ENEM", "ACESSO"]
        )["Nota"]
        .mean()
        .unstack("ACESSO")
        .reindex(
            index=anos_lista,
            columns=categorias
        )
    )

    nome_recurso = (
        "Computador"
        if tipo_recurso == "computador"
        else "Internet"
    )

    # Exporta tabela CSV
    tabela_media.round(2).to_csv(
        EDA_OUT_DIR /
        f"media_nota_{tipo_recurso}_2019_2025.csv",
        sep=";",
        encoding="utf-8"
    )

    # Define cores fixas para cada categoria
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for cat in categorias:

        if cat not in tabela_media.columns:
            continue

        serie = tabela_media[cat].dropna()

        cor = CORES_ACESSO.get(
            cat,
            "#808080"
        )

        ax.plot(
            serie.index.astype(int),
            serie.values,
            marker="o",
            linewidth=2.2,
            color=cor,
            label=cat,
        )

    # Configurações visuais
    ax.set_title(
        f"Evolução da Média de Nota por Acesso a {nome_recurso} (2019–2025)"
    )

    ax.set_xlabel("Ano do ENEM")
    ax.set_ylabel("Média da Nota")

    ax.set_xticks(anos_lista)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    # Legenda corrigida: removido parse_math
    legenda = ax.legend(
        title=f"Acesso a {nome_recurso}",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    # Desativa interpretação matemática nos textos da legenda
    for texto in legenda.get_texts():
        texto.set_parse_math(False)

    # Ajusta layout
    plt.tight_layout()

    # Salva gráfico
    destino = salvar_em or (
        EDA_OUT_DIR /
        f"evolucao_media_nota_{tipo_recurso}_2019_2025.png"
    )

    plt.savefig(
        destino,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Gráfico salvo em: {destino}")

    return tabela_media
