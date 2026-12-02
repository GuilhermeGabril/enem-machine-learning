from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR = BASE_DIR / "encoders"
EDA_OUT_DIR = BASE_DIR / "outputs" / "eda"

# Mapeamento oficial de TP_COR_RACA no ENEM caso não venha já em texto legível
MAPA_RACA_COR_INEP = {
    0: "Não declarado",
    1: "Branca",
    2: "Preta",
    3: "Parda",
    4: "Amarela",
    5: "Indígena",
    6: "Não dispõe da informação",
}

ORDEM_RACA_COR = [
    "Branca",
    "Parda",
    "Preta",
    "Amarela",
    "Indígena",
    "Não declarado",
]


def _preparar_coluna_raca_cor(df: pd.DataFrame, coluna: str = "TP_COR_RACA") -> pd.Series:
    """
    Garante que TP_COR_RACA fique em rótulos textuais legíveis, mesmo se tiver sido
    codificada por LabelEncoder ou salva como código numérico do INEP.
    """
    serie = df[coluna]

    if pd.api.types.is_numeric_dtype(serie):
        serie_num = pd.to_numeric(serie, errors="coerce").round().astype("Int64")
        le_path = ENCODERS_DIR / "label_encoders.joblib"

        if le_path.exists():
            encoders = joblib.load(le_path)
            if isinstance(encoders, dict) and coluna in encoders:
                le = encoders[coluna]
                classes = list(getattr(le, "classes_", []))
                mapa_le = {i: rotulo for i, rotulo in enumerate(classes)}
                serie = serie_num.map(mapa_le)

                # Se o LabelEncoder recebeu códigos numéricos ('0', '1', ...), traduz para o nome do INEP
                serie_str = serie.astype("string").str.strip()
                if serie_str.dropna().isin([str(k) for k in MAPA_RACA_COR_INEP]).all():
                    cods = pd.to_numeric(serie_str, errors="coerce").round().astype("Int64")
                    return cods.map(MAPA_RACA_COR_INEP).astype("string").str.strip()

                return serie_str

        return serie_num.map(MAPA_RACA_COR_INEP).astype("string").str.strip()

    serie_str = serie.astype("string").str.strip()
    if serie_str.dropna().isin([str(k) for k in MAPA_RACA_COR_INEP]).all():
        cods = pd.to_numeric(serie_str, errors="coerce").round().astype("Int64")
        return cods.map(MAPA_RACA_COR_INEP).astype("string").str.strip()

    return serie_str


def plotar_media_nota_por_raca_cor_anual(
    df_eda: pd.DataFrame | None = None,
    anos=range(2019, 2026),
    coluna_raca: str = "TP_COR_RACA",
    ordem_categorias: list[str] | None = ORDEM_RACA_COR,
    salvar_em: Path | None = None,
):
    """
    Gera gráfico de linhas (2019–2025) da média da coluna 'Nota' por raça/cor,
    cada curva com uma cor diferente, e salva também a tabela resumo em CSV.
    """
    EDA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if df_eda is None:
        caminho_base = DADOS_DIR / "base_eda_enem_2019_2025.csv"
        if not caminho_base.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho_base}")
        df_eda = pd.read_csv(caminho_base, sep=";", encoding="utf-8", low_memory=False)

    colunas_necessarias = {"ANO_ENEM", coluna_raca, "Nota"}
    faltantes = colunas_necessarias - set(df_eda.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes na base de EDA: {sorted(faltantes)}")

    df_plot = df_eda[["ANO_ENEM", coluna_raca, "Nota"]].copy()
    df_plot["RACA_COR"] = _preparar_coluna_raca_cor(df_plot, coluna=coluna_raca)
    df_plot["ANO_ENEM"] = pd.to_numeric(df_plot["ANO_ENEM"], errors="coerce")
    df_plot["Nota"] = pd.to_numeric(df_plot["Nota"], errors="coerce")

    anos_lista = sorted(list(anos))
    df_plot = df_plot[
        df_plot["ANO_ENEM"].isin(anos_lista)
        & df_plot["RACA_COR"].notna()
        & (df_plot["RACA_COR"] != "<NA>")
        & (df_plot["RACA_COR"] != "nan")
        & df_plot["Nota"].notna()
    ]

    if df_plot.empty:
        print("[AVISO] Nenhum dado válido encontrado para plotar média de nota por raça/cor.")
        return None

    presentes = set(df_plot["RACA_COR"].unique())
    if ordem_categorias is None:
        categorias = sorted(presentes)
    else:
        categorias = [c for c in ordem_categorias if c in presentes]
        extras = [c for c in sorted(presentes) if c not in categorias]
        categorias.extend(extras)

    tabela_media = (
        df_plot.groupby(["ANO_ENEM", "RACA_COR"])["Nota"]
        .mean()
        .unstack("RACA_COR")
        .reindex(index=anos_lista, columns=categorias)
    )

    tabela_media.round(2).to_csv(
        EDA_OUT_DIR / "media_nota_raca_cor_2019_2025.csv",
        sep=";",
        encoding="utf-8",
    )

    cmap = plt.get_cmap("tab10")
    cores = {cat: cmap(i % 10) for i, cat in enumerate(categorias)}

    fig, ax = plt.subplots(figsize=(11, 6))

    for cat in categorias:
        if cat in tabela_media.columns:
            serie = tabela_media[cat].dropna()
            ax.plot(
                serie.index.astype(int),
                serie.values,
                marker="o",
                linewidth=2.2,
                color=cores[cat],
                label=cat,
            )

    ax.set_title("Evolução da Média de Nota por Raça/Cor (2019–2025)")
    ax.set_xlabel("Ano do ENEM")
    ax.set_ylabel("Média da Nota")
    ax.set_xticks(anos_lista)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Raça/Cor", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    destino = salvar_em or (EDA_OUT_DIR / "evolucao_media_nota_raca_cor_2019_2025.png")
    plt.savefig(destino, dpi=300)
    plt.close(fig)

    print(f"Gráfico salvo em: {destino}")
    return tabela_media