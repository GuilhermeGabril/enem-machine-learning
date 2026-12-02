from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR = BASE_DIR / "encoders"
EDA_OUT_DIR = BASE_DIR / "outputs" / "eda"


def _decodificar_coluna_ordinal(df: pd.DataFrame, coluna: str) -> pd.Series:
    """Decodifica uma coluna numérica usando o OrdinalEncoder salvo, mantendo <NA> se houver."""
    serie = df[coluna]

    if pd.api.types.is_numeric_dtype(serie):
        oe_path = ENCODERS_DIR / "ordinal_encoder.joblib"
        if oe_path.exists():
            oe = joblib.load(oe_path)
            colunas_oe = list(getattr(oe, "feature_names_in_", []))
            if coluna in colunas_oe:
                idx = colunas_oe.index(coluna)
                categorias = oe.categories_[idx]
                mapa = {i: cat for i, cat in enumerate(categorias)}
                serie_num = pd.to_numeric(serie, errors="coerce").round().astype("Int64")
                serie = serie_num.map(mapa)

    return serie.astype("string").str.strip()


def plotar_media_nota_por_escolaridade_pais(
    df_eda: pd.DataFrame | None = None,
    anos=range(2019, 2026),
    coluna_parente: str = "Q001",
    ordem_categorias: list[str] | None = None,
    salvar_em: Path | None = None,
):
    """
    Gera gráfico de linhas (2019–2025) da média da 'Nota' por escolaridade dos pais
    (Q001 = Pai / Responsável 1, Q002 = Mãe / Responsável 2), cada curva com sua cor.
    """
    if coluna_parente not in {"Q001", "Q002"}:
        raise ValueError("coluna_parente deve ser 'Q001' ou 'Q002'.")

    EDA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if df_eda is None:
        caminho_base = DADOS_DIR / "base_eda_enem_2019_2025.csv"
        if not caminho_base.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho_base}")
        df_eda = pd.read_csv(caminho_base, sep=";", encoding="utf-8", low_memory=False)

    colunas_necessarias = {"ANO_ENEM", coluna_parente, "Nota"}
    faltantes = colunas_necessarias - set(df_eda.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes na base de EDA: {sorted(faltantes)}")

    df_plot = df_eda[["ANO_ENEM", coluna_parente, "Nota"]].copy()
    df_plot["ESCOLARIDADE"] = _decodificar_coluna_ordinal(df_plot, coluna_parente)
    df_plot["ANO_ENEM"] = pd.to_numeric(df_plot["ANO_ENEM"], errors="coerce")
    df_plot["Nota"] = pd.to_numeric(df_plot["Nota"], errors="coerce")

    anos_lista = sorted(list(anos))
    df_plot = df_plot[
        df_plot["ANO_ENEM"].isin(anos_lista)
        & df_plot["ESCOLARIDADE"].notna()
        & (df_plot["ESCOLARIDADE"] != "<NA>")
        & (df_plot["ESCOLARIDADE"] != "nan")
        & df_plot["Nota"].notna()
    ]

    if df_plot.empty:
        print(f"[AVISO] Nenhum dado válido encontrado para {coluna_parente}.")
        return None

    if ordem_categorias is None:
        categorias = sorted(df_plot["ESCOLARIDADE"].unique().tolist())
    else:
        presentes = set(df_plot["ESCOLARIDADE"].unique())
        categorias = [c for c in ordem_categorias if c in presentes]
        extras = [c for c in sorted(presentes) if c not in categorias]
        categorias.extend(extras)

    tabela_media = (
        df_plot.groupby(["ANO_ENEM", "ESCOLARIDADE"])["Nota"]
        .mean()
        .unstack("ESCOLARIDADE")
        .reindex(index=anos_lista, columns=categorias)
    )

    rotulo_parente = "Q001 (Pai / Resp. 1)" if coluna_parente == "Q001" else "Q002 (Mãe / Resp. 2)"
    sufixo = "q001" if coluna_parente == "Q001" else "q002"

    tabela_media.round(2).to_csv(
        EDA_OUT_DIR / f"media_nota_escolaridade_{sufixo}_2019_2025.csv",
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

    ax.set_title(f"Evolução da Média de Nota por Escolaridade - {rotulo_parente} (2019–2025)")
    ax.set_xlabel("Ano do ENEM")
    ax.set_ylabel("Média da Nota")
    ax.set_xticks(anos_lista)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Escolaridade", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    destino = salvar_em or (EDA_OUT_DIR / f"evolucao_media_nota_escolaridade_{sufixo}_2019_2025.png")
    plt.savefig(destino, dpi=300)
    plt.close(fig)

    print(f"Gráfico salvo em: {destino}")
    return tabela_media