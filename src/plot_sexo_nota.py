from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR = BASE_DIR / "encoders"
EDA_OUT_DIR = BASE_DIR / "outputs" / "eda"

MAPA_SEXO_INEP = {
    "M": "Masculino",
    "F": "Feminino",
}

ORDEM_SEXO = ["Feminino", "Masculino"]

CORES_SEXO = {
    "Feminino": "#e377c2",   # magenta/rosa
    "Masculino": "#1f77b4",  # azul
}


def _preparar_coluna_sexo(df: pd.DataFrame, coluna: str = "TP_SEXO") -> pd.Series:
    """
    Garante que TP_SEXO fique em rótulos textuais ('Feminino', 'Masculino'),
    mesmo se tiver sido codificada por LabelEncoder.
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

    serie_str = serie.astype("string").str.strip()
    return serie_str.replace(MAPA_SEXO_INEP)


def plotar_media_nota_por_sexo_anual(
    df_eda: pd.DataFrame | None = None,
    anos=range(2019, 2026),
    coluna_sexo: str = "TP_SEXO",
    ordem_categorias: list[str] | None = ORDEM_SEXO,
    salvar_em: Path | None = None,
):
    """
    Gera gráfico de linhas (2019–2025) da média da coluna 'Nota' por sexo,
    cada curva com uma cor diferente, e salva também a tabela resumo em CSV.
    """
    EDA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if df_eda is None:
        caminho_base = DADOS_DIR / "base_eda_enem_2019_2025.csv"
        if not caminho_base.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho_base}")
        df_eda = pd.read_csv(caminho_base, sep=";", encoding="utf-8", low_memory=False)

    colunas_necessarias = {"ANO_ENEM", coluna_sexo, "Nota"}
    faltantes = colunas_necessarias - set(df_eda.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes na base de EDA: {sorted(faltantes)}")

    df_plot = df_eda[["ANO_ENEM", coluna_sexo, "Nota"]].copy()
    df_plot["SEXO"] = _preparar_coluna_sexo(df_plot, coluna=coluna_sexo)
    df_plot["ANO_ENEM"] = pd.to_numeric(df_plot["ANO_ENEM"], errors="coerce")
    df_plot["Nota"] = pd.to_numeric(df_plot["Nota"], errors="coerce")

    anos_lista = sorted(list(anos))
    df_plot = df_plot[
        df_plot["ANO_ENEM"].isin(anos_lista)
        & df_plot["SEXO"].notna()
        & (df_plot["SEXO"] != "<NA>")
        & (df_plot["SEXO"] != "nan")
        & df_plot["Nota"].notna()
    ]

    if df_plot.empty:
        print("[AVISO] Nenhum dado válido encontrado para plotar média de nota por sexo.")
        return None

    presentes = set(df_plot["SEXO"].unique())
    if ordem_categorias is None:
        categorias = sorted(presentes)
    else:
        categorias = [c for c in ordem_categorias if c in presentes]
        extras = [c for c in sorted(presentes) if c not in categorias]
        categorias.extend(extras)

    tabela_media = (
        df_plot.groupby(["ANO_ENEM", "SEXO"])["Nota"]
        .mean()
        .unstack("SEXO")
        .reindex(index=anos_lista, columns=categorias)
    )

    tabela_media.round(2).to_csv(
        EDA_OUT_DIR / "media_nota_sexo_2019_2025.csv",
        sep=";",
        encoding="utf-8",
    )

    cmap = plt.get_cmap("tab10")
    cores = {
        cat: CORES_SEXO.get(cat, cmap(i % 10))
        for i, cat in enumerate(categorias)
    }

    fig, ax = plt.subplots(figsize=(10, 6))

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

    ax.set_title("Evolução da Média de Nota por Sexo (2019–2025)")
    ax.set_xlabel("Ano do ENEM")
    ax.set_ylabel("Média da Nota")
    ax.set_xticks(anos_lista)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Sexo", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    destino = salvar_em or (EDA_OUT_DIR / "evolucao_media_nota_sexo_2019_2025.png")
    plt.savefig(destino, dpi=300)
    plt.close(fig)

    print(f"Gráfico salvo em: {destino}")
    return tabela_media