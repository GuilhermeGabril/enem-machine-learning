from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR = BASE_DIR / "encoders"
EDA_OUT_DIR = BASE_DIR / "outputs" / "eda"

ORDEM_RENDA = ["E", "D", "C", "B", "A"]

DESCRICAO_RENDA = {
    "E": r"Sem renda até R\$ 2.090,00",
    "D": r"De R\$ 2.090,01 a R\$ 4.180,00",
    "C": r"De R\$ 4.180,01 a R\$ 10.450,00",
    "B": r"De R\$ 10.450,01 a R\$ 20.900,00",
    "A": r"Acima de R\$ 20.900,00",
}

CORES_RENDA = {
    "E": "#d62728",  # vermelho
    "D": "#ff7f0e",  # laranja
    "C": "#2ca02c",  # verde
    "B": "#1f77b4",  # azul
    "A": "#9467bd",  # roxo
}


def _preparar_coluna_renda(df: pd.DataFrame) -> pd.Series:
    """Garante que Q006 esteja em rótulos ('E', 'D', 'C', 'B', 'A') mesmo se veio codificada."""
    renda = df["Q006"]

    if pd.api.types.is_numeric_dtype(renda):
        oe_path = ENCODERS_DIR / "ordinal_encoder.joblib"
        if oe_path.exists():
            oe = joblib.load(oe_path)
            colunas_oe = list(getattr(oe, "feature_names_in_", []))
            if "Q006" in colunas_oe:
                idx = colunas_oe.index("Q006")
                categorias = oe.categories_[idx]
                mapa = {i: cat for i, cat in enumerate(categorias)}
                renda_num = pd.to_numeric(renda, errors="coerce").round().astype("Int64")
                renda = renda_num.map(mapa)

    return renda.astype("string").str.strip()


def plotar_media_nota_por_renda_anual(
    df_eda: pd.DataFrame | None = None,
    anos=range(2019, 2026),
    salvar_em: Path | None = None,
):
    """
    Gera gráfico de linhas (2019–2025) da média da coluna 'Nota' por faixa de renda
    ['E', 'D', 'C', 'B', 'A'], exibindo a faixa salarial na legenda e cada curva
    com sua cor.
    """
    EDA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if df_eda is None:
        caminho_base = DADOS_DIR / "base_eda_enem_2019_2025.csv"
        if not caminho_base.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho_base}")
        df_eda = pd.read_csv(caminho_base, sep=";", encoding="utf-8", low_memory=False)

    colunas_necessarias = {"ANO_ENEM", "Q006", "Nota"}
    faltantes = colunas_necessarias - set(df_eda.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes na base de EDA: {sorted(faltantes)}")

    df_plot = df_eda[["ANO_ENEM", "Q006", "Nota"]].copy()
    df_plot["RENDA_FAIXA"] = _preparar_coluna_renda(df_plot)
    df_plot["ANO_ENEM"] = pd.to_numeric(df_plot["ANO_ENEM"], errors="coerce")
    df_plot["Nota"] = pd.to_numeric(df_plot["Nota"], errors="coerce")

    anos_lista = sorted(list(anos))
    df_plot = df_plot[
        df_plot["ANO_ENEM"].isin(anos_lista)
        & df_plot["RENDA_FAIXA"].isin(ORDEM_RENDA)
        & df_plot["Nota"].notna()
    ]

    if df_plot.empty:
        print("[AVISO] Nenhum dado válido encontrado para plotar média de nota por renda.")
        return None

    tabela_media = (
        df_plot.groupby(["ANO_ENEM", "RENDA_FAIXA"])["Nota"]
        .mean()
        .unstack("RENDA_FAIXA")
        .reindex(index=anos_lista, columns=ORDEM_RENDA)
    )

    tabela_exportacao = tabela_media.rename(columns=DESCRICAO_RENDA).round(2)
    tabela_exportacao.to_csv(
        EDA_OUT_DIR / "media_nota_renda_2019_2025.csv",
        sep=";",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    for faixa in ORDEM_RENDA:
        if faixa in tabela_media.columns:
            serie = tabela_media[faixa].dropna()
            rotulo_legenda = f"{faixa} — {DESCRICAO_RENDA[faixa]}"
            ax.plot(
                serie.index.astype(int),
                serie.values,
                marker="o",
                linewidth=2.2,
                color=CORES_RENDA[faixa],
                label=rotulo_legenda,
            )

    ax.set_title("Evolução da Média de Nota por Faixa de Renda (2019–2025)")
    ax.set_xlabel("Ano do ENEM")
    ax.set_ylabel("Média da Nota")
    ax.set_xticks(anos_lista)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Faixa de Renda Familiar", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    destino = salvar_em or (EDA_OUT_DIR / "evolucao_media_nota_por_renda_2019_2025.png")
    plt.savefig(destino, dpi=300)
    plt.close(fig)

    print(f"Gráfico salvo em: {destino}")
    return tabela_exportacao