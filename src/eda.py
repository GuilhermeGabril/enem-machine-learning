from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR = BASE_DIR / "encoders"
EDA_OUT_DIR = BASE_DIR / "outputs" / "eda"

ORDEM_RENDA = ["E", "D", "C", "B", "A"]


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
    anos=range(2019, 2025),
    salvar_em: Path | None = None,
):
    """
    Gera gráfico de linhas (2019–2025) da média da coluna 'Nota' por faixa de renda
    ['E', 'D', 'C', 'B', 'A'], cada curva com uma cor diferente.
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

    df_plot = df_eda.copy()
    df_plot["RENDA_FAIXA"] = _preparar_coluna_renda(df_plot)
    df_plot["ANO_ENEM"] = pd.to_numeric(df_plot["ANO_ENEM"], errors="coerce")
    df_plot["Nota"] = pd.to_numeric(df_plot["Nota"], errors="coerce")

    anos_lista = list(anos)
    df_plot = df_plot[
        df_plot["ANO_ENEM"].isin(anos_lista)
        & df_plot["RENDA_FAIXA"].isin(ORDEM_RENDA)
        & df_plot["Nota"].notna()
    ]

    if df_plot.empty:
        print("[AVISO] Nenhum dado válido encontrado para plotar média de nota por renda.")
        return None

    # Tabela: linhas = ANO_ENEM, colunas = faixas de renda na ordem ['E', 'D', 'C', 'B', 'A']
    tabela_media = (
        df_plot.groupby(["ANO_ENEM", "RENDA_FAIXA"])["Nota"]
        .mean()
        .unstack("RENDA_FAIXA")
        .reindex(index=sorted(anos_lista), columns=ORDEM_RENDA)
    )

    # Salva também a tabela numérica para apoio às análises/tabelas do TCC
    tabela_media.round(2).to_csv(
        EDA_OUT_DIR / "media_nota_renda_2019_2025.csv",
        sep=";",
        encoding="utf-8",
    )

    # Paleta explícita com uma cor distinta para cada faixa de renda
    cores_renda = {
        "E": "#d62728",  # vermelho
        "D": "#ff7f0e",  # laranja
        "C": "#2ca02c",  # verde
        "B": "#1f77b4",  # azul
        "A": "#9467bd",  # roxo
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    for faixa in ORDEM_RENDA:
        if faixa in tabela_media.columns:
            serie = tabela_media[faixa].dropna()
            ax.plot(
                serie.index.astype(int),
                serie.values,
                marker="o",
                linewidth=2.2,
                color=cores_renda[faixa],
                label=f"Renda {faixa}",
            )

    ax.set_title("Evolução da Média de Nota por Faixa de Renda (2019–2025)")
    ax.set_xlabel("Ano do ENEM")
    ax.set_ylabel("Média da Nota")
    ax.set_xticks(sorted(anos_lista))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Faixa de Renda", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    destino = salvar_em or (EDA_OUT_DIR / "evolucao_media_nota_por_renda_2019_2025.png")
    plt.savefig(destino, dpi=300)
    plt.close(fig)

    print(f"Gráfico salvo em: {destino}")
    return tabela_media