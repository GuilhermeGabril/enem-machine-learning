from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"
DRIFT_OUT_DIR = BASE_DIR / "outputs" / "drift"

VARIAVEIS_E1 = [
    "Q006",
    "TP_COR_RACA",
    "TP_SEXO",
    "TP_FAIXA_ETARIA",
    "Q001",
    "Q002",
    "Q024",
    "Q025",
]


def _distribuicao_probabilidade(s1: pd.Series, s2: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    Alinha o suporte categórico de duas séries (incluindo 'NA' para ausentes)
    e retorna dois vetores de probabilidade somando 1.0.
    """
    c1 = s1.fillna("NA").astype(str).str.strip().value_counts(normalize=False)
    c2 = s2.fillna("NA").astype(str).str.strip().value_counts(normalize=False)

    categorias = sorted(set(c1.index).union(set(c2.index)))
    v1 = np.array([c1.get(cat, 0) for cat in categorias], dtype=np.float64)
    v2 = np.array([c2.get(cat, 0) for cat in categorias], dtype=np.float64)

    soma1 = v1.sum()
    soma2 = v2.sum()
    if soma1 == 0 or soma2 == 0:
        raise ValueError("Uma das distribuições está vazia após filtragem.")

    p = v1 / soma1
    q = v2 / soma2
    return p, q


def calcular_jsd_divergencia(s1: pd.Series, s2: pd.Series) -> float:
    """
    Calcula a Divergência de Jensen-Shannon (JSD) na base 2:
    JSD(P || Q) = jensenshannon(P, Q, base=2) ** 2, no intervalo [0, 1].
    """
    p, q = _distribuicao_probabilidade(s1, s2)
    dist = float(jensenshannon(p, q, base=2))
    if np.isnan(dist):
        return 0.0
    jsd = dist ** 2
    return float(np.clip(jsd, 0.0, 1.0))


def testar_e1_covariate_drift(
    caminho_base: Path | None = None,
    anos=range(2020, 2026),
    variaveis: list[str] | None = None,
):
    """
    Testa e executa o Experimento E1 (Covariate Drift, 2020–2025) sobre a base
    socioeconômica consolidada, gerando tabelas de JSD consecutivo e vs. 2020.
    """
    DRIFT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    caminho = caminho_base or (DADOS_DIR / "base_socioeconomica_drift_2020_2025.csv")

    print("=" * 80)
    print("TESTE E EXECUÇÃO — E1: COVARIATE DRIFT (2020–2025)")
    print("=" * 80)

    if not caminho.exists():
        print(f"[FALHA] Base não encontrada em: {caminho}")
        print("Rode primeiro o pré-processamento para gerar base_socioeconomica_drift_2020_2025.csv.")
        return None

    df = pd.read_csv(caminho, sep=";", encoding="utf-8", low_memory=False)
    print(f"[OK] Base carregada: {df.shape[0]:,} linhas x {df.shape[1]} colunas")

    if "ANO_ENEM" not in df.columns:
        print("[FALHA] Coluna 'ANO_ENEM' ausente na base.")
        return None

    df["ANO_ENEM"] = pd.to_numeric(df["ANO_ENEM"], errors="coerce").astype("Int64")
    anos_esperados = sorted(list(anos))
    anos_presentes = sorted(df["ANO_ENEM"].dropna().unique().astype(int).tolist())
    anos_faltantes = [a for a in anos_esperados if a not in anos_presentes]

    print(f"[INFO] Anos esperados: {anos_esperados}")
    print(f"[INFO] Anos presentes: {anos_presentes}")
    if anos_faltantes:
        print(f"[AVISO] Anos ausentes na base: {anos_faltantes}")

    cols_alvo = variaveis or VARIAVEIS_E1
    cols_presentes = [c for c in cols_alvo if c in df.columns]
    cols_ausentes = [c for c in cols_alvo if c not in df.columns]

    print(f"[INFO] Variáveis E1 presentes ({len(cols_presentes)}): {cols_presentes}")
    if cols_ausentes:
        print(f"[AVISO] Variáveis E1 ausentes: {cols_ausentes}")

    if len(anos_presentes) < 2 or not cols_presentes:
        print("[FALHA] Dados insuficientes para calcular drift temporal.")
        return None

    # Separa por ano uma única vez para evitar repetição de filtros
    dfs_por_ano = {
        ano: df.loc[df["ANO_ENEM"] == ano, cols_presentes]
        for ano in anos_presentes
    }

    # 1. Drift ano a ano (t-1 -> t)
    registros_consecutivos = []
    for idx in range(1, len(anos_presentes)):
        ano_ant = anos_presentes[idx - 1]
        ano_atual = anos_presentes[idx]
        for col in cols_presentes:
            jsd = calcular_jsd_divergencia(dfs_por_ano[ano_ant][col], dfs_por_ano[ano_atual][col])
            registros_consecutivos.append({
                "variavel": col,
                "periodo": f"{ano_ant}->{ano_atual}",
                "ano_referencia": ano_ant,
                "ano_comparado": ano_atual,
                "jsd": round(jsd, 6),
            })

    df_consec = pd.DataFrame(registros_consecutivos)
    csv_consec = DRIFT_OUT_DIR / "e1_jsd_consecutivo_2020_2025.csv"
    df_consec.to_csv(csv_consec, sep=";", index=False, encoding="utf-8")

    # 2. Drift em relação ao ano base (2020 -> ano)
    ano_base = anos_presentes[0]
    registros_base = []
    for ano in anos_presentes[1:]:
        for col in cols_presentes:
            jsd = calcular_jsd_divergencia(dfs_por_ano[ano_base][col], dfs_por_ano[ano][col])
            registros_base.append({
                "variavel": col,
                "periodo": f"{ano_base}->{ano}",
                "ano_base": ano_base,
                "ano_comparado": ano,
                "jsd": round(jsd, 6),
            })

    df_base = pd.DataFrame(registros_base)
    csv_base = DRIFT_OUT_DIR / f"e1_jsd_vs_{ano_base}_2020_2025.csv"
    df_base.to_csv(csv_base, sep=";", index=False, encoding="utf-8")

    # Ranking de variáveis por JSD médio consecutivo
    ranking = (
        df_consec.groupby("variavel")["jsd"]
        .agg(["mean", "max", "min"])
        .sort_values("mean", ascending=False)
        .round(6)
    )
    csv_rank = DRIFT_OUT_DIR / "e1_ranking_variaveis_jsd.csv"
    ranking.to_csv(csv_rank, sep=";", encoding="utf-8")

    print("\n--- RANKING DE VARIÁVEIS POR JSD MÉDIO (ANO A ANO) ---")
    print(ranking)

    # Heatmap simples do JSD consecutivo
    pivot_consec = df_consec.pivot(index="variavel", columns="periodo", values="jsd").loc[ranking.index]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(pivot_consec.values, aspect="auto", cmap="YlOrRd", vmin=0)
    ax.set_xticks(np.arange(len(pivot_consec.columns)))
    ax.set_xticklabels(pivot_consec.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot_consec.index)))
    ax.set_yticklabels(pivot_consec.index)
    ax.set_title("E1 — Divergência de Jensen-Shannon (JSD) Ano a Ano (2020–2025)")

    for i in range(pivot_consec.shape[0]):
        for j in range(pivot_consec.shape[1]):
            val = pivot_consec.values[i, j]
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color="black", fontsize=8.5)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("JSD (base 2, [0, 1])")
    plt.tight_layout()

    png_path = DRIFT_OUT_DIR / "e1_heatmap_jsd_consecutivo_2020_2025.png"
    plt.savefig(png_path, dpi=300)
    plt.close(fig)

    print(f"\n[OK] Arquivos salvos em {DRIFT_OUT_DIR}:")
    print(f"  - {csv_consec.name}")
    print(f"  - {csv_base.name}")
    print(f"  - {csv_rank.name}")
    print(f"  - {png_path.name}")

    return {
        "consecutivo": df_consec,
        "vs_base": df_base,
        "ranking": ranking,
    }


if __name__ == "__main__":
    testar_e1_covariate_drift()
