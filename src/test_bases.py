from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"

ARQUIVOS = [
    "MICRODADOS_ENEM_2023.csv",
    "RESULTADOS_ENEM_2024.csv",
    "PARTICIPANTES_2024.csv",
]


def _ler_amostra_csv(caminho: Path, n_linhas: int = 5) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(caminho, sep=";", encoding=enc, nrows=n_linhas, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(caminho, sep=";", encoding="latin-1", nrows=n_linhas, low_memory=False)


def inspecionar_arquivos(arquivos: list[str] = ARQUIVOS):
    for nome_arquivo in arquivos:
        caminho = DADOS_DIR / nome_arquivo
        print("\n" + "=" * 80)
        print(f"ARQUIVO: {nome_arquivo}")
        print("=" * 80)

        if not caminho.exists():
            print(f"[AVISO] Arquivo não encontrado em: {caminho}")
            continue

        df = _ler_amostra_csv(caminho, n_linhas=5)
        features = list(df.columns)

        print(f"Total de features (colunas): {len(features)}")
        print("Lista de features:")
        print(features)

        print("\nExemplo de dado (1ª linha da amostra):")
        if not df.empty:
            exemplo = df.iloc[0].to_dict()
            for chave, valor in exemplo.items():
                print(f"  - {chave}: {valor}")
        else:
            print("  [AVISO] DataFrame vazio.")


if __name__ == "__main__":
    inspecionar_arquivos()