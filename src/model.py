import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"

def carregar_dados_processados():
    """
    Carrega diretamente os datasets consolidados (X e y) já pré-processados.
    """
    caminho_X = DADOS_DIR / "X_enem_2019_2025.csv"
    caminho_y = DADOS_DIR / "y_enem_2019_2025.csv"

    if not caminho_X.exists() or not caminho_y.exists():
        raise FileNotFoundError(
            "Os arquivos consolidados não foram encontrados. Rode o pré-processamento primeiro."
        )

    print("Carregando base consolidada (2019-2025) já processada...")
    X = pd.read_csv(caminho_X, sep=';', encoding='utf-8')
    y = pd.read_csv(caminho_y, sep=';', encoding='utf-8')['Classe']
    
    print(f"Base carregada! X: {X.shape} | y: {y.shape}")
    return X, y

def treinar_modelos(X, y):
    """
    Aqui entrarão o train_test_split e os algoritmos de Machine Learning.
    """
    print("Pronto para dividir treino/teste e treinar os modelos!")