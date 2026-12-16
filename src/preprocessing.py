import gc
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
ENCODERS_DIR = BASE_DIR / "encoders"
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR.mkdir(parents=True, exist_ok=True)

MAPA_TP_ESCOLA = {
    1: "Não respondeu",
    2: "Pública",
    3: "Privada",
}

MAPA_TP_COR_RACA = {
    0: "Não declarado",
    1: "Branca",
    2: "Preta",
    3: "Parda",
    4: "Amarela",
    5: "Indígena",
    6: "Não dispõe da informação",
}

MAPA_TP_FAIXA_ETARIA = {
    1: "Menor de 17 anos",
    2: "17 anos",
    3: "18 anos",
    4: "19 anos",
    5: "20 anos",
    6: "21 anos",
    7: "22 anos",
    8: "23 anos",
    9: "24 anos",
    10: "25 anos",
    11: "Entre 26 e 30 anos",
    12: "Entre 31 e 35 anos",
    13: "Entre 36 e 40 anos",
    14: "Entre 41 e 45 anos",
    15: "Entre 46 e 50 anos",
    16: "Entre 51 e 55 anos",
    17: "Entre 56 e 60 anos",
    18: "Entre 61 e 65 anos",
    19: "Entre 66 e 70 anos",
    20: "Maior de 70 anos",
}

COLUNAS_SOCIOECONOMICAS_DRIFT = [
    "ANO_ENEM",
    "Q006",
    "TP_COR_RACA",
    "TP_SEXO",
    "TP_FAIXA_ETARIA",
    "Q001",
    "Q002",
    "Q024",
    "Q025",
    "TP_ESCOLA",
]

COLUNAS_NOTAS = [
    "NU_NOTA_CN",
    "NU_NOTA_CH",
    "NU_NOTA_LC",
    "NU_NOTA_MT",
]


def _ler_csv_inep(caminho: Path) -> pd.DataFrame:
    """Lê arquivos CSV do INEP com fallback seguro de encoding."""
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    for enc in ("latin-1", "utf-8", "cp1252"):
        try:
            return pd.read_csv(caminho, sep=";", encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(caminho, sep=";", encoding="latin-1", low_memory=False)


def carregar_dados_completos(ano: int = 2020) -> pd.DataFrame:
    """
    Carrega MICRODADOS_ENEM_{ano}.csv para anos com base única (2020–2023)
    e remove colunas irrelevantes para modelagem/análise.
    """
    data_path = DADOS_DIR / f"MICRODADOS_ENEM_{ano}.csv"
    print(f"Lendo o arquivo em: {data_path}")
    df = _ler_csv_inep(data_path)
    print("Dados carregados com sucesso!")

    labels_to_remove = [
        "NU_ANO", "CO_MUNICIPIO_ESC", "NO_MUNICIPIO_ESC", "CO_UF_ESC",
        "CO_MUNICIPIO_PROVA", "NO_MUNICIPIO_PROVA", "CO_UF_PROVA",
        "TP_PRESENCA_CN", "TP_PRESENCA_CH", "TP_PRESENCA_LC", "TP_PRESENCA_MT",
        "CO_PROVA_CN", "CO_PROVA_CH", "CO_PROVA_LC", "CO_PROVA_MT",
        "TX_RESPOSTAS_CN", "TX_RESPOSTAS_CH", "TX_RESPOSTAS_LC", "TX_RESPOSTAS_MT",
        "TX_GABARITO_CN", "TX_GABARITO_CL", "TX_GABARITO_LC", "TX_GABARITO_MT",
        "NU_NOTA_COMP1", "NU_NOTA_COMP2", "NU_NOTA_COMP3", "NU_NOTA_COMP4", "NU_NOTA_COMP5",
    ]
    return df.drop(columns=labels_to_remove, errors="ignore")


def carregar_participantes_ano(ano: int) -> pd.DataFrame:
    """Carrega PARTICIPANTES_{ano}.csv para 2024 e 2025."""
    data_path = DADOS_DIR / f"PARTICIPANTES_{ano}.csv"
    print(f"Lendo base de participantes em: {data_path}")
    return _ler_csv_inep(data_path)


def carregar_resultados_ano(ano: int) -> pd.DataFrame:
    """Carrega RESULTADOS_ENEM_{ano}.csv para 2024 e 2025."""
    data_path = DADOS_DIR / f"RESULTADOS_ENEM_{ano}.csv"
    print(f"Lendo base de resultados em: {data_path}")
    return _ler_csv_inep(data_path)


def adicionar_coluna_ano(df: pd.DataFrame, ano: int) -> pd.DataFrame:
    df["ANO_ENEM"] = ano
    print(f"Coluna 'ANO_ENEM' adicionada com o valor: {ano}")
    return df


def ajustar_escolaridade_pais(df: pd.DataFrame) -> pd.DataFrame:
    if "Q001" in df.columns:
        conditions_Q001 = [
            df["Q001"].isin(["A", "B", "C"]),
            df["Q001"] == "D",
            df["Q001"] == "E",
            df["Q001"].isin(["F", "G"]),
            df["Q001"] == "H",
        ]
        results_Q001 = ["FundamentalIncompleto", "FundamentalCompleto", "Médio", "Superior", "NaoSabe"]
        df["Q001"] = np.select(conditions_Q001, results_Q001, default="Desconhecido")

    if "Q002" in df.columns:
        conditions_Q002 = [
            df["Q002"].isin(["A", "B", "C"]),
            df["Q002"] == "D",
            df["Q002"] == "E",
            df["Q002"].isin(["F", "G"]),
            df["Q002"] == "H",
        ]
        results_Q002 = ["FundamentalIncompleto", "FundamentalCompleto", "Médio", "Superior", "NaoSabe"]
        df["Q002"] = np.select(conditions_Q002, results_Q002, default="Desconhecido")

    print("Colunas Q001 e Q002 ajustadas com sucesso!")
    return df


def ajustar_renda_familia(df: pd.DataFrame) -> pd.DataFrame:
    if "Q006" in df.columns:
        conditions_Q006 = [
            df["Q006"].isin(["A", "B", "C", "D"]),
            df["Q006"].isin(["E", "F", "G", "H"]),
            df["Q006"].isin(["I", "J", "K", "L", "M"]),
            df["Q006"].isin(["N", "O", "P"]),
            df["Q006"] == "Q",
        ]
        results_Q006 = ["E", "D", "C", "B", "A"]
        df["Q006"] = np.select(conditions_Q006, results_Q006, default="Desconhecido")
        print("Coluna Q006 ajustada com sucesso!")
    return df


def aplicar_label_encoder_global(df: pd.DataFrame) -> pd.DataFrame:
    colunas_para_codificar = [
        "TP_SEXO",
        "SG_UF_ESC",
        "SG_UF_PROVA",
        "Q018",
        "Q020",
        "Q021",
        "Q023",
        "Q025",
    ]
    encoder_path = ENCODERS_DIR / "label_encoders.joblib"
    encoders_dict = joblib.load(encoder_path) if encoder_path.exists() else {}

    for coluna in colunas_para_codificar:
        if coluna in df.columns:
            df[coluna] = df[coluna].fillna("NA").astype(str)
            if coluna not in encoders_dict:
                le = LabelEncoder()
                df[coluna] = le.fit_transform(df[coluna])
                encoders_dict[coluna] = le
            else:
                le = encoders_dict[coluna]
                df[coluna] = df[coluna].map(lambda s: s if s in le.classes_ else "NA")
                if "NA" not in le.classes_:
                    le.classes_ = np.array(list(le.classes_) + ["NA"])
                df[coluna] = le.transform(df[coluna])

    joblib.dump(encoders_dict, encoder_path)
    print("LabelEncoder global aplicado e sincronizado com sucesso!")
    return df


def aplicar_ordinal_encoder_global(df: pd.DataFrame) -> pd.DataFrame:
    colunas_ordinais = [
        "Q001", "Q002", "Q003", "Q004",
        "Q006", "Q007", "Q008", "Q009", "Q010", "Q011", "Q012", "Q013", "Q014", "Q015", "Q016", "Q017",
        "Q019", "Q022", "Q024",
    ]
    colunas_presentes = [col for col in colunas_ordinais if col in df.columns]
    encoder_path = ENCODERS_DIR / "ordinal_encoder.joblib"

    if colunas_presentes:
        df[colunas_presentes] = df[colunas_presentes].fillna("NA").astype(str)
        if encoder_path.exists():
            oe = joblib.load(encoder_path)
            df[colunas_presentes] = oe.transform(df[colunas_presentes])
        else:
            oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            df[colunas_presentes] = oe.fit_transform(df[colunas_presentes])
            joblib.dump(oe, encoder_path)
        print("OrdinalEncoder global aplicado e sincronizado com sucesso!")
    return df


def processar_media_e_remover_notas(df: pd.DataFrame) -> pd.DataFrame:
    colunas_presentes = [col for col in COLUNAS_NOTAS if col in df.columns]
    if colunas_presentes:
        df[colunas_presentes] = df[colunas_presentes].astype("float32")
        df["Nota"] = df[colunas_presentes].mean(axis=1).astype("float32")
        df = df.drop(columns=colunas_presentes, errors="ignore")
        print("Coluna 'Nota' criada e notas individuais removidas com sucesso!")
    else:
        print("Aviso: Nenhuma coluna de nota foi encontrada para o cálculo.")
    return df


def extrair_nota_continua_ano(ano: int) -> pd.DataFrame:
    """
    Extrai a coluna 'Nota' (média das 4 provas objetivas) para um ano específico:
    - 2020–2023: MICRODADOS_ENEM_{ano}.csv
    - 2024–2025: RESULTADOS_ENEM_{ano}.csv
    """
    if ano <= 2023:
        df_raw = carregar_dados_completos(ano=ano)
    else:
        df_raw = carregar_resultados_ano(ano=ano)

    presentes = [c for c in COLUNAS_NOTAS if c in df_raw.columns]
    if not presentes:
        raise ValueError(f"Colunas de notas não encontradas para o ano {ano}.")

    notas = df_raw[presentes].astype("float32").mean(axis=1).astype("float32")
    out = pd.DataFrame({"ANO_ENEM": ano, "Nota": notas}).dropna(subset=["Nota"])
    del df_raw
    gc.collect()
    return out


def criar_coluna_classe(df: pd.DataFrame) -> pd.DataFrame:
    if "Nota" in df.columns:
        qs = df["Nota"].quantile(0.75)
        print(f"Quartil superior (75%) calculado para a coluna Nota: {qs:.2f}")
        df["Classe"] = np.where(df["Nota"] > qs, 1, 0)
        print("Coluna 'Classe' criada com sucesso!")
    else:
        print("Aviso: A coluna 'Nota' não foi encontrada para calcular o quartil.")
    return df


def extrair_recorte_socioeconomico_drift(df: pd.DataFrame, ano: int) -> pd.DataFrame:
    """
    Extrai variáveis socioeconômicas/demográficas legíveis para o E1 (Covariate Drift 2020–2025),
    sem exigir coluna 'Nota' (pois 2024–2025 vêm em PARTICIPANTES_{ano}.csv).
    """
    colunas_disponiveis = [c for c in COLUNAS_SOCIOECONOMICAS_DRIFT if c in df.columns]
    df_sub = df[colunas_disponiveis].copy()

    if "ANO_ENEM" not in df_sub.columns:
        df_sub["ANO_ENEM"] = ano

    if "TP_ESCOLA" in df_sub.columns and pd.api.types.is_numeric_dtype(df_sub["TP_ESCOLA"]):
        df_sub["TP_ESCOLA"] = df_sub["TP_ESCOLA"].round().map(MAPA_TP_ESCOLA).fillna("Outro/Não informado")

    if "TP_COR_RACA" in df_sub.columns and pd.api.types.is_numeric_dtype(df_sub["TP_COR_RACA"]):
        df_sub["TP_COR_RACA"] = df_sub["TP_COR_RACA"].round().map(MAPA_TP_COR_RACA).fillna("Outro/Não informado")

    if "TP_FAIXA_ETARIA" in df_sub.columns and pd.api.types.is_numeric_dtype(df_sub["TP_FAIXA_ETARIA"]):
        df_sub["TP_FAIXA_ETARIA"] = df_sub["TP_FAIXA_ETARIA"].round().map(MAPA_TP_FAIXA_ETARIA).fillna("Não informado")

    return df_sub


def consolidar_csv_em_streaming(lista_dfs: list[pd.DataFrame], caminho_saida: Path, descricao: str):
    if not lista_dfs:
        print(f"[AVISO] Nenhum DataFrame disponível para {descricao}.")
        return None
    print(f"\nConsolidando {descricao} em {caminho_saida}...")
    df_final = pd.concat(lista_dfs, ignore_index=True)
    lista_dfs.clear()
    gc.collect()
    df_final.to_csv(caminho_saida, index=False, sep=";", encoding="utf-8")
    print(f"Salvo com sucesso: {caminho_saida} | Dimensões: {df_final.shape}")
    del df_final
    gc.collect()
    return None


def separar_features_e_target(df: pd.DataFrame):
    if "Nota" in df.columns:
        df = df.drop(columns=["Nota"])
        print("Coluna 'Nota' excluída com sucesso!")

    if "Classe" in df.columns:
        y = df["Classe"].copy()
        df = df.drop(columns=["Classe"])
        print("Variável 'y' (target) criada e removida de X com sucesso!")
    else:
        y = None
        print("Aviso: Coluna 'Classe' não foi encontrada.")

    return df, y
