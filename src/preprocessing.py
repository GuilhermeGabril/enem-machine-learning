import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OrdinalEncoder
import joblib
import gc

# Definindo caminhos base
BASE_DIR = Path(__file__).resolve().parent.parent
ENCODERS_DIR = BASE_DIR / "encoders"
DADOS_DIR = BASE_DIR / "DADOS"
ENCODERS_DIR.mkdir(parents=True, exist_ok=True) # Garante que a pasta existe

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

COLUNAS_EDA_INTERESSE = [
    "ANO_ENEM",
    "Nota",
    "Classe",
    "Q006",
    "TP_ESCOLA",
    "TP_COR_RACA",
    "TP_SEXO",
    "Q001",
    "Q002",
    "Q024",
    "Q025",
]


def carregar_dados_completos(ano=2020):
    
    # Função 1: Carrega o arquivo CSV completo do ENEM e remove colunas desnecessárias.

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "DADOS" / f"MICRODADOS_ENEM_{ano}.csv"

    print(f"Lendo o arquivo em: {DATA_PATH}")
    print("Isso pode levar alguns segundos devido ao tamanho do arquivo do ENEM...")

    # Lendo o arquivo CSV completo
    df = pd.read_csv(
        DATA_PATH,
        sep=';',
        encoding='latin-1',
        low_memory=False
    )

    print("Dados carregados com sucesso!")

    # Removendo colunas que não serão utilizadas
    labels_to_remove = [
        'NU_ANO', 'CO_MUNICIPIO_ESC', 'NO_MUNICIPIO_ESC', 'CO_UF_ESC', 
        'CO_MUNICIPIO_PROVA', 'NO_MUNICIPIO_PROVA', 'CO_UF_PROVA',
        'TP_PRESENCA_CN', 'TP_PRESENCA_CH', 'TP_PRESENCA_LC', 'TP_PRESENCA_MT', 
        'CO_PROVA_CN', 'CO_PROVA_CH', 'CO_PROVA_LC', 'CO_PROVA_MT', 
        'TX_RESPOSTAS_CN', 'TX_RESPOSTAS_CH', 'TX_RESPOSTAS_LC', 'TX_RESPOSTAS_MT', 
        'TX_GABARITO_CN', 'TX_GABARITO_CL', 'TX_GABARITO_LC', 'TX_GABARITO_MT', 
        'NU_NOTA_COMP1', 'NU_NOTA_COMP2', 'NU_NOTA_COMP3', 'NU_NOTA_COMP4', 'NU_NOTA_COMP5'
    ]

    df = df.drop(columns=labels_to_remove, errors='ignore')
    return df

def adicionar_coluna_ano(df, ano):
    
    # Função 2: Adiciona uma coluna indicando o ano de referência do ENEM para aquele registro.
   
    df['ANO_ENEM'] = ano
    print(f"Coluna 'ANO_ENEM' adicionada com o valor: {ano}")
    return df


def ajustar_escolaridade_pais(df):
    
    # Função 3: Ajusta e agrupa as colunas Q001 (Pai) e Q002 (Mãe).
    
    # --- Ajustando Q001 (Escolaridade do Pai) ---
    if 'Q001' in df.columns:
        conditions_Q001 = [
            df['Q001'].isin(['A', 'B', 'C']),
            df['Q001'] == 'D',
            df['Q001'] == 'E',
            df['Q001'].isin(['F', 'G']),
            df['Q001'] == 'H'
        ]
        results_Q001 = ['FundamentalIncompleto', 'FundamentalCompleto', 'Médio', 'Superior', 'NaoSabe']
        df['Q001'] = np.select(conditions_Q001, results_Q001, default='Desconhecido')

    # --- Ajustando Q002 (Escolaridade da Mãe) ---
    if 'Q002' in df.columns:
        conditions_Q002 = [
            df['Q002'].isin(['A', 'B', 'C']),
            df['Q002'] == 'D',
            df['Q002'] == 'E',
            df['Q002'].isin(['F', 'G']),
            df['Q002'] == 'H'
        ]
        results_Q002 = ['FundamentalIncompleto', 'FundamentalCompleto', 'Médio', 'Superior', 'NaoSabe']
        df['Q002'] = np.select(conditions_Q002, results_Q002, default='Desconhecido')

    print("Colunas Q001 e Q002 ajustadas com sucesso!")
    return df


def ajustar_renda_familia(df):
   
    # Função 4: Ajusta e agrupa a coluna Q006 (Rendimento da família).
   
    if 'Q006' in df.columns:
        conditions_Q006 = [
            df['Q006'].isin(['A', 'B', 'C', 'D']),
            df['Q006'].isin(['E', 'F', 'G', 'H']),
            df['Q006'].isin(['H', 'I', 'J', 'K', 'L', 'M']),
            df['Q006'].isin(['N', 'O', 'P']),
            df['Q006'] == 'Q'
        ]
        results_Q006 = ['E', 'D', 'C', 'B', 'A']
        df['Q006'] = np.select(conditions_Q006, results_Q006, default='Desconhecido')
        print("Coluna Q006 ajustada com sucesso!")
        
    return df


def aplicar_label_encoder_global(df):

    # Função 5: Aplica o LabelEncoder garantindo o mesmo mapeamento entre os anos. Se o encoder não existir na pasta 'encoders/', ele é criado com base no ano atual  e salvo. Se já existir, ele é carregado para manter o padrão.

    colunas_para_codificar = [
        'TP_SEXO', 
        'SG_UF_ESC', 
        'SG_UF_PROVA', 
        'Q018', 
        'Q020', 
        'Q021',
        'Q023',
        'Q025'
    ]
    
    encoder_path = ENCODERS_DIR / "label_encoders.joblib"
    
    # Dicionário para armazenar os encoders por coluna
    encoders_dict = {}
    
    if encoder_path.exists():
        # Carrega os encoders já salvos de anos anteriores
        encoders_dict = joblib.load(encoder_path)
    
    for coluna in colunas_para_codificar:
        if coluna in df.columns:
            df[coluna] = df[coluna].fillna('NA').astype(str)
            
            if coluna not in encoders_dict:
                # Se for a primeira vez (ex: rodando 2020), cria e treina o encoder
                le = LabelEncoder()
                df[coluna] = le.fit_transform(df[coluna])
                encoders_dict[coluna] = le
            else:
                # Para os próximos anos (ex: 2019, 2021...), usa o encoder treinado anteriormente
                le = encoders_dict[coluna]
                # Tratamento para categorias novas que não existiam no ano base
                df[coluna] = df[coluna].map(lambda s: s if s in le.classes_ else 'NA')
                if 'NA' not in le.classes_:
                    # Garante que 'NA' exista nas classes se necessário, ou trata via transform seguro
                    classes_extras = list(le.classes_) + ['NA']
                    le.classes_ = np.array(classes_extras)
                df[coluna] = le.transform(df[coluna])
                
    # Salva o dicionário atualizado de volta na pasta encoders/
    joblib.dump(encoders_dict, encoder_path)
    print("LabelEncoder global aplicado e sincronizado com sucesso!")
    
    return df


def aplicar_ordinal_encoder_global(df):

    #Função 6: Aplica o OrdinalEncoder garantindo o mesmo mapeamento global entre os anos.
    
    colunas_ordinais = [
        'Q001', 'Q002', 'Q003', 'Q004', 
        'Q006', 'Q007', 'Q008', 'Q009', 'Q010', 'Q011', 'Q012', 'Q013', 'Q014', 'Q015', 'Q016', 'Q017', 
        'Q019', 'Q022', 'Q024'
    ]
    
    colunas_presentes = [col for col in colunas_ordinais if col in df.columns]
    encoder_path = ENCODERS_DIR / "ordinal_encoder.joblib"
    
    if colunas_presentes:
        df[colunas_presentes] = df[colunas_presentes].fillna('NA').astype(str)
        
        if encoder_path.exists():
            oe = joblib.load(encoder_path)
            df[colunas_presentes] = oe.transform(df[colunas_presentes])
        else:
            oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            df[colunas_presentes] = oe.fit_transform(df[colunas_presentes])
            joblib.dump(oe, encoder_path)
            
        print("OrdinalEncoder global aplicado e sincronizado com sucesso!")
        
    return df


def processar_media_e_remover_notas(df):
    
    #Função 7: Cria a coluna 'Nota' com a média das provas oficiais do ENEM e remove as colunas de notas individuais originais.
    
    colunas_notas = [
        'NU_NOTA_CN', 
        'NU_NOTA_CH', 
        'NU_NOTA_LC', 
        'NU_NOTA_MT'
    ]
    
    # Filtra apenas as colunas que realmente existem no DataFrame
    colunas_presentes = [col for col in colunas_notas if col in df.columns]
    
    if colunas_presentes:
        # 1. Cria a nova coluna 'Nota' com a média linha a linha
        # Força conversão para float32 para evitar estouro de memória em bases gigantes
        df[colunas_presentes] = df[colunas_presentes].astype('float32')
        df['Nota'] = df[colunas_presentes].mean(axis=1).astype('float32')
        print("Coluna 'Nota' criada com sucesso!")
        
        # 2. Exclui as colunas de notas individuais que foram usadas na média
        df = df.drop(columns=colunas_presentes, errors='ignore')
        print("Colunas de notas individuais removidas com sucesso!")

    else:
        print("Aviso: Nenhuma coluna de nota foi encontrada para o cálculo.")
    
    return df


def criar_coluna_classe(df):
    
    # Função 8:Calcula o quartil superior (75%) da coluna 'Nota' e cria a coluna 'Classe':  1 para desempenho bom (Nota > qs) e 0 para desempenho ruim (Nota <= qs)


    
    if 'Nota' in df.columns:
        # 1. Calcula o quartil superior (75%) da coluna Nota
        qs = df['Nota'].quantile(0.75)
        print(f"Quartil superior (75%) calculado para a coluna Nota: {qs:.2f}")
        
        # 2. Cria a coluna 'Classe' usando np.where
        # Se a nota for maior que o quartil, recebe 1; caso contrário, 0.
        df['Classe'] = np.where(df['Nota'] > qs, 1, 0)
        
        print("Coluna 'Classe' criada com sucesso!")
        
    else:
        print("Aviso: A coluna 'Nota' não foi encontrada para calcular o quartil.")
        
    return df

def extrair_recorte_eda(df, ano):
    """
    Função 9: Extrai uma versão enxuta e legível para a análise exploratória (2019–2025),
    preservando ANO_ENEM, Nota, Classe e as variáveis de perfil com rótulos claros.
    """
    colunas_disponiveis = [c for c in COLUNAS_EDA_INTERESSE if c in df.columns]
    df_eda = df[colunas_disponiveis].copy()

    if "ANO_ENEM" not in df_eda.columns:
        df_eda["ANO_ENEM"] = ano

    if "TP_ESCOLA" in df_eda.columns and pd.api.types.is_numeric_dtype(df_eda["TP_ESCOLA"]):
        df_eda["TP_ESCOLA"] = df_eda["TP_ESCOLA"].round().map(MAPA_TP_ESCOLA).fillna("Outro/Não informado")

    if "TP_COR_RACA" in df_eda.columns and pd.api.types.is_numeric_dtype(df_eda["TP_COR_RACA"]):
        df_eda["TP_COR_RACA"] = df_eda["TP_COR_RACA"].round().map(MAPA_TP_COR_RACA).fillna("Outro/Não informado")

    return df_eda


def consolidar_base_eda(lista_df_eda, anos=range(2019, 2026)):
    """
    Função 10: Consolida os recortes anuais da EDA (2019–2025) em uma base única CSV
    evitando cópias extras de memória RAM.
    """
    if not lista_df_eda:
        print("[AVISO] Nenhum recorte de EDA disponível para consolidar.")
        return None

    print("\nConcatenando recorte da base de EDA (2019–2025)...")
    df_eda_final = pd.concat(lista_df_eda, ignore_index=True)

    # Libera a lista intermediária da memória
    lista_df_eda.clear()
    gc.collect()

    caminho_eda = DADOS_DIR / "base_eda_enem_2019_2025.csv"
    df_eda_final.to_csv(caminho_eda, index=False, sep=";", encoding="utf-8")
    print(f"Base única de EDA salva em: {caminho_eda} | Dimensões: {df_eda_final.shape}")

    del df_eda_final
    gc.collect()
    return None


def separar_features_e_target(df):
    # Função 9: Separa o DataFrame em X (features) e y (target).

    # 1. Excluir a coluna Nota
    if 'Nota' in df.columns:
        df = df.drop(columns=['Nota'])
        print("Coluna 'Nota' excluída com sucesso!")
    
    # 2. Criar a variável y com a coluna Classe
    if 'Classe' in df.columns:
        y = df['Classe'].copy()
        print("Variável 'y' (target) criada com sucesso!")
        
        # 3. Excluir a coluna classe do dataframe principal (X)
        df = df.drop(columns=['Classe'])
        print("Coluna 'Classe' excluída do DataFrame de características (X).")
    else:
        y = None
        print("Aviso: Coluna 'Classe' não foi encontrada.")
        
    # Retorna o DataFrame limpo (agora chamado de X) e a série y
    return df, y