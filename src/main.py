import pandas as pd
from pathlib import Path

from eda import plotar_media_nota_por_renda_anual

from plot_escolaridade_nota import plotar_media_nota_por_escolaridade_pais
from plot_renda_nota import plotar_media_nota_por_renda_anual
from plot_raca_cor_nota import plotar_media_nota_por_raca_cor_anual
from plot_sexo_nota import plotar_media_nota_por_sexo_anual
from plot_escola_nota import plotar_media_nota_por_escola_anual
from plot_acesso_digital_nota import plotar_media_nota_por_acesso_digital

from preprocessing import (
    carregar_dados_completos,
    ajustar_escolaridade_pais,
    ajustar_renda_familia,
    aplicar_label_encoder_global,
    aplicar_ordinal_encoder_global,
    processar_media_e_remover_notas,
    criar_coluna_classe,
    adicionar_coluna_ano,
    extrair_recorte_eda,
    consolidar_base_eda,
    separar_features_e_target,
)
from model import carregar_dados_processados

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"


def executar_preprocessing():
    anos = range(2019, 2026)

    # Listas para acumular os datasets processados de cada ano
    lista_X_consolidada = []
    lista_y_consolidada = []
    lista_eda_consolidada = []

    print("--- INICIANDO PROCESSAMENTO E CONSOLIDAÇÃO MULTIANUAL (2019-2025) ---\n")

    for ano in anos:
        print(f"\n" + "=" * 50)
        print(f" PROCESSANDO O ANO: {ano}")
        print("=" * 50)

        try:
            # 1. Carregar dados do ano
            df = carregar_dados_completos(ano=ano)

            # 2. Adicionar a coluna com o ano correspondente
            df = adicionar_coluna_ano(df, ano)

            # 3. Ajustes socioeconômicos
            df = ajustar_escolaridade_pais(df)
            df = ajustar_renda_familia(df)

            # 4. Encoders Globais (mantém o mesmo mapeamento para todos os anos)
            df = aplicar_label_encoder_global(df)
            df = aplicar_ordinal_encoder_global(df)

            # 5. Processar nota média e remover notas individuais
            df = processar_media_e_remover_notas(df)

            # 6. Criar a classe alvo (quartil superior)
            df = criar_coluna_classe(df)

            # 7. Extrair recorte da base única de EDA antes de separar X e y
            df_eda_ano = extrair_recorte_eda(df, ano)
            lista_eda_consolidada.append(df_eda_ano)

            # 8. Separar X e y deste ano específico
            X_ano, y_ano = separar_features_e_target(df)

            # Adiciona nas listas de consolidação geral
            lista_X_consolidada.append(X_ano)
            lista_y_consolidada.append(y_ano)

            print(f"[SUCESSO] Ano {ano} processado e preparado para a base final!")

        except FileNotFoundError:
            print(f"[AVISO] Arquivo de {ano} não encontrado na pasta DADOS/. Pulando...")
        except Exception as e:
            print(f"[ERRO] Falha ao processar o ano {ano}: {e}")

    # --- CONSOLIDAÇÃO FINAL (TODOS OS ANOS) ---
    if lista_X_consolidada:
        print("\n" + "=" * 50)
        print(" CONSOLIDANDO A DATABASE FINAL (2019-2025)...")
        print("=" * 50)

        X_final = pd.concat(lista_X_consolidada, ignore_index=True)
        y_final = pd.concat(lista_y_consolidada, ignore_index=True)

        print("Database consolidada gerada com sucesso!")
        print(f"-> Dimensões totais de X_final: {X_final.shape}")
        print(f"-> Dimensões totais de y_final: {y_final.shape}")

        caminho_saida = DADOS_DIR
        caminho_X = caminho_saida / "X_enem_2019_2025.csv"
        caminho_y = caminho_saida / "y_enem_2019_2025.csv"

        X_final.to_csv(caminho_X, index=False, sep=";", encoding="utf-8")
        y_final.to_frame(name="Classe").to_csv(caminho_y, index=False, sep=";", encoding="utf-8")

        # Consolida a base única de análise exploratória (2019-2025)
        consolidar_base_eda(lista_eda_consolidada, anos=anos)

        print("Arquivos consolidados salvos com sucesso na pasta DADOS/!")
        print(f"-> {caminho_X.name}")
        print(f"-> {caminho_y.name}")

    else:
        print("\n[ERRO] Nenhum dado foi processado. Verifique se os arquivos CSV estão na pasta DADOS/.")


def main(forcar_reprocessamento=False):
    anos = range(2019, 2026)
    caminho_X = DADOS_DIR / "X_enem_2019_2025.csv"
    caminho_y = DADOS_DIR / "y_enem_2019_2025.csv"
    caminho_eda = DADOS_DIR / "base_eda_enem_2019_2025.csv"

    # Roda o pré-processamento se forçado ou se faltar algum dos arquivos consolidados
    if forcar_reprocessamento or not (caminho_X.exists() and caminho_y.exists() and caminho_eda.exists()):
        executar_preprocessing()
    else:
        print(">>> Dados pré-processados já encontrados! Pulando etapa de ETL...")


    # Carrega a base de EDA uma única vez para gerar os gráficos da análise exploratória
    if caminho_eda.exists():
        df_eda = pd.read_csv(caminho_eda, sep=";", encoding="utf-8", low_memory=False)
        plotar_media_nota_por_renda_anual(df_eda=df_eda, anos=anos)
        plotar_media_nota_por_escolaridade_pais(df_eda=df_eda, anos=anos, coluna_parente="Q001")
        plotar_media_nota_por_escolaridade_pais(df_eda=df_eda, anos=anos, coluna_parente="Q002")
        plotar_media_nota_por_raca_cor_anual(df_eda=df_eda, anos=anos)
        plotar_media_nota_por_sexo_anual(df_eda=df_eda, anos=anos)
        plotar_media_nota_por_escola_anual(df_eda=df_eda, anos=anos)
        plotar_media_nota_por_acesso_digital(df_eda=df_eda, anos=anos, tipo_recurso="internet")
        plotar_media_nota_por_acesso_digital(df_eda=df_eda, anos=anos, tipo_recurso="computador")
        del df_eda

    # Carrega os dados prontos para as próximas etapas
    #X, y = carregar_dados_processados()


if __name__ == "__main__":
    # Deixe False após gerar a base_eda_enem_2019_2025.csv; use True se alterar regras no preprocessing.py
    main(forcar_reprocessamento=False)