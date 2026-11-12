import pandas as pd
from pathlib import Path
from preprocessing import (
    carregar_dados_completos,
    ajustar_escolaridade_pais,
    ajustar_renda_familia,
    aplicar_label_encoder_global,
    aplicar_ordinal_encoder_global,
    processar_media_e_remover_notas,
    criar_coluna_classe,
    adicionar_coluna_ano,
    separar_features_e_target
)

def main():
    anos = range(2019, 2026)
    
    # Listas para acumular os datasets processados de cada ano
    lista_X_consolidada = []
    lista_y_consolidada = []
    
    print("--- INICIANDO PROCESSAMENTO E CONSOLIDAÇÃO MULTIANUAL (2019-2025) ---\n")
    
    for ano in anos:
        print(f"\n" + "="*50)
        print(f" PROCESSANDO O ANO: {ano}")
        print("="*50)
        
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
            
            # 7. Separar X e y deste ano específico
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
        print("\n" + "="*50)
        print(" CONSOLIDANDO A DATABASE FINAL (2019-2025)...")
        print("="*50)
        
        # Junta todos os dataframes de X em um só
        X_final = pd.concat(lista_X_consolidada, ignore_index=True)
        # Junta todas as séries de y em uma só
        y_final = pd.concat(lista_y_consolidada, ignore_index=True)
        
        print(f"Database consolidada gerada com sucesso!")
        print(f"-> Dimensões totais de X_final: {X_final.shape}")
        print(f"-> Dimensões totais de y_final: {y_final.shape}")
        
       # Salva a database final consolidada em formato CSV
        caminho_saida = Path(__file__).resolve().parent.parent / "DADOS"
        
        caminho_X = caminho_saida / "X_enem_2019_2025.csv"
        caminho_y = caminho_saida / "y_enem_2019_2025.csv"
        
        X_final.to_csv(caminho_X, index=False, sep=';', encoding='utf-8')
        y_final.to_frame(name='Classe').to_csv(caminho_y, index=False, sep=';', encoding='utf-8')
        
        print(f"Arquivos consolidados salvos com sucesso na pasta DADOS/!")
        print(f"-> {caminho_X.name}")
        print(f"-> {caminho_y.name}")
        
    else:
        print("\n[ERRO] Nenhum dado foi processado. Verifique se os arquivos CSV estão na pasta DADOS/.")

if __name__ == "__main__":
    main()