from pathlib import Path
import pandas as pd

from preprocessing import (
    adicionar_coluna_ano,
    ajustar_escolaridade_pais,
    ajustar_renda_familia,
    aplicar_label_encoder_global,
    aplicar_ordinal_encoder_global,
    carregar_dados_completos,
    carregar_participantes_ano,
    consolidar_csv_em_streaming,
    criar_coluna_classe,
    extrair_recorte_socioeconomico_drift,
    processar_media_e_remover_notas,
    separar_features_e_target,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = BASE_DIR / "DADOS"


def executar_preprocessing():
    anos = range(2020, 2026)

    lista_X_class = []
    lista_y_class = []
    lista_socio_drift = []

    print("--- INICIANDO PRÉ-PROCESSAMENTO (CLASSIFICAÇÃO 2020-2023 | DRIFT E1 2020-2025) ---\n")

    for ano in anos:
        print(f"\n" + "=" * 50)
        print(f" PROCESSANDO O ANO: {ano}")
        print("=" * 50)

        try:
            if ano <= 2023:
                df = carregar_dados_completos(ano=ano)
                df = adicionar_coluna_ano(df, ano)
                df = ajustar_escolaridade_pais(df)
                df = ajustar_renda_familia(df)

                # Extrai recorte socioeconômico antes dos encoders numéricos para manter rótulos legíveis no E1
                lista_socio_drift.append(extrair_recorte_socioeconomico_drift(df, ano))

                df = aplicar_label_encoder_global(df)
                df = aplicar_ordinal_encoder_global(df)
                df = processar_media_e_remover_notas(df)
                df = criar_coluna_classe(df)

                X_ano, y_ano = separar_features_e_target(df)
                lista_X_class.append(X_ano)
                lista_y_class.append(y_ano)

            else:
                df_part = carregar_participantes_ano(ano=ano)
                df_part = adicionar_coluna_ano(df_part, ano)
                df_part = ajustar_escolaridade_pais(df_part)
                df_part = ajustar_renda_familia(df_part)

                lista_socio_drift.append(extrair_recorte_socioeconomico_drift(df_part, ano))

            print(f"[SUCESSO] Ano {ano} processado!")

        except FileNotFoundError as e:
            print(f"[AVISO] {e}. Pulando ano {ano}...")
        except Exception as e:
            print(f"[ERRO] Falha ao processar o ano {ano}: {e}")

    consolidar_csv_em_streaming(
        lista_X_class,
        DADOS_DIR / "X_classificacao_2020_2023.csv",
        "features de classificação (2020-2023)",
    )
    consolidar_csv_em_streaming(
        [y.to_frame(name="Classe") for y in lista_y_class if y is not None],
        DADOS_DIR / "y_classificacao_2020_2023.csv",
        "alvo de classificação (2020-2023)",
    )
    consolidar_csv_em_streaming(
        lista_socio_drift,
        DADOS_DIR / "base_socioeconomica_drift_2020_2025.csv",
        "base socioeconômica para Covariate Drift E1 (2020-2025)",
    )


def main(forcar_reprocessamento: bool = False):
    arquivos_esperados = [
        DADOS_DIR / "X_classificacao_2020_2023.csv",
        DADOS_DIR / "y_classificacao_2020_2023.csv",
        DADOS_DIR / "base_socioeconomica_drift_2020_2025.csv",
    ]

    if forcar_reprocessamento or not all(p.exists() for p in arquivos_esperados):
        executar_preprocessing()
    else:
        print(">>> Bases atualizadas já encontradas! Pulando ETL...")


if __name__ == "__main__":
    main(forcar_reprocessamento=False)
