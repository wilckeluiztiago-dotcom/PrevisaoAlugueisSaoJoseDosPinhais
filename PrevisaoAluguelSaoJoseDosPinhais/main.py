#!/usr/bin/env python3
"""
Sistema de Previsão de Preços Imobiliários - São José dos Pinhais
Pipeline Principal de Execução
Autor: Luiz Tiago Wilcke
Data: Janeiro 2026
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Adicionar diretório ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from datetime import datetime

# Importar módulos
from configuracao import config_dados, config_previsao, DIRETORIO_GRAFICOS
from dados_estruturados import gerar_dados_estruturados
from dados_texto_nlp import gerar_dados_nlp
from dados_externos import gerar_dados_externos
from integracao_dados import integrar_dados
from features_sjp import gerar_features_sjp
from preprocessamento import preprocessar_dados, Preprocessador
from modelo_lightgbm import ModeloLightGBM
from modelo_xgboost import ModeloXGBoost
from modelo_deep_learning import ModeloDeepLearning
from ensemble import ModeloEnsemble
from metricas_negocio import calcular_metricas_negocio
from visualizacao import GeradorGraficos


def imprimir_cabecalho():
    print("\n" + "=" * 70)
    print("  SISTEMA DE PREVISÃO DE PREÇOS IMOBILIÁRIOS")
    print("  São José dos Pinhais - Paraná")
    print("  Autor: Luiz Tiago Wilcke")
    print("  Data: Janeiro 2026")
    print("=" * 70)


def executar_pipeline():
    """Executa o pipeline completo de treinamento e previsão"""
    
    imprimir_cabecalho()
    
    # =========================================================================
    # ETAPA 1: GERAÇÃO E INTEGRAÇÃO DE DADOS
    # =========================================================================
    print("\n" + "-" * 50)
    print("ETAPA 1: GERAÇÃO E INTEGRAÇÃO DE DADOS")
    print("-" * 50)
    
    df_integrado = integrar_dados()
    
    # Dados externos já foram gerados na integração, mas precisamos separados
    df_base = gerar_dados_estruturados()
    df_externo = gerar_dados_externos(df_base)
    
    # =========================================================================
    # ETAPA 2: FEATURES ESPECÍFICAS DE SJP
    # =========================================================================
    print("\n" + "-" * 50)
    print("ETAPA 2: FEATURES ESPECÍFICAS DE SJP")
    print("-" * 50)
    
    df_features_sjp = gerar_features_sjp(df_base, df_externo)
    
    # Concatenar features SJP ao dataset
    df_completo = pd.concat([df_integrado.reset_index(drop=True), 
                              df_features_sjp.reset_index(drop=True)], axis=1)
    
    print(f"✓ Dataset completo: {df_completo.shape[0]} linhas x {df_completo.shape[1]} colunas")
    
    # =========================================================================
    # ETAPA 3: PRÉ-PROCESSAMENTO
    # =========================================================================
    print("\n" + "-" * 50)
    print("ETAPA 3: PRÉ-PROCESSAMENTO")
    print("-" * 50)
    
    dados = preprocessar_dados(df_completo, target='preco_aluguel')
    
    # =========================================================================
    # ETAPA 4: TREINAMENTO DOS MODELOS
    # =========================================================================
    print("\n" + "-" * 50)
    print("ETAPA 4: TREINAMENTO DOS MODELOS")
    print("-" * 50)
    
    # Treinar modelos individuais para comparação
    print("\n[4.1] Treinando LightGBM...")
    modelo_lgb = ModeloLightGBM()
    modelo_lgb.treinar(dados['X_treino'], dados['y_treino'], 
                       dados['X_val'], dados['y_val'])
    
    print("\n[4.2] Treinando XGBoost...")
    modelo_xgb = ModeloXGBoost()
    modelo_xgb.treinar(dados['X_treino'], dados['y_treino'],
                       dados['X_val'], dados['y_val'])
    
    print("\n[4.3] Treinando Deep Learning...")
    modelo_dl = ModeloDeepLearning()
    modelo_dl.treinar(dados['X_treino'], dados['y_treino'],
                      dados['X_val'], dados['y_val'])
    
    print("\n[4.4] Treinando Ensemble (Stacking)...")
    modelo_ensemble = ModeloEnsemble()
    modelo_ensemble.treinar(dados['X_treino'], dados['y_treino'],
                            dados['X_val'], dados['y_val'])
    
    # =========================================================================
    # ETAPA 5: AVALIAÇÃO DOS MODELOS
    # =========================================================================
    print("\n" + "-" * 50)
    print("ETAPA 5: AVALIAÇÃO DOS MODELOS")
    print("-" * 50)
    
    resultados = {}
    
    print("\nResultados no conjunto de TESTE:")
    print("-" * 40)
    
    for nome, modelo in [('LightGBM', modelo_lgb), ('XGBoost', modelo_xgb), 
                          ('Deep Learning', modelo_dl)]:
        metricas = modelo.avaliar(dados['X_teste'], dados['y_teste'])
        resultados[nome] = metricas
        print(f"\n{nome}:")
        print(f"  MAE:  R$ {metricas['mae']:,.2f}")
        print(f"  RMSE: R$ {metricas['rmse']:,.2f}")
        print(f"  R²:   {metricas['r2']:.4f}")
        print(f"  MAPE: {metricas['mape']:.2f}%")
    
    # Ensemble
    for metodo in ['stacking', 'media_ponderada']:
        metricas = modelo_ensemble.avaliar(dados['X_teste'], dados['y_teste'], metodo)
        nome = f'Ensemble ({metodo})'
        resultados[nome] = metricas
        print(f"\n{nome}:")
        print(f"  MAE:  R$ {metricas['mae']:,.2f}")
        print(f"  RMSE: R$ {metricas['rmse']:,.2f}")
        print(f"  R²:   {metricas['r2']:.4f}")
        print(f"  MAPE: {metricas['mape']:.2f}%")
    
    # =========================================================================
    # ETAPA 6: MÉTRICAS DE NEGÓCIO
    # =========================================================================
    print("\n" + "-" * 50)
    print("ETAPA 6: MÉTRICAS DE NEGÓCIO")
    print("-" * 50)
    
    metricas_negocio = calcular_metricas_negocio(df_base)
    
    print(f"\n✓ Rental Yield Bruto Médio: {metricas_negocio['rental_yield_bruto'].mean():.2f}%")
    print(f"✓ Rental Yield Líquido Médio: {metricas_negocio['rental_yield_liquido'].mean():.2f}%")
    print(f"✓ Taxa de Vacância Média: {metricas_negocio['taxa_vacancia_estimada'].mean()*100:.2f}%")
    print(f"✓ Cap Rate Médio: {metricas_negocio['cap_rate'].mean():.2f}%")
    print(f"✓ Payback Médio: {metricas_negocio['payback_anos'].mean():.1f} anos")
    print(f"✓ Valorização Projetada 18 meses: R$ {metricas_negocio['valorizacao_18m'].mean():,.2f}")
    
    # =========================================================================
    # ETAPA 7: GERAÇÃO DE GRÁFICOS
    # =========================================================================
    print("\n" + "-" * 50)
    print("ETAPA 7: GERAÇÃO DE GRÁFICOS")
    print("-" * 50)
    
    gerador_graficos = GeradorGraficos()
    
    # Previsões do melhor modelo
    y_pred = modelo_ensemble.prever(dados['X_teste'], 'stacking')
    y_real = dados['y_teste']
    
    # Feature importance
    importancias = modelo_ensemble.obter_importancia_features()
    
    # Gerar todos os gráficos
    graficos = gerador_graficos.gerar_todos_graficos(
        df=df_base,
        df_completo=df_completo,
        metricas=metricas_negocio,
        importancias=importancias,
        y_real=y_real,
        y_pred=y_pred,
        resultados_modelos=resultados
    )
    
    # =========================================================================
    # ETAPA 8: RESUMO E CONCLUSÕES
    # =========================================================================
    print("\n" + "=" * 70)
    print("RESUMO EXECUTIVO - PREVISÃO DE PREÇOS SJP 2026-2027")
    print("=" * 70)
    
    preco_atual = df_base['preco_aluguel'].mean()
    taxa_anual = config_previsao.taxa_valorizacao_anual
    
    print(f"""
    CENÁRIO ATUAL (Janeiro 2026):
    • Preço médio de aluguel: R$ {preco_atual:,.2f}
    • Preço médio de venda: R$ {df_base['preco_venda'].mean():,.2f}
    • Total de imóveis analisados: {len(df_base):,}
    
    PROJEÇÕES PARA 18 MESES (até Julho 2027):
    • Valorização esperada: +{taxa_anual*100:.1f}% ao ano
    • Preço médio aluguel projetado: R$ {preco_atual * (1 + taxa_anual * 1.5):,.2f}
    • Impacto expansão aeroporto: +{config_previsao.fator_expansao_aeroporto*100:.0f}%
    
    MELHORES OPORTUNIDADES:
    • Bairros com maior potencial: Cidade Jardim, Aristocrata, Ouro Fino
    • Rental Yield acima de 7%: {(metricas_negocio['rental_yield_bruto'] > 7).sum()} imóveis
    • Vacância abaixo de 5%: {(metricas_negocio['taxa_vacancia_estimada'] < 0.05).sum()} imóveis
    
    MODELO DE PREVISÃO:
    • Melhor modelo: Ensemble (Stacking)
    • R² Score: {resultados['Ensemble (stacking)']['r2']:.4f}
    • Erro médio: R$ {resultados['Ensemble (stacking)']['mae']:,.2f}
    
    GRÁFICOS GERADOS: {len(graficos)} visualizações em {DIRETORIO_GRAFICOS}
    """)
    
    print("\n" + "=" * 70)
    print("  EXECUÇÃO CONCLUÍDA COM SUCESSO!")
    print("  Autor: Luiz Tiago Wilcke")
    print("=" * 70 + "\n")
    
    return {
        'df_completo': df_completo,
        'modelos': {
            'lgb': modelo_lgb,
            'xgb': modelo_xgb,
            'dl': modelo_dl,
            'ensemble': modelo_ensemble
        },
        'resultados': resultados,
        'metricas_negocio': metricas_negocio,
        'graficos': graficos
    }


if __name__ == "__main__":
    resultado = executar_pipeline()
