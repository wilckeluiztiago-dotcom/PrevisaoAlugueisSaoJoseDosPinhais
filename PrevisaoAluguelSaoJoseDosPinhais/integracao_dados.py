"""
Módulo 05: Integração de Dados
Autor: Luiz Tiago Wilcke
"""
import pandas as pd
import numpy as np
from dados_estruturados import gerar_dados_estruturados
from dados_texto_nlp import gerar_dados_nlp
from dados_externos import gerar_dados_externos

class IntegradorDados:
    def __init__(self):
        self.df_estruturado = None
        self.df_nlp = None
        self.df_externo = None
        self.df_integrado = None
    
    def executar_pipeline(self):
        print("=" * 60)
        print("PIPELINE DE INTEGRAÇÃO DE DADOS - SJP")
        print("Autor: Luiz Tiago Wilcke")
        print("=" * 60)
        
        # Etapa 1: Dados estruturados
        print("\n[1/4] Gerando dados estruturados...")
        self.df_estruturado = gerar_dados_estruturados()
        print(f"    ✓ {len(self.df_estruturado)} registros gerados")
        
        # Etapa 2: NLP
        print("\n[2/4] Processando NLP...")
        self.df_nlp = gerar_dados_nlp(self.df_estruturado)
        print(f"    ✓ {len(self.df_nlp.columns)} features de texto")
        
        # Etapa 3: Dados externos
        print("\n[3/4] Calculando dados externos...")
        self.df_externo = gerar_dados_externos(self.df_estruturado)
        print(f"    ✓ {len(self.df_externo.columns)} features externas")
        
        # Etapa 4: Integração
        print("\n[4/4] Integrando datasets...")
        self.df_integrado = pd.concat([
            self.df_estruturado.reset_index(drop=True),
            self.df_nlp.drop('descricao', axis=1, errors='ignore').reset_index(drop=True),
            self.df_externo.reset_index(drop=True)
        ], axis=1)
        
        print(f"\n✓ Dataset final: {self.df_integrado.shape[0]} linhas x {self.df_integrado.shape[1]} colunas")
        return self.df_integrado
    
    def obter_estatisticas(self):
        if self.df_integrado is None:
            return None
        stats = {
            'total_imoveis': len(self.df_integrado),
            'bairros_unicos': self.df_integrado['bairro'].nunique(),
            'preco_aluguel_medio': self.df_integrado['preco_aluguel'].mean(),
            'preco_venda_medio': self.df_integrado['preco_venda'].mean(),
            'area_media': self.df_integrado['area_m2'].mean()
        }
        return stats

def integrar_dados():
    integrador = IntegradorDados()
    return integrador.executar_pipeline()

if __name__ == "__main__":
    df = integrar_dados()
    print("\nColunas do dataset integrado:")
    print(list(df.columns))
