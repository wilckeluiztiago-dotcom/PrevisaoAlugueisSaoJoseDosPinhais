"""
Módulo 12: Métricas de Negócio
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from typing import Dict
from configuracao import config_previsao

class CalculadoraMetricasNegocio:
    """Calcula métricas de negócio para investimento imobiliário"""
    
    def __init__(self):
        self.config = config_previsao
    
    def calcular_rental_yield(self, preco_aluguel_mensal, preco_venda):
        """Rendimento anual do aluguel (Gross Rental Yield)"""
        if isinstance(preco_venda, (pd.Series, np.ndarray)):
            preco_venda = np.where(preco_venda == 0, 1, preco_venda)
        elif preco_venda == 0:
            return 0
        return (preco_aluguel_mensal * 12 / preco_venda) * 100
    
    def calcular_rental_yield_liquido(self, preco_aluguel, preco_venda, taxa_vacancia=0.08, despesas_pct=0.15):
        """Net Rental Yield considerando vacância e despesas"""
        receita_bruta = preco_aluguel * 12
        receita_ajustada = receita_bruta * (1 - taxa_vacancia) * (1 - despesas_pct)
        if isinstance(preco_venda, (pd.Series, np.ndarray)):
            preco_venda = np.where(preco_venda == 0, 1, preco_venda)
        return (receita_ajustada / preco_venda) * 100
    
    def estimar_taxa_vacancia(self, bairro, tipo_imovel, dist_centro):
        """Estima taxa de vacância baseada em características"""
        # Taxas base por característica
        taxa_base = 0.08  # 8% base para SJP
        
        # Ajuste por bairro (bairros centrais têm menor vacância)
        bairros_baixa_vacancia = ['Centro', 'Cidade Jardim', 'Afonso Pena', 'Aristocrata']
        if bairro in bairros_baixa_vacancia:
            taxa_base -= 0.02
        
        # Ajuste por tipo
        if tipo_imovel == 'apartamento':
            taxa_base -= 0.01
        elif tipo_imovel == 'kitnet':
            taxa_base += 0.02
        
        # Ajuste por distância ao centro
        if dist_centro > 20:
            taxa_base += 0.03
        
        return np.clip(taxa_base + np.random.normal(0, 0.01), 0.02, 0.25)
    
    def calcular_cap_rate(self, noi_anual, preco_venda):
        """Capitalization Rate (NOI / Preço)"""
        if isinstance(preco_venda, (pd.Series, np.ndarray)):
            preco_venda = np.where(preco_venda == 0, 1, preco_venda)
        return (noi_anual / preco_venda) * 100
    
    def projetar_valorizacao(self, preco_atual, meses, taxa_anual=None):
        """Projeta valorização futura"""
        if taxa_anual is None:
            taxa_anual = self.config.taxa_valorizacao_anual
        taxa_mensal = (1 + taxa_anual) ** (1/12) - 1
        return preco_atual * ((1 + taxa_mensal) ** meses)
    
    def calcular_payback(self, preco_venda, aluguel_mensal, taxa_vacancia=0.08):
        """Anos para retorno do investimento"""
        receita_anual = aluguel_mensal * 12 * (1 - taxa_vacancia)
        if isinstance(receita_anual, (pd.Series, np.ndarray)):
            receita_anual = np.where(receita_anual == 0, 1, receita_anual)
        return preco_venda / receita_anual
    
    def gerar_metricas_completas(self, df):
        """Gera todas as métricas de negócio para o DataFrame"""
        metricas = pd.DataFrame()
        
        metricas['rental_yield_bruto'] = self.calcular_rental_yield(
            df['preco_aluguel'], df['preco_venda']
        )
        
        metricas['rental_yield_liquido'] = self.calcular_rental_yield_liquido(
            df['preco_aluguel'], df['preco_venda']
        )
        
        metricas['taxa_vacancia_estimada'] = df.apply(
            lambda r: self.estimar_taxa_vacancia(
                r['bairro'], r['tipo_imovel'], 
                r.get('dist_curitiba_centro_km', 15)
            ), axis=1
        )
        
        noi = df['preco_aluguel'] * 12 * (1 - metricas['taxa_vacancia_estimada']) * 0.85
        metricas['cap_rate'] = self.calcular_cap_rate(noi, df['preco_venda'])
        
        metricas['payback_anos'] = self.calcular_payback(
            df['preco_venda'], df['preco_aluguel'], metricas['taxa_vacancia_estimada']
        )
        
        metricas['valorizacao_12m'] = self.projetar_valorizacao(
            df['preco_venda'], 12
        ) - df['preco_venda']
        
        metricas['valorizacao_18m'] = self.projetar_valorizacao(
            df['preco_venda'], 18
        ) - df['preco_venda']
        
        return metricas

def calcular_metricas_negocio(df):
    calc = CalculadoraMetricasNegocio()
    return calc.gerar_metricas_completas(df)

if __name__ == "__main__":
    print("Módulo 12: Métricas de Negócio - Autor: Luiz Tiago Wilcke")
    print("\nMétricas disponíveis:")
    print("• Rental Yield (Bruto e Líquido)")
    print("• Taxa de Vacância Estimada")
    print("• Cap Rate")
    print("• Payback (anos)")
    print("• Valorização Projetada (12 e 18 meses)")
