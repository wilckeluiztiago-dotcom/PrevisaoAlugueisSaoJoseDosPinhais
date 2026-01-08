"""
Módulo 02: Geração de Dados Estruturados
Sistema de Previsão de Preços Imobiliários - São José dos Pinhais (SJP)
Autor: Luiz Tiago Wilcke
Data: Janeiro 2026
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict, List
import random

from configuracao import (
    BAIRROS_SJP, config_dados, config_previsao,
    calcular_distancia_haversine, LATITUDE_SJP, LONGITUDE_SJP
)

# =============================================================================
# CONSTANTES DE DISTRIBUIÇÃO
# =============================================================================

# Distribuição de tipos de imóveis por bairro
TIPOS_IMOVEIS = ['apartamento', 'casa', 'sobrado', 'kitnet', 'cobertura']
PESOS_TIPOS = [0.45, 0.30, 0.15, 0.05, 0.05]

# Fatores de preço por bairro (multiplicadores)
FATORES_BAIRRO: Dict[str, float] = {
    'Centro': 1.20,
    'Afonso Pena': 1.15,
    'Cidade Jardim': 1.10,
    'Costeira': 1.05,
    'São Marcos': 0.95,
    'Águas Belas': 1.08,
    'Aristocrata': 1.12,
    'Boneca do Iguaçu': 0.85,
    'Borda do Campo': 0.90,
    'Campo Largo da Roseira': 0.80,
    'Colônia Rio Grande': 0.75,
    'Cruzeiro': 1.05,
    'Del Rey': 1.08,
    'Doms Bosco': 0.98,
    'Guatupê': 1.02,
    'Iná': 0.92,
    'Independência': 1.00,
    'Itália': 1.03,
    'Jardim Ipê': 0.96,
    'Ouro Fino': 1.10,
    'Pedro Moro': 1.04,
    'Quissisana': 0.88,
    'Rio Pequeno': 0.82,
    'Roseira': 0.78,
    'São Cristóvão': 1.06,
    'São Pedro': 0.94,
    'Zaniolo': 0.90
}

# =============================================================================
# CLASSE GERADORA DE DADOS
# =============================================================================

class GeradorDadosEstruturados:
    """
    Gera dados estruturados sintéticos realistas para imóveis de SJP
    """
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        random.seed(seed)
        self.config = config_dados
        
    def gerar_datas(self, n: int) -> List[datetime]:
        """Gera lista de datas aleatórias no período configurado"""
        inicio = datetime.strptime(self.config.data_inicio, "%Y-%m-%d")
        fim = datetime.strptime(self.config.data_fim, "%Y-%m-%d")
        delta = (fim - inicio).days
        
        datas = []
        for _ in range(n):
            dias_aleatorios = random.randint(0, delta)
            datas.append(inicio + timedelta(days=dias_aleatorios))
        
        return datas
    
    def gerar_areas(self, n: int) -> np.ndarray:
        """Gera áreas com distribuição log-normal (mais realista)"""
        media_log = np.log(80)  # Média geométrica ~ 80m²
        sigma_log = 0.5
        
        areas = np.random.lognormal(media_log, sigma_log, n)
        areas = np.clip(areas, self.config.area_min, self.config.area_max)
        
        return np.round(areas, 1)
    
    def gerar_quartos(self, n: int, areas: np.ndarray) -> np.ndarray:
        """Gera número de quartos baseado na área"""
        quartos = np.zeros(n, dtype=int)
        
        for i, area in enumerate(areas):
            if area < 40:
                quartos[i] = np.random.choice([1], p=[1.0])
            elif area < 60:
                quartos[i] = np.random.choice([1, 2], p=[0.3, 0.7])
            elif area < 100:
                quartos[i] = np.random.choice([2, 3], p=[0.4, 0.6])
            elif area < 150:
                quartos[i] = np.random.choice([2, 3, 4], p=[0.2, 0.5, 0.3])
            else:
                quartos[i] = np.random.choice([3, 4, 5], p=[0.2, 0.5, 0.3])
        
        return quartos
    
    def gerar_banheiros(self, n: int, quartos: np.ndarray) -> np.ndarray:
        """Gera número de banheiros baseado em quartos"""
        banheiros = np.zeros(n, dtype=int)
        
        for i, q in enumerate(quartos):
            if q == 1:
                banheiros[i] = 1
            elif q == 2:
                banheiros[i] = np.random.choice([1, 2], p=[0.6, 0.4])
            elif q == 3:
                banheiros[i] = np.random.choice([1, 2, 3], p=[0.2, 0.6, 0.2])
            else:
                banheiros[i] = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
        
        return banheiros
    
    def gerar_vagas(self, n: int, tipo_imovel: List[str]) -> np.ndarray:
        """Gera número de vagas baseado no tipo de imóvel"""
        vagas = np.zeros(n, dtype=int)
        
        for i, tipo in enumerate(tipo_imovel):
            if tipo == 'kitnet':
                vagas[i] = np.random.choice([0, 1], p=[0.7, 0.3])
            elif tipo == 'apartamento':
                vagas[i] = np.random.choice([0, 1, 2], p=[0.1, 0.6, 0.3])
            elif tipo == 'casa':
                vagas[i] = np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])
            elif tipo == 'sobrado':
                vagas[i] = np.random.choice([1, 2, 3], p=[0.2, 0.5, 0.3])
            else:  # cobertura
                vagas[i] = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
        
        return vagas
    
    def gerar_idade_imovel(self, n: int) -> np.ndarray:
        """Gera idade do imóvel em anos"""
        # Distribuição exponencial truncada
        idade = np.random.exponential(10, n)
        idade = np.clip(idade, 0, 50)
        return np.round(idade, 0).astype(int)
    
    def gerar_andar(self, n: int, tipo_imovel: List[str]) -> np.ndarray:
        """Gera andar do imóvel (para apartamentos)"""
        andar = np.zeros(n, dtype=int)
        
        for i, tipo in enumerate(tipo_imovel):
            if tipo in ['apartamento', 'kitnet']:
                andar[i] = np.random.randint(1, 20)
            elif tipo == 'cobertura':
                andar[i] = np.random.randint(10, 25)
            else:
                andar[i] = 0  # Casa/sobrado = térreo
        
        return andar
    
    def gerar_coordenadas(self, bairros: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Gera coordenadas com pequena variação aleatória dentro do bairro"""
        latitudes = np.zeros(len(bairros))
        longitudes = np.zeros(len(bairros))
        
        for i, bairro in enumerate(bairros):
            lat_base, lon_base = BAIRROS_SJP.get(bairro, (LATITUDE_SJP, LONGITUDE_SJP))
            # Variação de até ~500m
            latitudes[i] = lat_base + np.random.uniform(-0.005, 0.005)
            longitudes[i] = lon_base + np.random.uniform(-0.005, 0.005)
        
        return np.round(latitudes, 6), np.round(longitudes, 6)
    
    def calcular_preco_aluguel(
        self, 
        areas: np.ndarray, 
        quartos: np.ndarray,
        bairros: List[str],
        idade: np.ndarray,
        tipo_imovel: List[str],
        datas: List[datetime]
    ) -> np.ndarray:
        """
        Calcula preço de aluguel baseado em múltiplos fatores
        """
        n = len(areas)
        precos = np.zeros(n)
        
        for i in range(n):
            # Preço base por m²
            preco_base = areas[i] * self.config.preco_m2_aluguel_base
            
            # Fator do bairro
            fator_bairro = FATORES_BAIRRO.get(bairros[i], 1.0)
            
            # Fator por tipo de imóvel
            fatores_tipo = {
                'apartamento': 1.0,
                'casa': 0.95,
                'sobrado': 0.98,
                'kitnet': 1.05,
                'cobertura': 1.30
            }
            fator_tipo = fatores_tipo.get(tipo_imovel[i], 1.0)
            
            # Depreciação por idade (0.5% ao ano)
            fator_idade = max(0.7, 1 - (idade[i] * 0.005))
            
            # Fator temporal (valorização ao longo do tempo)
            anos_desde_inicio = (datas[i] - datetime(2023, 1, 1)).days / 365
            fator_temporal = 1 + (anos_desde_inicio * 0.05)
            
            # Prêmio por quartos extras
            fator_quartos = 1 + (quartos[i] - 2) * 0.05
            
            # Cálculo final com ruído
            preco_calculado = (preco_base * fator_bairro * fator_tipo * 
                              fator_idade * fator_temporal * fator_quartos)
            
            # Adiciona ruído gaussiano (±10%)
            ruido = np.random.normal(1, 0.10)
            precos[i] = preco_calculado * ruido
        
        return np.round(precos, 2)
    
    def calcular_preco_venda(
        self,
        areas: np.ndarray,
        precos_aluguel: np.ndarray,
        bairros: List[str],
        idade: np.ndarray
    ) -> np.ndarray:
        """
        Calcula preço de venda baseado no aluguel e fatores adicionais
        """
        n = len(areas)
        precos = np.zeros(n)
        
        for i in range(n):
            # Preço base por m²
            preco_base = areas[i] * self.config.preco_m2_venda_base
            
            # Fator do bairro
            fator_bairro = FATORES_BAIRRO.get(bairros[i], 1.0)
            
            # Depreciação mais acentuada para venda
            fator_idade = max(0.6, 1 - (idade[i] * 0.008))
            
            # Correlação com aluguel (Gross Rent Multiplier ~180)
            grm = np.random.uniform(150, 210)
            preco_pelo_aluguel = precos_aluguel[i] * grm
            
            # Média ponderada
            preco_calculado = (preco_base * fator_bairro * fator_idade * 0.6 + 
                              preco_pelo_aluguel * 0.4)
            
            # Ruído
            ruido = np.random.normal(1, 0.12)
            precos[i] = preco_calculado * ruido
        
        return np.round(precos, 2)
    
    def gerar_dataset(self) -> pd.DataFrame:
        """
        Gera dataset completo de dados estruturados
        
        Returns:
            DataFrame com todos os dados estruturados
        """
        n = self.config.n_amostras
        
        print(f"Gerando {n} amostras de dados estruturados...")
        
        # Gerar atributos básicos
        datas = self.gerar_datas(n)
        areas = self.gerar_areas(n)
        
        # Bairros ponderados pela população/densidade
        pesos_bairros = list(FATORES_BAIRRO.values())
        pesos_bairros = [p / sum(pesos_bairros) for p in pesos_bairros]
        bairros = np.random.choice(list(BAIRROS_SJP.keys()), n, p=pesos_bairros)
        
        # Tipo de imóvel
        tipos = np.random.choice(TIPOS_IMOVEIS, n, p=PESOS_TIPOS)
        
        # Atributos dependentes
        quartos = self.gerar_quartos(n, areas)
        banheiros = self.gerar_banheiros(n, quartos)
        vagas = self.gerar_vagas(n, tipos.tolist())
        idade = self.gerar_idade_imovel(n)
        andar = self.gerar_andar(n, tipos.tolist())
        latitudes, longitudes = self.gerar_coordenadas(bairros.tolist())
        
        # Preços
        precos_aluguel = self.calcular_preco_aluguel(
            areas, quartos, bairros.tolist(), idade, tipos.tolist(), datas
        )
        precos_venda = self.calcular_preco_venda(
            areas, precos_aluguel, bairros.tolist(), idade
        )
        
        # Atributos booleanos
        mobiliado = np.random.choice([True, False], n, p=[0.3, 0.7])
        aceita_pets = np.random.choice([True, False], n, p=[0.4, 0.6])
        condominio = np.random.choice([True, False], n, p=[0.6, 0.4])
        
        # Valor do condomínio
        valor_condominio = np.where(
            condominio,
            np.random.uniform(200, 1500, n) * (areas / 100),
            0
        )
        
        # Criar DataFrame
        df = pd.DataFrame({
            'id_imovel': range(1, n + 1),
            'data_anuncio': datas,
            'bairro': bairros,
            'tipo_imovel': tipos,
            'area_m2': areas,
            'quartos': quartos,
            'banheiros': banheiros,
            'vagas_garagem': vagas,
            'idade_anos': idade,
            'andar': andar,
            'latitude': latitudes,
            'longitude': longitudes,
            'mobiliado': mobiliado,
            'aceita_pets': aceita_pets,
            'condominio': condominio,
            'valor_condominio': np.round(valor_condominio, 2),
            'preco_aluguel': precos_aluguel,
            'preco_venda': precos_venda
        })
        
        # Adicionar colunas derivadas
        df['preco_m2_aluguel'] = np.round(df['preco_aluguel'] / df['area_m2'], 2)
        df['preco_m2_venda'] = np.round(df['preco_venda'] / df['area_m2'], 2)
        df['ano'] = pd.to_datetime(df['data_anuncio']).dt.year
        df['mes'] = pd.to_datetime(df['data_anuncio']).dt.month
        df['trimestre'] = pd.to_datetime(df['data_anuncio']).dt.quarter
        
        print(f"Dataset gerado com sucesso: {len(df)} registros, {len(df.columns)} colunas")
        
        return df


def gerar_dados_estruturados() -> pd.DataFrame:
    """Função wrapper para geração de dados"""
    gerador = GeradorDadosEstruturados()
    return gerador.gerar_dataset()


if __name__ == "__main__":
    print("=" * 60)
    print("Módulo 02: Geração de Dados Estruturados")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 60)
    
    df = gerar_dados_estruturados()
    
    print("\nEstatísticas descritivas:")
    print(df.describe())
    
    print("\nDistribuição por bairro (top 10):")
    print(df['bairro'].value_counts().head(10))
    
    print("\nDistribuição por tipo de imóvel:")
    print(df['tipo_imovel'].value_counts())
    
    print("\nPreços médios de aluguel por bairro:")
    print(df.groupby('bairro')['preco_aluguel'].mean().sort_values(ascending=False).head(10))
