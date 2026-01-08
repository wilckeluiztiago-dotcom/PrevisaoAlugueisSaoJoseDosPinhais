"""
Módulo 01: Configuração Global
Sistema de Previsão de Preços Imobiliários - São José dos Pinhais (SJP)
Autor: Luiz Tiago Wilcke
Data: Janeiro 2026
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from datetime import datetime

# =============================================================================
# CONSTANTES GEOGRÁFICAS DE SÃO JOSÉ DOS PINHAIS
# =============================================================================

# Coordenadas centrais de SJP
LATITUDE_SJP = -25.5304
LONGITUDE_SJP = -49.2067

# Bairros principais de SJP com coordenadas aproximadas
BAIRROS_SJP: Dict[str, Tuple[float, float]] = {
    'Centro': (-25.5304, -49.2067),
    'Afonso Pena': (-25.5181, -49.1856),
    'Cidade Jardim': (-25.5423, -49.2234),
    'Costeira': (-25.5512, -49.2145),
    'São Marcos': (-25.5634, -49.2312),
    'Águas Belas': (-25.5178, -49.2289),
    'Aristocrata': (-25.5067, -49.2134),
    'Boneca do Iguaçu': (-25.5789, -49.2456),
    'Borda do Campo': (-25.4923, -49.1978),
    'Campo Largo da Roseira': (-25.5856, -49.2678),
    'Colônia Rio Grande': (-25.6012, -49.2534),
    'Cruzeiro': (-25.5234, -49.2189),
    'Del Rey': (-25.5345, -49.1923),
    'Doms Bosco': (-25.5189, -49.2345),
    'Guatupê': (-25.4856, -49.2123),
    'Iná': (-25.5567, -49.1867),
    'Independência': (-25.5412, -49.2078),
    'Itália': (-25.5289, -49.1789),
    'Jardim Ipê': (-25.5478, -49.2267),
    'Ouro Fino': (-25.5145, -49.2412),
    'Pedro Moro': (-25.5378, -49.2156),
    'Quissisana': (-25.5623, -49.2189),
    'Rio Pequeno': (-25.5734, -49.1945),
    'Roseira': (-25.5867, -49.2789),
    'São Cristóvão': (-25.5234, -49.2034),
    'São Pedro': (-25.5456, -49.2312),
    'Zaniolo': (-25.5167, -49.1923)
}

# =============================================================================
# PONTOS DE INTERESSE (POIs)
# =============================================================================

@dataclass
class PontoDeInteresse:
    """Representa um ponto de interesse em SJP"""
    nome: str
    latitude: float
    longitude: float
    tipo: str
    impacto_preco: float  # -1 a 1 (negativo = desvaloriza)

PONTOS_INTERESSE: List[PontoDeInteresse] = [
    # Aeroporto
    PontoDeInteresse("Aeroporto Afonso Pena", -25.5328, -49.1756, "aeroporto", -0.15),
    
    # Polo Automotivo
    PontoDeInteresse("Audi/VW", -25.4789, -49.2234, "industria", 0.10),
    PontoDeInteresse("Renault", -25.4923, -49.2056, "industria", 0.10),
    PontoDeInteresse("Nissan", -25.5012, -49.1989, "industria", 0.08),
    
    # Logística
    PontoDeInteresse("Centro de Distribuição Mercado Livre", -25.5234, -49.1678, "logistica", 0.05),
    PontoDeInteresse("Terminal Intermodal", -25.5156, -49.1823, "logistica", 0.03),
    
    # Shopping e Comércio
    PontoDeInteresse("Shopping São José", -25.5312, -49.2089, "comercio", 0.12),
    PontoDeInteresse("Centro Comercial", -25.5304, -49.2067, "comercio", 0.10),
    
    # Saúde
    PontoDeInteresse("Hospital São José", -25.5289, -49.2034, "saude", 0.08),
    PontoDeInteresse("UPA 24h Centro", -25.5312, -49.2078, "saude", 0.05),
    
    # Educação
    PontoDeInteresse("UFPR - Campus SJP", -25.5234, -49.1956, "educacao", 0.12),
    PontoDeInteresse("IFPR - Campus SJP", -25.5178, -49.2012, "educacao", 0.10),
    
    # Rodovias
    PontoDeInteresse("Acesso BR-376", -25.5456, -49.1678, "rodovia", 0.05),
    PontoDeInteresse("Contorno Sul", -25.5678, -49.2234, "rodovia", 0.03),
]

# =============================================================================
# CONFIGURAÇÕES DE MODELAGEM
# =============================================================================

@dataclass
class ConfiguracaoModelo:
    """Configurações para os modelos de ML"""
    random_state: int = 42
    test_size: float = 0.2
    validation_size: float = 0.1
    cv_folds: int = 5
    
    # LightGBM
    lgb_params: Dict = field(default_factory=lambda: {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'n_estimators': 500,
        'early_stopping_rounds': 50
    })
    
    # XGBoost
    xgb_params: Dict = field(default_factory=lambda: {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'n_estimators': 500,
        'early_stopping_rounds': 50,
        'random_state': 42
    })
    
    # Deep Learning
    dl_params: Dict = field(default_factory=lambda: {
        'hidden_layers': [128, 64, 32],
        'dropout_rate': 0.3,
        'learning_rate': 0.001,
        'epochs': 100,
        'batch_size': 32,
        'patience': 15
    })

# =============================================================================
# CONFIGURAÇÕES DE DADOS
# =============================================================================

@dataclass 
class ConfiguracaoDados:
    """Configurações para geração de dados sintéticos"""
    n_amostras: int = 5000
    data_inicio: str = "2023-01-01"
    data_fim: str = "2025-12-31"
    
    # Ranges de valores
    area_min: float = 30.0
    area_max: float = 500.0
    quartos_min: int = 1
    quartos_max: int = 5
    vagas_min: int = 0
    vagas_max: int = 4
    
    # Preços base por m² (R$) - referência SJP 2025
    preco_m2_aluguel_base: float = 35.0  # R$/m² mensal
    preco_m2_venda_base: float = 6500.0  # R$/m² venda

# =============================================================================
# CONFIGURAÇÕES DE PREVISÃO
# =============================================================================

@dataclass
class ConfiguracaoPrevisao:
    """Configurações para projeção futura"""
    meses_previsao: int = 18  # Jan/2026 a Jul/2027
    data_base: str = "2026-01-01"
    
    # Fatores de crescimento estimados para SJP
    taxa_valorizacao_anual: float = 0.08  # 8% ao ano
    taxa_inflacao_anual: float = 0.045  # 4.5% ao ano
    
    # Impacto da expansão do aeroporto (3ª pista)
    fator_expansao_aeroporto: float = 0.12  # +12% valorização
    
    # Impacto do polo automotivo
    fator_polo_automotivo: float = 0.05  # +5% demanda

# =============================================================================
# CAMINHOS DO SISTEMA
# =============================================================================

DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))
DIRETORIO_GRAFICOS = os.path.join(DIRETORIO_BASE, "graficos")
DIRETORIO_DADOS = os.path.join(DIRETORIO_BASE, "dados")
DIRETORIO_MODELOS = os.path.join(DIRETORIO_BASE, "modelos")

# Criar diretórios se não existirem
for diretorio in [DIRETORIO_GRAFICOS, DIRETORIO_DADOS, DIRETORIO_MODELOS]:
    os.makedirs(diretorio, exist_ok=True)

# =============================================================================
# INSTÂNCIAS GLOBAIS
# =============================================================================

config_modelo = ConfiguracaoModelo()
config_dados = ConfiguracaoDados()
config_previsao = ConfiguracaoPrevisao()

# =============================================================================
# FUNÇÕES UTILITÁRIAS
# =============================================================================

def calcular_distancia_haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calcula a distância em km entre dois pontos usando a fórmula de Haversine
    
    Args:
        lat1, lon1: Coordenadas do primeiro ponto
        lat2, lon2: Coordenadas do segundo ponto
    
    Returns:
        Distância em quilômetros
    """
    import math
    
    R = 6371  # Raio da Terra em km
    
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    a = (math.sin(delta_lat / 2) ** 2 + 
         math.cos(lat1_rad) * math.cos(lat2_rad) * 
         math.sin(delta_lon / 2) ** 2)
    
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    return R * c

def obter_data_atual() -> datetime:
    """Retorna a data atual para referência"""
    return datetime(2026, 1, 8)

if __name__ == "__main__":
    print("=" * 60)
    print("Sistema de Previsão de Preços - São José dos Pinhais")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 60)
    print(f"\nBairros configurados: {len(BAIRROS_SJP)}")
    print(f"Pontos de interesse: {len(PONTOS_INTERESSE)}")
    print(f"Amostras a gerar: {config_dados.n_amostras}")
    print(f"Meses de previsão: {config_previsao.meses_previsao}")
