"""
Módulo 06: Features Específicas de São José dos Pinhais
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from configuracao import config_previsao

# Dados reais de valorização por bairro (estimativa 2023-2025)
VALORIZACAO_HISTORICA = {
    'Centro': 0.12, 'Afonso Pena': 0.09, 'Cidade Jardim': 0.15,
    'Aristocrata': 0.14, 'Ouro Fino': 0.13, 'Águas Belas': 0.11,
    'Del Rey': 0.10, 'Guatupê': 0.06, 'São Marcos': 0.08,
    'Costeira': 0.09, 'Cruzeiro': 0.10, 'Independência': 0.09
}

# Densidade de serviços por bairro (aproximado)
DENSIDADE_SERVICOS = {
    'Centro': 9.5, 'Afonso Pena': 7.2, 'Cidade Jardim': 6.8,
    'Aristocrata': 6.5, 'Ouro Fino': 5.8, 'Del Rey': 5.5,
    'Águas Belas': 5.2, 'São Marcos': 4.5, 'Costeira': 4.8
}

class GeradorFeaturesSJP:
    """Gera as 10 features competitivas específicas para SJP"""
    
    def __init__(self):
        self.config = config_previsao
    
    def gerar_features(self, df, df_externo):
        n = len(df)
        features = pd.DataFrame()
        
        # 1. Proximidade ao aeroporto (já em df_externo)
        features['prox_aeroporto_km'] = df_externo['dist_aeroporto_km']
        
        # 2. Impacto de ruído aeroportuário
        features['impacto_ruido_aeroportuario'] = df_externo['impacto_ruido']
        
        # 3. Proximidade ao polo automotivo
        features['prox_polo_automotivo_km'] = df_externo['dist_polo_automotivo_km']
        
        # 4. Zona logística/industrial
        features['zona_logistica_industrial'] = df_externo['zona_industrial'].astype(int)
        
        # 5. Distância a Curitiba Centro
        features['dist_curitiba_centro_km'] = df_externo['dist_centro_curitiba_km']
        
        # 6. Acesso a BR-376/Contorno
        features['acesso_br376_contorno'] = (df_externo['dist_br376_km'] < 3).astype(int)
        
        # 7. Zona do Plano Diretor (encoded)
        zona_map = {'ZC1': 5, 'ZC2': 4, 'ZR1': 3, 'ZR2': 2, 'ZR3': 1, 'ZI': 0}
        features['zona_plano_diretor'] = df_externo['zoneamento'].map(zona_map).fillna(2)
        
        # 8. Índice de valorização histórica do bairro
        features['indice_valorizacao_bairro'] = df['bairro'].map(VALORIZACAO_HISTORICA).fillna(0.08)
        
        # 9. Densidade de serviços em 500m
        features['densidade_servicos_500m'] = df['bairro'].map(DENSIDADE_SERVICOS).fillna(4.0)
        
        # 10. Potencial de expansão do aeroporto (3ª pista)
        # Imóveis próximos ao aeroporto têm potencial de valorização com expansão
        dist_aero = df_externo['dist_aeroporto_km']
        features['potencial_expansao_aeroporto'] = np.where(
            (dist_aero > 3) & (dist_aero < 10),  # Sweet spot: não muito perto (ruído), não muito longe
            1 + self.config.fator_expansao_aeroporto * (1 - dist_aero / 10),
            1.0
        )
        
        # Features derivadas adicionais
        features['score_localizacao'] = (
            (10 - features['dist_curitiba_centro_km'].clip(0, 30) / 3) * 0.3 +
            features['zona_plano_diretor'] * 0.3 +
            features['densidade_servicos_500m'] * 0.2 +
            features['indice_valorizacao_bairro'] * 100 * 0.2
        )
        
        features['score_investimento'] = (
            features['potencial_expansao_aeroporto'] * 0.4 +
            features['indice_valorizacao_bairro'] * 10 * 0.3 +
            (1 - features['impacto_ruido_aeroportuario'] / 10) * 0.3
        )
        
        print(f"✓ 10 features específicas de SJP geradas + 2 scores derivados")
        return features

def gerar_features_sjp(df, df_externo):
    gerador = GeradorFeaturesSJP()
    return gerador.gerar_features(df, df_externo)

if __name__ == "__main__":
    print("Módulo 06: Features SJP - Autor: Luiz Tiago Wilcke")
    print("\n10 Features Competitivas:")
    print("1. prox_aeroporto_km")
    print("2. impacto_ruido_aeroportuario")
    print("3. prox_polo_automotivo_km")
    print("4. zona_logistica_industrial")
    print("5. dist_curitiba_centro_km")
    print("6. acesso_br376_contorno")
    print("7. zona_plano_diretor")
    print("8. indice_valorizacao_bairro")
    print("9. densidade_servicos_500m")
    print("10. potencial_expansao_aeroporto")
