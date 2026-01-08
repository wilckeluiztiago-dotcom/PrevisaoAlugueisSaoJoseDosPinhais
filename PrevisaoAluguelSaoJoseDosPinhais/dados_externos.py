"""
Módulo 04: Dados Externos (POIs, Distâncias, Zoneamento)
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from configuracao import PONTOS_INTERESSE, BAIRROS_SJP, calcular_distancia_haversine

# Dados reais de SJP - Zoneamento Plano Diretor 2024
ZONEAMENTO_BAIRROS = {
    'Centro': 'ZC1', 'Afonso Pena': 'ZR2', 'Cidade Jardim': 'ZR1',
    'Costeira': 'ZR2', 'São Marcos': 'ZR3', 'Águas Belas': 'ZR1',
    'Aristocrata': 'ZR1', 'Guatupê': 'ZI', 'Borda do Campo': 'ZI',
    'Colônia Rio Grande': 'ZR3', 'Del Rey': 'ZR2', 'Ouro Fino': 'ZR1'
}

# Índice de ruído aeroportuário (dados aproximados INFRAERO)
INDICE_RUIDO = {
    'Afonso Pena': 8.5, 'Guatupê': 7.2, 'Borda do Campo': 6.8,
    'Centro': 4.5, 'Cidade Jardim': 3.2, 'São Marcos': 2.5
}

class GeradorDadosExternos:
    def __init__(self):
        self.pois = PONTOS_INTERESSE
        
    def calcular_distancia_poi(self, lat, lon, tipo_poi):
        pois_tipo = [p for p in self.pois if p.tipo == tipo_poi]
        if not pois_tipo:
            return 99.0
        return min(calcular_distancia_haversine(lat, lon, p.latitude, p.longitude) for p in pois_tipo)
    
    def calcular_impacto_ruido(self, bairro, dist_aeroporto):
        ruido_base = INDICE_RUIDO.get(bairro, 3.0)
        fator_dist = max(0, 1 - dist_aeroporto / 15)
        return round(ruido_base * fator_dist + np.random.normal(0, 0.3), 2)
    
    def obter_zoneamento(self, bairro):
        return ZONEAMENTO_BAIRROS.get(bairro, 'ZR2')
    
    def gerar_features_externas(self, df):
        n = len(df)
        features = {
            'dist_aeroporto_km': np.zeros(n), 'dist_polo_automotivo_km': np.zeros(n),
            'dist_centro_curitiba_km': np.zeros(n), 'dist_shopping_km': np.zeros(n),
            'dist_hospital_km': np.zeros(n), 'dist_universidade_km': np.zeros(n),
            'dist_br376_km': np.zeros(n), 'impacto_ruido': np.zeros(n),
            'zoneamento': [], 'zona_industrial': np.zeros(n, dtype=bool)
        }
        
        # Coordenadas centro de Curitiba
        LAT_CTB, LON_CTB = -25.4284, -49.2733
        
        for i, row in df.iterrows():
            lat, lon = row['latitude'], row['longitude']
            bairro = row['bairro']
            
            features['dist_aeroporto_km'][i] = self.calcular_distancia_poi(lat, lon, 'aeroporto')
            features['dist_polo_automotivo_km'][i] = self.calcular_distancia_poi(lat, lon, 'industria')
            features['dist_shopping_km'][i] = self.calcular_distancia_poi(lat, lon, 'comercio')
            features['dist_hospital_km'][i] = self.calcular_distancia_poi(lat, lon, 'saude')
            features['dist_universidade_km'][i] = self.calcular_distancia_poi(lat, lon, 'educacao')
            features['dist_br376_km'][i] = self.calcular_distancia_poi(lat, lon, 'rodovia')
            features['dist_centro_curitiba_km'][i] = calcular_distancia_haversine(lat, lon, LAT_CTB, LON_CTB)
            features['impacto_ruido'][i] = self.calcular_impacto_ruido(bairro, features['dist_aeroporto_km'][i])
            features['zoneamento'].append(self.obter_zoneamento(bairro))
            features['zona_industrial'][i] = features['zoneamento'][-1] == 'ZI'
        
        return pd.DataFrame(features)

def gerar_dados_externos(df):
    gerador = GeradorDadosExternos()
    return gerador.gerar_features_externas(df)

if __name__ == "__main__":
    print("Módulo 04: Dados Externos - Autor: Luiz Tiago Wilcke")
