"""
Módulo 03: Processamento NLP
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from typing import List, Tuple
import re
from collections import Counter
import random

ADJETIVOS_POSITIVOS = ['amplo', 'espaçoso', 'moderno', 'reformado', 'novo', 'excelente',
    'luxuoso', 'aconchegante', 'iluminado', 'ventilado', 'silencioso', 'seguro']
ADJETIVOS_NEGATIVOS = ['necessita reforma', 'antigo', 'para investidor', 'oportunidade']
COMODIDADES = ['piscina', 'churrasqueira', 'playground', 'academia', 'salão de festas',
    'portaria 24h', 'elevador', 'ar condicionado', 'sacada', 'varanda gourmet', 'suíte']

class GeradorDescricoes:
    def __init__(self, seed=42):
        random.seed(seed)
    
    def gerar_descricao(self, tipo, bairro, area, quartos, banheiros, vagas, sent='positivo'):
        adj = random.choice(ADJETIVOS_POSITIVOS if sent == 'positivo' else ADJETIVOS_NEGATIVOS)
        comod = random.sample(COMODIDADES, min(3, len(COMODIDADES)))
        return f"{tipo.capitalize()} {adj} no {bairro}. {area:.0f}m², {quartos} quarto(s). Conta com {', '.join(comod)}."
    
    def gerar_batch(self, df):
        return [self.gerar_descricao(r['tipo_imovel'], r['bairro'], r['area_m2'], 
                r['quartos'], r['banheiros'], r['vagas_garagem']) for _, r in df.iterrows()]

class ProcessadorNLP:
    def __init__(self):
        self.stopwords = {'a','o','e','de','da','do','em','para','com','que','um','uma'}
    
    def calcular_sentimento(self, texto):
        texto_lower = texto.lower()
        pos = sum(1 for adj in ADJETIVOS_POSITIVOS if adj in texto_lower)
        neg = sum(1 for adj in ADJETIVOS_NEGATIVOS if adj in texto_lower)
        return (pos - neg) / max(pos + neg, 1)
    
    def extrair_features(self, descricoes):
        features = {'comprimento': [], 'sentimento': [], 'num_comodidades': []}
        for texto in descricoes:
            features['comprimento'].append(len(texto))
            features['sentimento'].append(self.calcular_sentimento(texto))
            features['num_comodidades'].append(sum(1 for c in COMODIDADES if c in texto.lower()))
        return pd.DataFrame(features)

def gerar_dados_nlp(df):
    gerador = GeradorDescricoes()
    descricoes = gerador.gerar_batch(df)
    processador = ProcessadorNLP()
    df_features = processador.extrair_features(descricoes)
    df_features['descricao'] = descricoes
    return df_features

if __name__ == "__main__":
    print("Módulo 03: NLP - Autor: Luiz Tiago Wilcke")
