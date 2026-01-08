"""
Módulo 07: Pré-processamento de Dados
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List

class Preprocessador:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler_num = StandardScaler()
        self.scaler_target = MinMaxScaler()
        self.encoders = {}
        self.colunas_numericas = []
        self.colunas_categoricas = []
        self.colunas_features = []
        
    def identificar_colunas(self, df):
        excluir = ['id_imovel', 'data_anuncio', 'preco_aluguel', 'preco_venda', 
                   'descricao', 'latitude', 'longitude']
        
        self.colunas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
        self.colunas_numericas = [c for c in self.colunas_numericas if c not in excluir]
        
        self.colunas_categoricas = df.select_dtypes(include=['object', 'category']).columns.tolist()
        self.colunas_categoricas = [c for c in self.colunas_categoricas if c not in excluir]
        
        self.colunas_features = self.colunas_numericas + [f"{c}_encoded" for c in self.colunas_categoricas]
    
    def tratar_valores_ausentes(self, df):
        df_limpo = df.copy()
        for col in self.colunas_numericas:
            if col in df_limpo.columns:
                df_limpo[col] = df_limpo[col].fillna(df_limpo[col].median())
        for col in self.colunas_categoricas:
            if col in df_limpo.columns:
                df_limpo[col] = df_limpo[col].fillna(df_limpo[col].mode()[0])
        return df_limpo
    
    def codificar_categoricas(self, df, treino=True):
        df_encoded = df.copy()
        for col in self.colunas_categoricas:
            if col in df.columns:
                if treino:
                    self.encoders[col] = LabelEncoder()
                    df_encoded[f"{col}_encoded"] = self.encoders[col].fit_transform(df[col].astype(str))
                else:
                    df_encoded[f"{col}_encoded"] = self.encoders[col].transform(df[col].astype(str))
        return df_encoded
    
    def normalizar(self, df, treino=True):
        df_norm = df.copy()
        cols_para_normalizar = [c for c in self.colunas_numericas if c in df.columns]
        
        if treino:
            df_norm[cols_para_normalizar] = self.scaler_num.fit_transform(df[cols_para_normalizar])
        else:
            df_norm[cols_para_normalizar] = self.scaler_num.transform(df[cols_para_normalizar])
        return df_norm
    
    def dividir_dados(self, df, target_col='preco_aluguel', test_size=0.2, val_size=0.1):
        self.identificar_colunas(df)
        df_limpo = self.tratar_valores_ausentes(df)
        df_encoded = self.codificar_categoricas(df_limpo, treino=True)
        
        feature_cols = [c for c in self.colunas_features if c in df_encoded.columns]
        X = df_encoded[feature_cols]
        y = df_encoded[target_col]
        
        # Split treino/temp
        X_treino, X_temp, y_treino, y_temp = train_test_split(
            X, y, test_size=test_size + val_size, random_state=self.random_state
        )
        
        # Split validação/teste
        val_ratio = val_size / (test_size + val_size)
        X_val, X_teste, y_val, y_teste = train_test_split(
            X_temp, y_temp, test_size=1-val_ratio, random_state=self.random_state
        )
        
        # Normalizar
        X_treino_norm = self.normalizar(X_treino, treino=True)
        X_val_norm = self.normalizar(X_val, treino=False)
        X_teste_norm = self.normalizar(X_teste, treino=False)
        
        print(f"✓ Treino: {len(X_treino)} | Validação: {len(X_val)} | Teste: {len(X_teste)}")
        
        return {
            'X_treino': X_treino_norm, 'y_treino': y_treino,
            'X_val': X_val_norm, 'y_val': y_val,
            'X_teste': X_teste_norm, 'y_teste': y_teste,
            'feature_names': feature_cols
        }

def preprocessar_dados(df, target='preco_aluguel'):
    preprocessador = Preprocessador()
    return preprocessador.dividir_dados(df, target)

if __name__ == "__main__":
    print("Módulo 07: Pré-processamento - Autor: Luiz Tiago Wilcke")
