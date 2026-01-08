"""
Módulo 11: Modelo Ensemble (Stacking)
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from modelo_lightgbm import ModeloLightGBM
from modelo_xgboost import ModeloXGBoost
from modelo_deep_learning import ModeloDeepLearning

class ModeloEnsemble:
    """Stacking de LightGBM + XGBoost + Deep Learning"""
    
    def __init__(self, pesos=None):
        self.modelo_lgb = ModeloLightGBM()
        self.modelo_xgb = ModeloXGBoost()
        self.modelo_dl = ModeloDeepLearning()
        self.meta_learner = Ridge(alpha=1.0)
        self.pesos = pesos or [0.4, 0.4, 0.2]  # LGB, XGB, DL
        self.modelos_treinados = False
    
    def treinar(self, X_treino, y_treino, X_val=None, y_val=None):
        print("\n" + "=" * 50)
        print("TREINANDO ENSEMBLE - Autor: Luiz Tiago Wilcke")
        print("=" * 50)
        
        # Treinar modelos base
        print("\n[1/4] Treinando LightGBM...")
        self.modelo_lgb.treinar(X_treino, y_treino, X_val, y_val)
        
        print("\n[2/4] Treinando XGBoost...")
        self.modelo_xgb.treinar(X_treino, y_treino, X_val, y_val)
        
        print("\n[3/4] Treinando Deep Learning...")
        self.modelo_dl.treinar(X_treino, y_treino, X_val, y_val)
        
        # Criar meta-features
        print("\n[4/4] Treinando Meta-Learner...")
        pred_lgb = self.modelo_lgb.prever(X_treino)
        pred_xgb = self.modelo_xgb.prever(X_treino)
        pred_dl = self.modelo_dl.prever(X_treino)
        
        meta_X = np.column_stack([pred_lgb, pred_xgb, pred_dl])
        self.meta_learner.fit(meta_X, y_treino)
        
        self.modelos_treinados = True
        print("\n✓ Ensemble treinado com sucesso!")
        return self
    
    def prever(self, X, metodo='stacking'):
        if not self.modelos_treinados:
            raise ValueError("Modelos não treinados!")
        
        pred_lgb = self.modelo_lgb.prever(X)
        pred_xgb = self.modelo_xgb.prever(X)
        pred_dl = self.modelo_dl.prever(X)
        
        if metodo == 'stacking':
            meta_X = np.column_stack([pred_lgb, pred_xgb, pred_dl])
            return self.meta_learner.predict(meta_X)
        elif metodo == 'media_ponderada':
            return (self.pesos[0] * pred_lgb + 
                    self.pesos[1] * pred_xgb + 
                    self.pesos[2] * pred_dl)
        else:  # media simples
            return (pred_lgb + pred_xgb + pred_dl) / 3
    
    def avaliar(self, X, y_real, metodo='stacking'):
        y_pred = self.prever(X, metodo)
        return {
            'mae': mean_absolute_error(y_real, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_real, y_pred)),
            'r2': r2_score(y_real, y_pred),
            'mape': np.mean(np.abs((y_real - y_pred) / y_real)) * 100
        }
    
    def obter_importancia_features(self):
        """Combina importância de features dos modelos base"""
        imp_lgb = self.modelo_lgb.feature_importance.set_index('feature')['importance']
        imp_xgb = self.modelo_xgb.feature_importance.set_index('feature')['importance']
        
        # Normalizar e combinar
        imp_lgb_norm = imp_lgb / imp_lgb.sum()
        imp_xgb_norm = imp_xgb / imp_xgb.sum()
        
        imp_combinada = (imp_lgb_norm * 0.5 + imp_xgb_norm * 0.5).sort_values(ascending=False)
        return imp_combinada.reset_index()

def criar_modelo_ensemble():
    return ModeloEnsemble()

if __name__ == "__main__":
    print("Módulo 11: Ensemble - Autor: Luiz Tiago Wilcke")
