"""
Módulo 08: Modelo LightGBM
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

try:
    import lightgbm as lgb
    LIGHTGBM_DISPONIVEL = True
except ImportError:
    LIGHTGBM_DISPONIVEL = False

class ModeloLightGBM:
    def __init__(self, params=None):
        self.params = params or {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'n_estimators': 300,
            'random_state': 42
        }
        self.modelo = None
        self.feature_importance = None
    
    def treinar(self, X_treino, y_treino, X_val=None, y_val=None):
        if not LIGHTGBM_DISPONIVEL:
            print("⚠ LightGBM não disponível. Usando fallback.")
            return self._treinar_fallback(X_treino, y_treino)
        
        callbacks = []
        if X_val is not None:
            callbacks = [lgb.early_stopping(50, verbose=False)]
        
        self.modelo = lgb.LGBMRegressor(**self.params)
        
        if X_val is not None:
            self.modelo.fit(
                X_treino, y_treino,
                eval_set=[(X_val, y_val)],
                callbacks=callbacks
            )
        else:
            self.modelo.fit(X_treino, y_treino)
        
        self.feature_importance = pd.DataFrame({
            'feature': X_treino.columns,
            'importance': self.modelo.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("✓ LightGBM treinado com sucesso")
        return self
    
    def _treinar_fallback(self, X_treino, y_treino):
        from sklearn.ensemble import GradientBoostingRegressor
        self.modelo = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.modelo.fit(X_treino, y_treino)
        self.feature_importance = pd.DataFrame({
            'feature': X_treino.columns,
            'importance': self.modelo.feature_importances_
        }).sort_values('importance', ascending=False)
        return self
    
    def prever(self, X):
        return self.modelo.predict(X)
    
    def avaliar(self, X, y_real):
        y_pred = self.prever(X)
        return {
            'mae': mean_absolute_error(y_real, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_real, y_pred)),
            'r2': r2_score(y_real, y_pred),
            'mape': np.mean(np.abs((y_real - y_pred) / y_real)) * 100
        }

def criar_modelo_lightgbm():
    return ModeloLightGBM()

if __name__ == "__main__":
    print("Módulo 08: LightGBM - Autor: Luiz Tiago Wilcke")
    print(f"LightGBM disponível: {LIGHTGBM_DISPONIVEL}")
