"""
Módulo 09: Modelo XGBoost
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_DISPONIVEL = True
except ImportError:
    XGBOOST_DISPONIVEL = False

class ModeloXGBoost:
    def __init__(self, params=None):
        self.params = params or {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'n_estimators': 300,
            'random_state': 42,
            'verbosity': 0
        }
        self.modelo = None
        self.feature_importance = None
    
    def treinar(self, X_treino, y_treino, X_val=None, y_val=None):
        if not XGBOOST_DISPONIVEL:
            print("⚠ XGBoost não disponível. Usando fallback.")
            return self._treinar_fallback(X_treino, y_treino)
        
        self.modelo = xgb.XGBRegressor(**self.params)
        
        if X_val is not None:
            self.modelo.fit(
                X_treino, y_treino,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.modelo.fit(X_treino, y_treino)
        
        self.feature_importance = pd.DataFrame({
            'feature': X_treino.columns,
            'importance': self.modelo.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("✓ XGBoost treinado com sucesso")
        return self
    
    def _treinar_fallback(self, X_treino, y_treino):
        from sklearn.ensemble import RandomForestRegressor
        self.modelo = RandomForestRegressor(n_estimators=100, random_state=42)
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

def criar_modelo_xgboost():
    return ModeloXGBoost()

if __name__ == "__main__":
    print("Módulo 09: XGBoost - Autor: Luiz Tiago Wilcke")
    print(f"XGBoost disponível: {XGBOOST_DISPONIVEL}")
