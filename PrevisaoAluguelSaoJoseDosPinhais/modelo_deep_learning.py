"""
Módulo 10: Modelo Deep Learning para Relações Espaciais
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    import torch.nn as nn
    TORCH_DISPONIVEL = True
except ImportError:
    TORCH_DISPONIVEL = False

class RedeNeuralEspacial(nn.Module if TORCH_DISPONIVEL else object):
    """MLP para capturar relações espaciais complexas"""
    
    def __init__(self, n_features, hidden_layers=[128, 64, 32]):
        if TORCH_DISPONIVEL:
            super().__init__()
            layers = []
            prev_size = n_features
            
            for h in hidden_layers:
                layers.append(nn.Linear(prev_size, h))
                layers.append(nn.ReLU())
                layers.append(nn.BatchNorm1d(h))
                layers.append(nn.Dropout(0.3))
                prev_size = h
            
            layers.append(nn.Linear(prev_size, 1))
            self.rede = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.rede(x).squeeze()

class ModeloDeepLearning:
    def __init__(self, hidden_layers=[128, 64, 32], lr=0.001, epochs=100, batch_size=32):
        self.hidden_layers = hidden_layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.modelo = None
        self.historico = {'loss_treino': [], 'loss_val': []}
        self.scaler_y = None
    
    def treinar(self, X_treino, y_treino, X_val=None, y_val=None):
        if not TORCH_DISPONIVEL:
            print("⚠ PyTorch não disponível. Usando fallback MLP.")
            return self._treinar_fallback(X_treino, y_treino)
        
        # Converter para tensores
        X_t = torch.FloatTensor(X_treino.values)
        y_t = torch.FloatTensor(y_treino.values)
        
        self.modelo = RedeNeuralEspacial(X_treino.shape[1], self.hidden_layers)
        optimizer = torch.optim.Adam(self.modelo.parameters(), lr=self.lr)
        criterio = nn.MSELoss()
        
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        melhor_loss = float('inf')
        paciencia = 15
        contador_paciencia = 0
        
        for epoch in range(self.epochs):
            self.modelo.train()
            loss_epoch = 0
            
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                pred = self.modelo(X_batch)
                loss = criterio(pred, y_batch)
                loss.backward()
                optimizer.step()
                loss_epoch += loss.item()
            
            loss_epoch /= len(loader)
            self.historico['loss_treino'].append(loss_epoch)
            
            # Validação
            if X_val is not None:
                self.modelo.eval()
                with torch.no_grad():
                    X_v = torch.FloatTensor(X_val.values)
                    y_v = torch.FloatTensor(y_val.values)
                    loss_val = criterio(self.modelo(X_v), y_v).item()
                    self.historico['loss_val'].append(loss_val)
                    
                    if loss_val < melhor_loss:
                        melhor_loss = loss_val
                        contador_paciencia = 0
                    else:
                        contador_paciencia += 1
                        if contador_paciencia >= paciencia:
                            print(f"✓ Early stopping na época {epoch}")
                            break
        
        print("✓ Deep Learning treinado com sucesso")
        return self
    
    def _treinar_fallback(self, X_treino, y_treino):
        from sklearn.neural_network import MLPRegressor
        self.modelo = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
        self.modelo.fit(X_treino, y_treino)
        return self
    
    def prever(self, X):
        if TORCH_DISPONIVEL and isinstance(self.modelo, nn.Module):
            self.modelo.eval()
            with torch.no_grad():
                X_t = torch.FloatTensor(X.values)
                return self.modelo(X_t).numpy()
        else:
            return self.modelo.predict(X)
    
    def avaliar(self, X, y_real):
        y_pred = self.prever(X)
        return {
            'mae': mean_absolute_error(y_real, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_real, y_pred)),
            'r2': r2_score(y_real, y_pred),
            'mape': np.mean(np.abs((y_real - y_pred) / y_real)) * 100
        }

def criar_modelo_deep_learning():
    return ModeloDeepLearning()

if __name__ == "__main__":
    print("Módulo 10: Deep Learning - Autor: Luiz Tiago Wilcke")
    print(f"PyTorch disponível: {TORCH_DISPONIVEL}")
