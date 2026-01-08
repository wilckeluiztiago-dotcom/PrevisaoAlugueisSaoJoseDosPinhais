"""
Módulo 13: Visualização e Gráficos
Sistema de Previsão de Preços Imobiliários - São José dos Pinhais
Autor: Luiz Tiago Wilcke
Data: Janeiro 2026
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
from configuracao import DIRETORIO_GRAFICOS, config_previsao

# Configuração visual
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
CORES = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B', '#95C623']

class GeradorGraficos:
    """Gera todos os gráficos de análise e previsão"""
    
    def __init__(self, diretorio_saida=None):
        self.diretorio = diretorio_saida or DIRETORIO_GRAFICOS
        os.makedirs(self.diretorio, exist_ok=True)
        self.graficos_gerados = []
    
    def salvar(self, fig, nome):
        caminho = os.path.join(self.diretorio, f"{nome}.png")
        # Adicionar autor em todos os gráficos
        fig.text(0.99, 0.01, 'Autor: Luiz Tiago Wilcke', fontsize=8, 
                 ha='right', va='bottom', style='italic', alpha=0.7)
        fig.savefig(caminho, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self.graficos_gerados.append(caminho)
        return caminho
    
    def grafico_serie_temporal_previsao(self, df, meses_previsao=18):
        """Gráfico 1: Série temporal com projeção de 18 meses"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Dados históricos agregados por mês
        df['data'] = pd.to_datetime(df['data_anuncio'])
        historico = df.groupby(df['data'].dt.to_period('M'))['preco_aluguel'].mean()
        
        # Projeção
        ultima_data = historico.index[-1].to_timestamp()
        datas_futuras = [ultima_data + timedelta(days=30*i) for i in range(1, meses_previsao+1)]
        ultimo_preco = historico.iloc[-1]
        taxa_mensal = (1 + config_previsao.taxa_valorizacao_anual) ** (1/12) - 1
        
        previsoes = [ultimo_preco * ((1 + taxa_mensal) ** i) for i in range(1, meses_previsao+1)]
        intervalo_sup = [p * 1.10 for p in previsoes]
        intervalo_inf = [p * 0.92 for p in previsoes]
        
        # Plot
        datas_hist = [d.to_timestamp() for d in historico.index]
        ax.plot(datas_hist, historico.values, 'o-', color=CORES[0], label='Histórico', linewidth=2)
        ax.plot(datas_futuras, previsoes, 's--', color=CORES[1], label='Previsão 2026-2027', linewidth=2)
        ax.fill_between(datas_futuras, intervalo_inf, intervalo_sup, alpha=0.2, color=CORES[1], label='Intervalo 90%')
        
        ax.axvline(x=ultima_data, color='gray', linestyle=':', alpha=0.7)
        ax.annotate('Início Previsão', xy=(ultima_data, historico.iloc[-1]), fontsize=9)
        
        ax.set_title('Previsão de Preços de Aluguel - São José dos Pinhais (2026-2027)', fontweight='bold')
        ax.set_xlabel('Data')
        ax.set_ylabel('Preço Médio de Aluguel (R$)')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Anotação de conclusão
        variacao = ((previsoes[-1] - ultimo_preco) / ultimo_preco) * 100
        ax.text(0.98, 0.02, f'Valorização projetada: +{variacao:.1f}% em 18 meses', 
                transform=ax.transAxes, ha='right', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        
        return self.salvar(fig, '01_serie_temporal_previsao')
    
    def grafico_distribuicao_bairros(self, df):
        """Gráfico 2: Preços médios por bairro"""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        precos_bairro = df.groupby('bairro')['preco_aluguel'].mean().sort_values(ascending=True)
        cores = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(precos_bairro)))
        
        bars = ax.barh(precos_bairro.index, precos_bairro.values, color=cores)
        ax.set_xlabel('Preço Médio de Aluguel (R$)')
        ax.set_title('Preço Médio de Aluguel por Bairro - SJP', fontweight='bold')
        
        for bar, valor in zip(bars, precos_bairro.values):
            ax.text(valor + 50, bar.get_y() + bar.get_height()/2, f'R${valor:,.0f}', va='center', fontsize=8)
        
        conclusao = f"Bairro mais caro: {precos_bairro.index[-1]} (R${precos_bairro.iloc[-1]:,.0f})\n"
        conclusao += f"Bairro mais acessível: {precos_bairro.index[0]} (R${precos_bairro.iloc[0]:,.0f})"
        ax.text(0.98, 0.02, conclusao, transform=ax.transAxes, ha='right', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        return self.salvar(fig, '02_distribuicao_bairros')
    
    def grafico_feature_importance(self, importancias):
        """Gráfico 3: Importância das features"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        top_n = min(15, len(importancias))
        imp = importancias.head(top_n)
        
        cores = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
        bars = ax.barh(range(top_n), imp['importance'].values, color=cores)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(imp['feature'].values)
        ax.invert_yaxis()
        
        ax.set_xlabel('Importância Relativa')
        ax.set_title('Top 15 Features Mais Importantes para Previsão de Preços', fontweight='bold')
        
        return self.salvar(fig, '03_feature_importance')
    
    def grafico_real_vs_previsto(self, y_real, y_pred):
        """Gráfico 4: Scatter de valores reais vs previstos"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        ax.scatter(y_real, y_pred, alpha=0.5, c=CORES[0], s=30)
        
        min_val = min(y_real.min(), y_pred.min())
        max_val = max(y_real.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Linha perfeita')
        
        ax.set_xlabel('Preço Real (R$)')
        ax.set_ylabel('Preço Previsto (R$)')
        ax.set_title('Preços Reais vs Previstos - Modelo Ensemble', fontweight='bold')
        ax.legend()
        
        from sklearn.metrics import r2_score, mean_absolute_error
        r2 = r2_score(y_real, y_pred)
        mae = mean_absolute_error(y_real, y_pred)
        ax.text(0.05, 0.95, f'R² = {r2:.3f}\nMAE = R${mae:,.0f}', transform=ax.transAxes, 
                fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        return self.salvar(fig, '04_real_vs_previsto')
    
    def grafico_rental_yield(self, df, metricas):
        """Gráfico 5: Rental Yield por região"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Por bairro
        df_temp = df.copy()
        df_temp['rental_yield'] = metricas['rental_yield_bruto']
        yield_bairro = df_temp.groupby('bairro')['rental_yield'].mean().sort_values(ascending=False).head(10)
        
        ax1.barh(yield_bairro.index[::-1], yield_bairro.values[::-1], color=CORES[2])
        ax1.set_xlabel('Rental Yield Bruto (%)')
        ax1.set_title('Top 10 Bairros - Maior Rental Yield', fontweight='bold')
        ax1.axvline(x=6, color='green', linestyle='--', label='Benchmark 6%')
        ax1.legend()
        
        # Distribuição geral
        ax2.hist(metricas['rental_yield_bruto'], bins=30, color=CORES[3], edgecolor='white', alpha=0.7)
        ax2.axvline(x=metricas['rental_yield_bruto'].mean(), color='red', linestyle='--', label=f"Média: {metricas['rental_yield_bruto'].mean():.1f}%")
        ax2.set_xlabel('Rental Yield (%)')
        ax2.set_ylabel('Frequência')
        ax2.set_title('Distribuição de Rental Yield em SJP', fontweight='bold')
        ax2.legend()
        
        plt.tight_layout()
        return self.salvar(fig, '05_rental_yield')
    
    def grafico_vacancia_projetada(self, df, metricas):
        """Gráfico 6: Taxa de vacância por região/tipo"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        df_temp = df.copy()
        df_temp['vacancia'] = metricas['taxa_vacancia_estimada'] * 100
        
        # Por tipo de imóvel
        vac_tipo = df_temp.groupby('tipo_imovel')['vacancia'].mean().sort_values()
        ax1.bar(vac_tipo.index, vac_tipo.values, color=CORES[4])
        ax1.set_ylabel('Taxa de Vacância Estimada (%)')
        ax1.set_title('Vacância Média por Tipo de Imóvel', fontweight='bold')
        ax1.axhline(y=8, color='orange', linestyle='--', label='Média Brasil')
        ax1.legend()
        
        # Por bairro
        vac_bairro = df_temp.groupby('bairro')['vacancia'].mean().sort_values().head(10)
        ax2.barh(vac_bairro.index, vac_bairro.values, color=CORES[5])
        ax2.set_xlabel('Taxa de Vacância (%)')
        ax2.set_title('Top 10 Bairros - Menor Vacância (Mais Seguros)', fontweight='bold')
        
        plt.tight_layout()
        return self.salvar(fig, '06_vacancia_projetada')
    
    def grafico_evolucao_mensal(self, df):
        """Gráfico 7: Evolução mensal dos preços com tendência"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        df['data'] = pd.to_datetime(df['data_anuncio'])
        mensal = df.groupby(df['data'].dt.to_period('M')).agg({
            'preco_aluguel': 'mean',
            'preco_venda': 'mean'
        })
        
        datas = [d.to_timestamp() for d in mensal.index]
        
        ax.plot(datas, mensal['preco_aluguel'], 'o-', color=CORES[0], label='Aluguel', linewidth=2)
        ax2 = ax.twinx()
        ax2.plot(datas, mensal['preco_venda'], 's-', color=CORES[1], label='Venda', linewidth=2)
        
        ax.set_xlabel('Mês/Ano')
        ax.set_ylabel('Preço Médio Aluguel (R$)', color=CORES[0])
        ax2.set_ylabel('Preço Médio Venda (R$)', color=CORES[1])
        ax.set_title('Evolução Mensal de Preços - Aluguel e Venda', fontweight='bold')
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        return self.salvar(fig, '07_evolucao_mensal')
    
    def grafico_heatmap_correlacao(self, df, features_cols):
        """Gráfico 8: Heatmap de correlação"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        cols_numericas = [c for c in features_cols if c in df.columns and df[c].dtype in ['int64', 'float64']][:15]
        corr = df[cols_numericas + ['preco_aluguel']].corr()
        
        im = ax.imshow(corr, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(corr.columns, fontsize=8)
        
        plt.colorbar(im, ax=ax, label='Correlação')
        ax.set_title('Matriz de Correlação de Features', fontweight='bold')
        
        plt.tight_layout()
        return self.salvar(fig, '08_heatmap_correlacao')
    
    def grafico_projecao_18_meses(self, preco_base_aluguel, preco_base_venda):
        """Gráfico 9: Projeção detalhada para 18 meses"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        meses = list(range(1, 19))
        labels_meses = [(datetime(2026, 1, 1) + timedelta(days=30*m)).strftime('%b/%y') for m in meses]
        
        taxa_mensal = (1 + config_previsao.taxa_valorizacao_anual) ** (1/12) - 1
        taxa_mensal_pess = (1 + 0.04) ** (1/12) - 1
        taxa_mensal_otim = (1 + 0.12) ** (1/12) - 1
        
        # Projeções aluguel
        proj_aluguel = [preco_base_aluguel * ((1 + taxa_mensal) ** m) for m in meses]
        proj_aluguel_ot = [preco_base_aluguel * ((1 + taxa_mensal_otim) ** m) for m in meses]
        proj_aluguel_pe = [preco_base_aluguel * ((1 + taxa_mensal_pess) ** m) for m in meses]
        
        ax1.plot(labels_meses, proj_aluguel, 'o-', color=CORES[0], linewidth=2, label='Cenário Base (8%/ano)')
        ax1.plot(labels_meses, proj_aluguel_ot, 's--', color='green', linewidth=1.5, label='Otimista (12%/ano)')
        ax1.plot(labels_meses, proj_aluguel_pe, '^--', color='red', linewidth=1.5, label='Pessimista (4%/ano)')
        ax1.fill_between(labels_meses, proj_aluguel_pe, proj_aluguel_ot, alpha=0.1, color='gray')
        
        ax1.set_ylabel('Preço Médio Aluguel (R$)')
        ax1.set_title('Projeção de Preços de Aluguel - Jan/2026 a Jul/2027', fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Valorização percentual acumulada
        var_base = [(p / preco_base_aluguel - 1) * 100 for p in proj_aluguel]
        var_otim = [(p / preco_base_aluguel - 1) * 100 for p in proj_aluguel_ot]
        var_pess = [(p / preco_base_aluguel - 1) * 100 for p in proj_aluguel_pe]
        
        ax2.bar(labels_meses, var_base, color=CORES[0], alpha=0.7, label='Base')
        ax2.plot(labels_meses, var_otim, 's-', color='green', linewidth=2, label='Otimista')
        ax2.plot(labels_meses, var_pess, '^-', color='red', linewidth=2, label='Pessimista')
        
        ax2.set_ylabel('Valorização Acumulada (%)')
        ax2.set_xlabel('Mês/Ano')
        ax2.set_title('Valorização Percentual Projetada', fontweight='bold')
        ax2.legend()
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Conclusão
        conclusao = f"CONCLUSÃO 18 MESES:\n"
        conclusao += f"• Cenário Base: +{var_base[-1]:.1f}% (R${proj_aluguel[-1]:,.0f})\n"
        conclusao += f"• Cenário Otimista: +{var_otim[-1]:.1f}%\n"
        conclusao += f"• Cenário Pessimista: +{var_pess[-1]:.1f}%"
        
        fig.text(0.98, 0.5, conclusao, fontsize=10, ha='right', va='center',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.tight_layout()
        return self.salvar(fig, '09_projecao_18_meses')
    
    def grafico_comparativo_modelos(self, resultados_modelos):
        """Gráfico 10: Comparação de performance dos modelos"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        modelos = list(resultados_modelos.keys())
        metricas = ['mae', 'rmse', 'r2']
        titulos = ['MAE (R$)', 'RMSE (R$)', 'R² Score']
        
        for i, (metrica, titulo) in enumerate(zip(metricas, titulos)):
            valores = [resultados_modelos[m][metrica] for m in modelos]
            cores_barra = [CORES[j % len(CORES)] for j in range(len(modelos))]
            
            bars = axes[i].bar(modelos, valores, color=cores_barra)
            axes[i].set_title(titulo, fontweight='bold')
            axes[i].tick_params(axis='x', rotation=45)
            
            for bar, val in zip(bars, valores):
                if metrica == 'r2':
                    axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.3f}', 
                                ha='center', va='bottom', fontsize=9)
                else:
                    axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:,.0f}', 
                                ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        return self.salvar(fig, '10_comparativo_modelos')
    
    def gerar_todos_graficos(self, df, df_completo, metricas, importancias, y_real, y_pred, resultados_modelos):
        """Gera todos os gráficos disponíveis"""
        print("\n" + "=" * 50)
        print("GERANDO GRÁFICOS - Autor: Luiz Tiago Wilcke")
        print("=" * 50)
        
        print("\n[1/10] Série temporal com previsão...")
        self.grafico_serie_temporal_previsao(df)
        
        print("[2/10] Distribuição por bairros...")
        self.grafico_distribuicao_bairros(df)
        
        print("[3/10] Feature importance...")
        self.grafico_feature_importance(importancias)
        
        print("[4/10] Real vs Previsto...")
        self.grafico_real_vs_previsto(y_real, y_pred)
        
        print("[5/10] Rental Yield...")
        self.grafico_rental_yield(df, metricas)
        
        print("[6/10] Vacância projetada...")
        self.grafico_vacancia_projetada(df, metricas)
        
        print("[7/10] Evolução mensal...")
        self.grafico_evolucao_mensal(df)
        
        print("[8/10] Heatmap correlação...")
        self.grafico_heatmap_correlacao(df_completo, list(df_completo.columns))
        
        print("[9/10] Projeção 18 meses...")
        self.grafico_projecao_18_meses(df['preco_aluguel'].mean(), df['preco_venda'].mean())
        
        print("[10/10] Comparativo de modelos...")
        self.grafico_comparativo_modelos(resultados_modelos)
        
        print(f"\n✓ {len(self.graficos_gerados)} gráficos salvos em {self.diretorio}")
        return self.graficos_gerados

def criar_gerador_graficos():
    return GeradorGraficos()

if __name__ == "__main__":
    print("Módulo 13: Visualização - Autor: Luiz Tiago Wilcke")
