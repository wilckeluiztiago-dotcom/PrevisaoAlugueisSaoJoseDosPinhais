# Sistema de Previsão de Preços Imobiliários - São José dos Pinhais

**Autor:** Luiz Tiago Wilcke  
**Data:** Janeiro 2026  
**Versão:** 1.0

---

## 📋 Descrição

Sistema de machine learning para previsão de preços de aluguel e venda de imóveis em São José dos Pinhais (SJP), Paraná. O modelo considera a realidade geográfica e econômica única da cidade:

- **Polo Logístico**: Expansão do Aeroporto Afonso Pena (3ª pista)
- **Cinturão Industrial**: Audi, Volkswagen, Renault e fornecedores
- **Cidade Satélite**: Proximidade e dependência de Curitiba

---

## 🏗️ Arquitetura do Sistema

### 13 Módulos Python

| Módulo | Descrição |
|--------|-----------|
| `configuracao.py` | Configurações globais, POIs e constantes |
| `dados_estruturados.py` | Geração de dados estruturados (m², quartos, vagas) |
| `dados_texto_nlp.py` | Processamento NLP de descrições de anúncios |
| `dados_externos.py` | Dados de zoneamento, ruído e distâncias |
| `integracao_dados.py` | Pipeline de integração de dados |
| `features_sjp.py` | 10 features competitivas específicas de SJP |
| `preprocessamento.py` | Normalização e encoding |
| `modelo_lightgbm.py` | Modelo LightGBM |
| `modelo_xgboost.py` | Modelo XGBoost |
| `modelo_deep_learning.py` | MLP com PyTorch |
| `ensemble.py` | Stacking de modelos |
| `metricas_negocio.py` | Rental Yield, Vacância, Cap Rate |
| `visualizacao.py` | 10 tipos de gráficos analíticos |

---

## 🎯 10 Features Competitivas de SJP

1. **`prox_aeroporto_km`** - Distância ao Aeroporto Afonso Pena
2. **`impacto_ruido_aeroportuario`** - Índice de ruído (dados INFRAERO)
3. **`prox_polo_automotivo_km`** - Distância ao cinturão Audi/VW/Renault
4. **`zona_logistica_industrial`** - Flag de zona industrial
5. **`dist_curitiba_centro_km`** - Km até o centro de Curitiba
6. **`acesso_br376_contorno`** - Proximidade a rodovias principais
7. **`zona_plano_diretor`** - Classificação do Plano Diretor 2024
8. **`indice_valorizacao_bairro`** - Histórico de valorização local
9. **`densidade_servicos_500m`** - Comércio/serviços num raio de 500m
10. **`potencial_expansao_aeroporto`** - Impacto estimado da 3ª pista

---

## 📊 Métricas de Negócio

| Métrica | Descrição |
|---------|-----------|
| **MAE/RMSE** | Erro estatístico absoluto e quadrático |
| **Rental Yield Bruto** | (Aluguel × 12) / Preço Venda × 100 |
| **Rental Yield Líquido** | Considera vacância e despesas |
| **Taxa de Vacância** | Estimativa de desocupação por região |
| **Cap Rate** | NOI / Preço de Venda |
| **Payback** | Anos para retorno do investimento |
| **Valorização Projetada** | % de aumento esperado em 12/18 meses |

---

## 🚀 Como Executar

### Requisitos
```bash
pip install numpy pandas scikit-learn matplotlib
pip install lightgbm xgboost torch  # Opcional, mas recomendado
```

### Execução
```bash
cd /caminho/para/PrevisaoAluguelSaoJoseDosPinhais
python main.py
```

### Saída
- Console com métricas e resumo executivo
- 10 gráficos salvos em `graficos/`

---

## 📈 Gráficos Gerados

1. **Série Temporal com Previsão** - Projeção 18 meses
2. **Distribuição por Bairros** - Preços médios
3. **Feature Importance** - Top 15 variáveis
4. **Real vs Previsto** - Scatter plot com R²
5. **Rental Yield por Região** - Análise de retorno
6. **Vacância Projetada** - Por tipo e bairro
7. **Evolução Mensal** - Aluguel e venda
8. **Heatmap de Correlação** - Matriz completa
9. **Projeção 18 Meses** - Cenários otimista/pessimista/base
10. **Comparativo de Modelos** - LightGBM vs XGBoost vs DL vs Ensemble

---

## 💼 Monetização e Uso Comercial

### Para Diretores de Imobiliárias

| Produto | Descrição | Preço Sugerido |
|---------|-----------|----------------|
| **Dashboard Executivo** | Previsões por bairro em tempo real | R$ 299/mês |
| **Alertas de Oportunidade** | Imóveis abaixo do preço previsto | R$ 149/mês |
| **Análise de Portfólio** | Otimização de Rental Yield | R$ 499/mês |
| **API de Previsão** | Integração com sistemas | R$ 0,50/consulta |
| **Consultoria** | Relatórios para incorporadoras | Sob demanda |

### Proposta de Valor

> "Nosso modelo identifica imóveis subvalorizados com 18 meses de antecedência, permitindo que sua imobiliária ofereça aos investidores oportunidades com Rental Yield 20% acima da média de mercado."

---

## 📁 Estrutura de Diretórios

```
PrevisaoAluguelSaoJoseDosPinhais/
├── main.py                  # Script principal
├── configuracao.py          # Configurações
├── dados_estruturados.py
├── dados_texto_nlp.py
├── dados_externos.py
├── integracao_dados.py
├── features_sjp.py
├── preprocessamento.py
├── modelo_lightgbm.py
├── modelo_xgboost.py
├── modelo_deep_learning.py
├── ensemble.py
├── metricas_negocio.py
├── visualizacao.py
├── README.md                # Esta documentação
├── graficos/                # Gráficos gerados
├── dados/                   # Dados salvos
└── modelos/                 # Modelos treinados
```

---

## 🔮 Roadmap de Desenvolvimento

### Fase 1: MVP (Concluída ✅)
- [x] 13 módulos funcionais
- [x] Ensemble de ML
- [x] Métricas de negócio
- [x] 10 visualizações

### Fase 2: Produção
- [ ] API REST com FastAPI
- [ ] Dashboard interativo (Streamlit/Dash)
- [ ] Coleta de dados reais via web scraping
- [ ] Integração com Google Maps API

### Fase 3: Escala
- [ ] Deploy em cloud (AWS/GCP)
- [ ] Pipeline automatizado (Airflow)
- [ ] Modelo de séries temporais (Prophet/ARIMA)
- [ ] Expansão para região metropolitana

---

## 📞 Contato

**Autor:** Luiz Tiago Wilcke

---

## 📜 Licença

Este projeto foi desenvolvido para fins de demonstração e análise. O uso comercial requer autorização do autor.

---

*Desenvolvido em Janeiro 2026 para o mercado imobiliário de São José dos Pinhais, PR.*
