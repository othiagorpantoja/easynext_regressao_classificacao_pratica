# 📊 Regressão vs Classificação - Exemplos Práticos

Este projeto demonstra as diferenças entre regressão e classificação em Machine Learning através de exemplos práticos e comparativos, com implementações completas e visualizações interativas.

## 🎯 Sobre o Projeto

A escolha entre regressão e classificação depende do tipo de resposta que buscamos. Se queremos prever um valor contínuo, como a temperatura de amanhã ou o faturamento de uma empresa, usamos regressão. Se o objetivo é categorizar, como identificar se um e-mail é spam ou não, usamos classificação.

## 📊 Conteúdo do Projeto

### 1. 🏠 Exemplos de Regressão
- **Previsão de Preços de Imóveis**: Usando Regressão Linear, Random Forest Regressor e XGBoost
- **Análise de Características**: Área, quartos, banheiros, localização, idade
- **Métricas**: RMSE, MAE, R²

### 2. 📧 Exemplos de Classificação
- **Detecção de Spam**: Classificação de emails usando Regressão Logística, Árvore de Decisão, Random Forest e SVM
- **Detecção de Fraude Bancária**: Identificação de transações fraudulentas com técnicas de balanceamento (SMOTE)
- **Métricas**: Accuracy, Precision, Recall, F1-Score, AUC-ROC

### 3. 🔄 Comparação Regressão vs Classificação
- **Risco de Crédito**: Mesmo problema tratado como regressão (probabilidade) e classificação (categorias)
- **Análise de Thresholds**: Como converter regressão em classificação
- **Comparação de Performance**: Métricas específicas para cada abordagem

### 4. 📚 Tutorial Interativo
- Notebook educativo com explicações detalhadas e visualizações
- Exemplos práticos passo a passo
- Análise comparativa entre abordagens

## 🚀 Como Executar

### Pré-requisitos
- Python 3.8+
- pip ou conda

### Instalação

1. Clone o repositório:
```bash
git clone <url-do-repositorio>
cd easynext_regressao_classificacao_pratica
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

### Execução

#### Opção 1: Tutorial Interativo (Recomendado)
```bash
jupyter notebook tutorial_regressao_classificacao.ipynb
```

#### Opção 2: Scripts Individuais
```bash
# Exemplo de regressão
python regressao_precos_imoveis.py

# Exemplo de classificação - spam
python classificacao_spam.py

# Exemplo de classificação - fraude
python classificacao_fraude.py

# Comparação regressão vs classificação
python comparacao_regressao_classificacao.py
```

## 📁 Estrutura do Projeto

```
├── regressao_precos_imoveis.py           # Exemplo de regressão
├── classificacao_spam.py                 # Exemplo de classificação - spam
├── classificacao_fraude.py               # Exemplo de classificação - fraude
├── comparacao_regressao_classificacao.py # Comparação direta
├── tutorial_regressao_classificacao.ipynb # Tutorial interativo
├── requirements.txt                      # Dependências
├── README.md                            # Documentação
├── data/                                # Dados gerados (criado automaticamente)
└── utils/                               # Funções auxiliares
    ├── data_generator.py                # Gerador de dados sintéticos
    └── visualization.py                 # Funções de visualização
```

## 🎯 Objetivos de Aprendizado

- ✅ Compreender quando usar regressão vs classificação
- ✅ Implementar diferentes algoritmos de ML
- ✅ Avaliar e comparar performance de modelos
- ✅ Visualizar resultados e métricas
- ✅ Entender métricas específicas para cada tipo de problema
- ✅ Lidar com problemas de classes desbalanceadas
- ✅ Converter regressão em classificação usando thresholds

## 📊 Algoritmos Implementados

### Regressão
- **Regressão Linear**: Modelo simples e interpretável
- **Random Forest Regressor**: Captura interações não-lineares
- **XGBoost Regressor**: Boa performance, mas mais complexo

### Classificação
- **Regressão Logística**: Modelo linear para classificação
- **Árvore de Decisão**: Fácil interpretação, pode ter overfitting
- **Random Forest Classifier**: Boa performance e robustez
- **SVM**: Pode ter boa performance, menos interpretável
- **XGBoost Classifier**: Excelente performance em problemas complexos

## 🔧 Funcionalidades

- **Geração de Dados Sintéticos**: Dados realistas para todos os exemplos
- **Visualizações Interativas**: Gráficos e plots para análise
- **Métricas Completas**: Avaliação abrangente dos modelos
- **Comparação de Modelos**: Análise side-by-side
- **Exemplos Práticos**: Casos de uso reais
- **Tutorial Educativo**: Explicações passo a passo

## 📈 Exemplos de Uso

### Regressão - Previsão de Preços
```python
# Exemplo de imóvel
imovel = {
    'area': 150,
    'quartos': 3,
    'banheiros': 2,
    'localizacao': 1,  # Centro
    'idade': 5
}
# Predição: R$ 450.000
```

### Classificação - Detecção de Spam
```python
# Exemplo de email
email = {
    'palavras_urgentes': 5,
    'palavras_dinheiro': 3,
    'palavras_gratis': 2,
    'tamanho_email': 1200,
    'links': 8
}
# Predição: SPAM (95% de probabilidade)
```

## 🤝 Contribuição

Contribuições são bem-vindas! Sinta-se à vontade para:
- Adicionar novos exemplos
- Melhorar visualizações
- Corrigir bugs
- Adicionar documentação

## 📝 Licença

Este projeto está sob a licença MIT. Veja o arquivo LICENSE para mais detalhes.

## 🙏 Agradecimentos

- Scikit-learn pela excelente biblioteca de ML
- Matplotlib e Seaborn pelas visualizações
- XGBoost pelo algoritmo de boosting
- Comunidade Python pelo suporte
