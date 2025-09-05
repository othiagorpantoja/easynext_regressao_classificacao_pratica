"""
Exemplo de Regressão: Previsão de Preços de Imóveis

Este script demonstra como usar algoritmos de regressão para prever
o preço de imóveis baseado em características como área, número de quartos,
localização, etc.

Algoritmos utilizados:
- Regressão Linear
- Random Forest Regressor
- XGBoost Regressor
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# Importar funções auxiliares
from utils.data_generator import generate_house_data
from utils.visualization import plot_regression_results, plot_feature_importance, plot_data_distribution

def evaluate_regression_model(y_true, y_pred, model_name):
    """
    Avalia um modelo de regressão e retorna as métricas
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n=== {model_name} ===")
    print(f"RMSE: R$ {rmse:,.2f}")
    print(f"MAE: R$ {mae:,.2f}")
    print(f"R²: {r2:.4f}")
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

def main():
    print("🏠 EXEMPLO DE REGRESSÃO: PREVISÃO DE PREÇOS DE IMÓVEIS")
    print("=" * 60)
    
    # 1. Gerar dados sintéticos
    print("\n1. Gerando dados sintéticos de imóveis...")
    data = generate_house_data(n_samples=1000, random_state=42)
    
    print(f"Dados gerados: {data.shape[0]} imóveis com {data.shape[1]} características")
    print("\nPrimeiras linhas dos dados:")
    print(data.head())
    
    # 2. Análise exploratória
    print("\n2. Análise exploratória dos dados...")
    print("\nEstatísticas descritivas:")
    print(data.describe())
    
    # Visualizar distribuição dos dados
    fig = plot_data_distribution(data, 'preco', "Distribuição dos Dados de Imóveis")
    plt.show()
    
    # Correlação entre features
    plt.figure(figsize=(10, 8))
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Matriz de Correlação - Características dos Imóveis')
    plt.tight_layout()
    plt.show()
    
    # 3. Preparar dados para modelagem
    print("\n3. Preparando dados para modelagem...")
    
    # Separar features e target
    X = data.drop('preco', axis=1)
    y = data['preco']
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Conjunto de treino: {X_train.shape[0]} amostras")
    print(f"Conjunto de teste: {X_test.shape[0]} amostras")
    
    # 4. Treinar diferentes modelos
    print("\n4. Treinando modelos de regressão...")
    
    models = {
        'Regressão Linear': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTreinando {name}...")
        
        # Treinar modelo
        model.fit(X_train, y_train)
        
        # Fazer predições
        y_pred = model.predict(X_test)
        
        # Avaliar modelo
        metrics = evaluate_regression_model(y_test, y_pred, name)
        results[name] = metrics
        
        # Visualizar resultados
        fig = plot_regression_results(y_test, y_pred, f"Resultados - {name}")
        plt.show()
        
        # Mostrar importância das features (para modelos de árvore)
        if hasattr(model, 'feature_importances_'):
            fig = plot_feature_importance(
                X.columns, 
                model.feature_importances_, 
                f"Importância das Features - {name}"
            )
            plt.show()
    
    # 5. Comparar modelos
    print("\n5. Comparação entre modelos...")
    
    # Criar DataFrame com resultados
    results_df = pd.DataFrame(results).T
    print("\nComparação de Métricas:")
    print(results_df.round(4))
    
    # Visualizar comparação
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics = ['RMSE', 'MAE', 'R2']
    for i, metric in enumerate(metrics):
        axes[i].bar(results_df.index, results_df[metric], alpha=0.7)
        axes[i].set_title(f'{metric}')
        axes[i].set_ylabel('Score')
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle('Comparação de Modelos de Regressão', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 6. Exemplo de predição
    print("\n6. Exemplo de predição...")
    
    # Usar o melhor modelo (menor RMSE)
    best_model_name = results_df['RMSE'].idxmin()
    best_model = models[best_model_name]
    
    print(f"Melhor modelo: {best_model_name}")
    
    # Criar um exemplo de imóvel
    exemplo_imovel = pd.DataFrame({
        'area': [150],
        'quartos': [3],
        'banheiros': [2],
        'localizacao': [1],  # Centro
        'idade': [5]
    })
    
    preco_predito = best_model.predict(exemplo_imovel)[0]
    
    print(f"\nExemplo de imóvel:")
    print(f"- Área: {exemplo_imovel['area'].iloc[0]} m²")
    print(f"- Quartos: {exemplo_imovel['quartos'].iloc[0]}")
    print(f"- Banheiros: {exemplo_imovel['banheiros'].iloc[0]}")
    print(f"- Localização: {'Centro' if exemplo_imovel['localizacao'].iloc[0] else 'Periferia'}")
    print(f"- Idade: {exemplo_imovel['idade'].iloc[0]} anos")
    print(f"\nPreço predito: R$ {preco_predito:,.2f}")
    
    # 7. Insights e conclusões
    print("\n7. Insights e Conclusões:")
    print("-" * 40)
    print("• Regressão Linear: Modelo simples e interpretável")
    print("• Random Forest: Captura interações não-lineares")
    print("• XGBoost: Geralmente melhor performance, mas mais complexo")
    print("• Área e localização são as features mais importantes")
    print("• Modelos de árvore tendem a ter melhor performance neste tipo de problema")
    
    return results_df, best_model

if __name__ == "__main__":
    results, best_model = main()
