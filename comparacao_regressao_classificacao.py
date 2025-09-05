"""
Comparação: Regressão vs Classificação no Mesmo Problema

Este script demonstra como o mesmo problema pode ser abordado tanto como
regressão quanto como classificação, usando o exemplo de análise de risco
de crédito.

Abordagem de Regressão:
- Prever a probabilidade de inadimplência (valor contínuo entre 0 e 1)

Abordagem de Classificação:
- Categorizar como "Alto Risco" ou "Baixo Risco" (classes discretas)

Algoritmos utilizados:
Regressão: Linear Regression, Random Forest Regressor
Classificação: Logistic Regression, Random Forest Classifier
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                           accuracy_score, precision_score, recall_score, f1_score,
                           confusion_matrix, roc_auc_score)
import matplotlib.pyplot as plt
import seaborn as sns

# Importar funções auxiliares
from utils.data_generator import generate_credit_risk_data
from utils.visualization import plot_regression_results, plot_classification_results, plot_feature_importance

def evaluate_regression_model(y_true, y_pred, model_name):
    """
    Avalia um modelo de regressão
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n=== {model_name} (Regressão) ===")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

def evaluate_classification_model(y_true, y_pred, y_prob=None, model_name=""):
    """
    Avalia um modelo de classificação
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"\n=== {model_name} (Classificação) ===")
    print(f"Acurácia: {accuracy:.4f}")
    print(f"Precisão: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    if y_prob is not None:
        auc = roc_auc_score(y_true, y_prob)
        print(f"AUC-ROC: {auc:.4f}")
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'AUC-ROC': auc if y_prob is not None else None
    }

def convert_regression_to_classification(y_reg, threshold=0.5):
    """
    Converte predições de regressão em classificação usando um threshold
    """
    return (y_reg > threshold).astype(int)

def main():
    print("🔄 COMPARAÇÃO: REGRESSÃO vs CLASSIFICAÇÃO")
    print("=" * 60)
    print("Problema: Análise de Risco de Crédito")
    print("Regressão: Prever probabilidade de inadimplência")
    print("Classificação: Categorizar como Alto/Baixo Risco")
    print("=" * 60)
    
    # 1. Gerar dados sintéticos
    print("\n1. Gerando dados sintéticos de risco de crédito...")
    data = generate_credit_risk_data(n_samples=5000, random_state=42)
    
    print(f"Dados gerados: {data.shape[0]} clientes com {data.shape[1]} características")
    print("\nPrimeiras linhas dos dados:")
    print(data.head())
    
    # 2. Análise exploratória
    print("\n2. Análise exploratória dos dados...")
    print("\nEstatísticas descritivas:")
    print(data.describe())
    
    # Distribuição das classes
    inadimplencia_count = data['inadimplencia'].sum()
    total_count = len(data)
    print(f"\nDistribuição das classes:")
    print(f"Inadimplência: {inadimplencia_count} ({inadimplencia_count/total_count*100:.1f}%)")
    print(f"Bom pagador: {total_count-inadimplencia_count} ({(total_count-inadimplencia_count)/total_count*100:.1f}%)")
    
    # 3. Preparar dados para modelagem
    print("\n3. Preparando dados para modelagem...")
    
    # Separar features e target
    X = data.drop('inadimplencia', axis=1)
    y = data['inadimplencia']
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Conjunto de treino: {X_train.shape[0]} amostras")
    print(f"Conjunto de teste: {X_test.shape[0]} amostras")
    
    # 4. Abordagem de Regressão
    print("\n4. ABORDAGEM DE REGRESSÃO")
    print("-" * 40)
    print("Objetivo: Prever probabilidade de inadimplência (0 a 1)")
    
    # Modelos de regressão
    regression_models = {
        'Regressão Linear': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    regression_results = {}
    
    for name, model in regression_models.items():
        print(f"\nTreinando {name}...")
        
        # Treinar modelo
        model.fit(X_train, y_train)
        
        # Fazer predições
        y_pred_reg = model.predict(X_test)
        
        # Garantir que as predições estejam entre 0 e 1
        y_pred_reg = np.clip(y_pred_reg, 0, 1)
        
        # Avaliar modelo
        metrics = evaluate_regression_model(y_test, y_pred_reg, name)
        regression_results[name] = metrics
        
        # Visualizar resultados
        fig = plot_regression_results(y_test, y_pred_reg, f"Regressão - {name}")
        plt.show()
        
        # Mostrar importância das features
        if hasattr(model, 'feature_importances_'):
            fig = plot_feature_importance(
                X.columns, 
                model.feature_importances_, 
                f"Importância das Features - {name} (Regressão)"
            )
            plt.show()
    
    # 5. Abordagem de Classificação
    print("\n5. ABORDAGEM DE CLASSIFICAÇÃO")
    print("-" * 40)
    print("Objetivo: Categorizar como Alto Risco (1) ou Baixo Risco (0)")
    
    # Modelos de classificação
    classification_models = {
        'Regressão Logística': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest Classifier': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    classification_results = {}
    
    for name, model in classification_models.items():
        print(f"\nTreinando {name}...")
        
        # Treinar modelo
        model.fit(X_train, y_train)
        
        # Fazer predições
        y_pred_clf = model.predict(X_test)
        y_prob_clf = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Avaliar modelo
        metrics = evaluate_classification_model(y_test, y_pred_clf, y_prob_clf, name)
        classification_results[name] = metrics
        
        # Visualizar resultados
        fig = plot_classification_results(y_test, y_pred_clf, y_prob_clf, f"Classificação - {name}")
        plt.show()
        
        # Mostrar importância das features
        if hasattr(model, 'feature_importances_'):
            fig = plot_feature_importance(
                X.columns, 
                model.feature_importances_, 
                f"Importância das Features - {name} (Classificação)"
            )
            plt.show()
    
    # 6. Comparação: Regressão convertida para Classificação
    print("\n6. COMPARAÇÃO: REGRESSÃO CONVERTIDA PARA CLASSIFICAÇÃO")
    print("-" * 60)
    print("Convertendo predições de regressão em classificação usando threshold=0.5")
    
    # Converter predições de regressão em classificação
    for name in regression_models.keys():
        model = regression_models[name]
        y_pred_reg = model.predict(X_test)
        y_pred_reg = np.clip(y_pred_reg, 0, 1)
        
        # Converter para classificação
        y_pred_converted = convert_regression_to_classification(y_pred_reg, threshold=0.5)
        
        # Avaliar como classificação
        metrics = evaluate_classification_model(y_test, y_pred_converted, y_pred_reg, f"{name} (Convertido)")
        
        # Adicionar aos resultados de classificação
        classification_results[f"{name} (Convertido)"] = metrics
    
    # 7. Comparação de Métricas
    print("\n7. COMPARAÇÃO DE MÉTRICAS")
    print("-" * 40)
    
    # Criar DataFrames com resultados
    regression_df = pd.DataFrame(regression_results).T
    classification_df = pd.DataFrame(classification_results).T
    
    print("\nResultados de Regressão:")
    print(regression_df.round(4))
    
    print("\nResultados de Classificação:")
    print(classification_df.round(4))
    
    # 8. Visualizações Comparativas
    print("\n8. Visualizações Comparativas...")
    
    # Comparar R² vs Accuracy
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # R² dos modelos de regressão
    axes[0].bar(regression_df.index, regression_df['R2'], alpha=0.7, color='blue')
    axes[0].set_title('R² - Modelos de Regressão')
    axes[0].set_ylabel('R²')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy dos modelos de classificação
    axes[1].bar(classification_df.index, classification_df['Accuracy'], alpha=0.7, color='green')
    axes[1].set_title('Accuracy - Modelos de Classificação')
    axes[1].set_ylabel('Accuracy')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Comparação: Regressão vs Classificação', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 9. Análise de Thresholds
    print("\n9. ANÁLISE DE THRESHOLDS")
    print("-" * 40)
    print("Testando diferentes thresholds para converter regressão em classificação")
    
    # Usar o melhor modelo de regressão
    best_reg_model_name = regression_df['R2'].idxmax()
    best_reg_model = regression_models[best_reg_model_name]
    
    y_pred_reg = best_reg_model.predict(X_test)
    y_pred_reg = np.clip(y_pred_reg, 0, 1)
    
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    threshold_results = []
    
    for threshold in thresholds:
        y_pred_thresh = convert_regression_to_classification(y_pred_reg, threshold)
        
        accuracy = accuracy_score(y_test, y_pred_thresh)
        precision = precision_score(y_test, y_pred_thresh, zero_division=0)
        recall = recall_score(y_test, y_pred_thresh, zero_division=0)
        f1 = f1_score(y_test, y_pred_thresh, zero_division=0)
        
        threshold_results.append({
            'Threshold': threshold,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        })
        
        print(f"Threshold {threshold}: Accuracy={accuracy:.3f}, F1={f1:.3f}")
    
    # Visualizar resultados por threshold
    threshold_df = pd.DataFrame(threshold_results)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    for i, metric in enumerate(metrics):
        axes[i].plot(threshold_df['Threshold'], threshold_df[metric], marker='o')
        axes[i].set_title(f'{metric} vs Threshold')
        axes[i].set_xlabel('Threshold')
        axes[i].set_ylabel(metric)
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle(f'Performance por Threshold - {best_reg_model_name}', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 10. Exemplo Prático
    print("\n10. EXEMPLO PRÁTICO")
    print("-" * 40)
    
    # Criar exemplo de cliente
    exemplo_cliente = pd.DataFrame({
        'idade': [28],
        'renda': [4500],
        'score_credito': [580],
        'emprego_anos': [1.5],
        'divida_atual': [2000]
    })
    
    print("Exemplo de cliente:")
    print(f"- Idade: {exemplo_cliente['idade'].iloc[0]} anos")
    print(f"- Renda: R$ {exemplo_cliente['renda'].iloc[0]:,.2f}")
    print(f"- Score de crédito: {exemplo_cliente['score_credito'].iloc[0]}")
    print(f"- Anos no emprego: {exemplo_cliente['emprego_anos'].iloc[0]}")
    print(f"- Dívida atual: R$ {exemplo_cliente['divida_atual'].iloc[0]:,.2f}")
    
    # Predições de regressão
    print("\nPredições de Regressão:")
    for name, model in regression_models.items():
        prob = model.predict(exemplo_cliente)[0]
        prob = np.clip(prob, 0, 1)
        print(f"- {name}: {prob:.2%} de probabilidade de inadimplência")
    
    # Predições de classificação
    print("\nPredições de Classificação:")
    for name, model in classification_models.items():
        pred = model.predict(exemplo_cliente)[0]
        prob = model.predict_proba(exemplo_cliente)[0, 1] if hasattr(model, 'predict_proba') else None
        risco = "Alto Risco" if pred == 1 else "Baixo Risco"
        print(f"- {name}: {risco}")
        if prob is not None:
            print(f"  Probabilidade: {prob:.2%}")
    
    # 11. Insights e Conclusões
    print("\n11. INSIGHTS E CONCLUSÕES")
    print("-" * 40)
    print("• Regressão fornece probabilidades contínuas (mais granular)")
    print("• Classificação fornece categorias claras (mais interpretável)")
    print("• Regressão pode ser convertida em classificação com threshold")
    print("• Threshold ótimo depende do contexto de negócio")
    print("• Random Forest tende a ter boa performance em ambas abordagens")
    print("• Score de crédito e renda são features mais importantes")
    print("• Escolha da abordagem depende do objetivo do negócio:")
    print("  - Regressão: Para scoring detalhado")
    print("  - Classificação: Para decisões binárias")
    
    return regression_df, classification_df, threshold_df

if __name__ == "__main__":
    reg_results, clf_results, threshold_results = main()
