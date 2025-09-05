"""
Exemplo de Classificação: Detecção de Spam

Este script demonstra como usar algoritmos de classificação para identificar
emails como spam ou não-spam baseado em características como número de
palavras urgentes, links, tamanho do email, etc.

Algoritmos utilizados:
- Regressão Logística
- Árvore de Decisão
- Random Forest Classifier
- SVM (Support Vector Machine)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns

# Importar funções auxiliares
from utils.data_generator import generate_spam_data
from utils.visualization import plot_classification_results, plot_feature_importance, plot_data_distribution

def evaluate_classification_model(y_true, y_pred, y_prob=None, model_name=""):
    """
    Avalia um modelo de classificação e retorna as métricas
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"\n=== {model_name} ===")
    print(f"Acurácia: {accuracy:.4f}")
    print(f"Precisão: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nMatriz de Confusão:")
    print(f"TN: {cm[0,0]}, FP: {cm[0,1]}")
    print(f"FN: {cm[1,0]}, TP: {cm[1,1]}")
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }

def main():
    print("📧 EXEMPLO DE CLASSIFICAÇÃO: DETECÇÃO DE SPAM")
    print("=" * 60)
    
    # 1. Gerar dados sintéticos
    print("\n1. Gerando dados sintéticos de emails...")
    data = generate_spam_data(n_samples=2000, random_state=42)
    
    print(f"Dados gerados: {data.shape[0]} emails com {data.shape[1]} características")
    print("\nPrimeiras linhas dos dados:")
    print(data.head())
    
    # 2. Análise exploratória
    print("\n2. Análise exploratória dos dados...")
    print("\nEstatísticas descritivas:")
    print(data.describe())
    
    # Distribuição das classes
    spam_count = data['spam'].sum()
    total_count = len(data)
    print(f"\nDistribuição das classes:")
    print(f"Spam: {spam_count} ({spam_count/total_count*100:.1f}%)")
    print(f"Não-Spam: {total_count-spam_count} ({(total_count-spam_count)/total_count*100:.1f}%)")
    
    # Visualizar distribuição dos dados
    fig = plot_data_distribution(data, 'spam', "Distribuição dos Dados de Emails")
    plt.show()
    
    # Correlação entre features
    plt.figure(figsize=(10, 8))
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Matriz de Correlação - Características dos Emails')
    plt.tight_layout()
    plt.show()
    
    # 3. Preparar dados para modelagem
    print("\n3. Preparando dados para modelagem...")
    
    # Separar features e target
    X = data.drop('spam', axis=1)
    y = data['spam']
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Conjunto de treino: {X_train.shape[0]} amostras")
    print(f"Conjunto de teste: {X_test.shape[0]} amostras")
    
    # 4. Treinar diferentes modelos
    print("\n4. Treinando modelos de classificação...")
    
    models = {
        'Regressão Logística': LogisticRegression(random_state=42, max_iter=1000),
        'Árvore de Decisão': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTreinando {name}...")
        
        # Treinar modelo
        model.fit(X_train, y_train)
        
        # Fazer predições
        y_pred = model.predict(X_test)
        
        # Obter probabilidades (se disponível)
        y_prob = None
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        
        # Avaliar modelo
        metrics = evaluate_classification_model(y_test, y_pred, y_prob, name)
        results[name] = metrics
        
        # Visualizar resultados
        fig = plot_classification_results(y_test, y_pred, y_prob, f"Resultados - {name}")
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
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    for i, metric in enumerate(metrics):
        axes[i].bar(results_df.index, results_df[metric], alpha=0.7)
        axes[i].set_title(f'{metric}')
        axes[i].set_ylabel('Score')
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylim(0, 1)
    
    plt.suptitle('Comparação de Modelos de Classificação', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 6. Exemplo de predição
    print("\n6. Exemplo de predição...")
    
    # Usar o melhor modelo (maior F1-Score)
    best_model_name = results_df['F1-Score'].idxmax()
    best_model = models[best_model_name]
    
    print(f"Melhor modelo: {best_model_name}")
    
    # Criar exemplos de emails
    exemplos = [
        {
            'nome': 'Email Normal',
            'palavras_urgentes': 0,
            'palavras_dinheiro': 0,
            'palavras_gratis': 0,
            'tamanho_email': 300,
            'links': 1
        },
        {
            'nome': 'Email Suspeito',
            'palavras_urgentes': 5,
            'palavras_dinheiro': 3,
            'palavras_gratis': 2,
            'tamanho_email': 1200,
            'links': 8
        }
    ]
    
    for exemplo in exemplos:
        exemplo_df = pd.DataFrame([exemplo])
        exemplo_features = exemplo_df.drop('nome', axis=1)
        
        predicao = best_model.predict(exemplo_features)[0]
        probabilidade = best_model.predict_proba(exemplo_features)[0, 1] if hasattr(best_model, 'predict_proba') else None
        
        print(f"\n{exemplo['nome']}:")
        print(f"- Palavras urgentes: {exemplo['palavras_urgentes']}")
        print(f"- Palavras dinheiro: {exemplo['palavras_dinheiro']}")
        print(f"- Palavras grátis: {exemplo['palavras_gratis']}")
        print(f"- Tamanho: {exemplo['tamanho_email']} caracteres")
        print(f"- Links: {exemplo['links']}")
        print(f"Predição: {'SPAM' if predicao == 1 else 'NÃO-SPAM'}")
        if probabilidade is not None:
            print(f"Probabilidade de ser spam: {probabilidade:.2%}")
    
    # 7. Análise de erros
    print("\n7. Análise de erros...")
    
    # Usar o melhor modelo para análise de erros
    y_pred_best = best_model.predict(X_test)
    
    # Emails classificados incorretamente
    erros = X_test[y_test != y_pred_best].copy()
    erros['real'] = y_test[y_test != y_pred_best]
    erros['predito'] = y_pred_best[y_test != y_pred_best]
    
    print(f"Total de erros: {len(erros)} de {len(X_test)} ({len(erros)/len(X_test)*100:.1f}%)")
    
    if len(erros) > 0:
        print("\nCaracterísticas dos emails mal classificados:")
        print(erros.describe())
    
    # 8. Insights e conclusões
    print("\n8. Insights e Conclusões:")
    print("-" * 40)
    print("• Regressão Logística: Modelo simples e interpretável")
    print("• Árvore de Decisão: Fácil de interpretar, mas pode overfitting")
    print("• Random Forest: Boa performance e robustez")
    print("• SVM: Pode ter boa performance, mas menos interpretável")
    print("• Palavras urgentes e links são indicadores importantes de spam")
    print("• Tamanho do email também é um fator relevante")
    
    return results_df, best_model

if __name__ == "__main__":
    results, best_model = main()
