"""
Exemplo de Classificação: Detecção de Fraude Bancária

Este script demonstra como usar algoritmos de classificação para identificar
transações fraudulentas baseado em características como valor, horário,
localização, histórico do cliente, etc.

Algoritmos utilizados:
- Regressão Logística
- Random Forest Classifier
- XGBoost Classifier
- Isolation Forest (para detecção de anomalias)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_auc_score)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# Importar funções auxiliares
from utils.data_generator import generate_fraud_data
from utils.visualization import plot_classification_results, plot_feature_importance, plot_data_distribution

def evaluate_classification_model(y_true, y_pred, y_prob=None, model_name=""):
    """
    Avalia um modelo de classificação e retorna as métricas
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"\n=== {model_name} ===")
    print(f"Acurácia: {accuracy:.4f}")
    print(f"Precisão: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    if y_prob is not None:
        auc = roc_auc_score(y_true, y_prob)
        print(f"AUC-ROC: {auc:.4f}")
    
    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nMatriz de Confusão:")
    print(f"TN: {cm[0,0]}, FP: {cm[0,1]}")
    print(f"FN: {cm[1,0]}, TP: {cm[1,1]}")
    
    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }
    
    if y_prob is not None:
        metrics['AUC-ROC'] = auc
    
    return metrics

def analyze_fraud_patterns(data):
    """
    Analisa padrões de fraude nos dados
    """
    print("\n=== ANÁLISE DE PADRÕES DE FRAUDE ===")
    
    # Fraude por valor
    print("\n1. Fraude por faixa de valor:")
    data['faixa_valor'] = pd.cut(data['valor'], bins=5, labels=['Muito Baixo', 'Baixo', 'Médio', 'Alto', 'Muito Alto'])
    fraude_por_valor = data.groupby('faixa_valor')['fraude'].agg(['count', 'sum', 'mean'])
    fraude_por_valor.columns = ['Total', 'Fraudes', 'Taxa_Fraude']
    print(fraude_por_valor)
    
    # Fraude por horário
    print("\n2. Fraude por horário:")
    data['periodo'] = pd.cut(data['hora'], bins=4, labels=['Madrugada', 'Manhã', 'Tarde', 'Noite'])
    fraude_por_horario = data.groupby('periodo')['fraude'].agg(['count', 'sum', 'mean'])
    fraude_por_horario.columns = ['Total', 'Fraudes', 'Taxa_Fraude']
    print(fraude_por_horario)
    
    # Fraude por tipo de transação
    print("\n3. Fraude por tipo de transação:")
    fraude_por_tipo = data.groupby('internacional')['fraude'].agg(['count', 'sum', 'mean'])
    fraude_por_tipo.columns = ['Total', 'Fraudes', 'Taxa_Fraude']
    fraude_por_tipo.index = ['Nacional', 'Internacional']
    print(fraude_por_tipo)
    
    # Fraude por histórico do cliente
    print("\n4. Fraude por histórico do cliente:")
    fraude_por_cliente = data.groupby('cliente_antigo')['fraude'].agg(['count', 'sum', 'mean'])
    fraude_por_cliente.columns = ['Total', 'Fraudes', 'Taxa_Fraude']
    fraude_por_cliente.index = ['Cliente Novo', 'Cliente Antigo']
    print(fraude_por_cliente)

def main():
    print("💳 EXEMPLO DE CLASSIFICAÇÃO: DETECÇÃO DE FRAUDE BANCÁRIA")
    print("=" * 60)
    
    # 1. Gerar dados sintéticos
    print("\n1. Gerando dados sintéticos de transações...")
    data = generate_fraud_data(n_samples=10000, random_state=42)
    
    print(f"Dados gerados: {data.shape[0]} transações com {data.shape[1]} características")
    print("\nPrimeiras linhas dos dados:")
    print(data.head())
    
    # 2. Análise exploratória
    print("\n2. Análise exploratória dos dados...")
    print("\nEstatísticas descritivas:")
    print(data.describe())
    
    # Distribuição das classes
    fraude_count = data['fraude'].sum()
    total_count = len(data)
    print(f"\nDistribuição das classes:")
    print(f"Fraude: {fraude_count} ({fraude_count/total_count*100:.1f}%)")
    print(f"Normal: {total_count-fraude_count} ({(total_count-fraude_count)/total_count*100:.1f}%)")
    
    # Análise de padrões de fraude
    analyze_fraud_patterns(data)
    
    # Visualizar distribuição dos dados
    fig = plot_data_distribution(data, 'fraude', "Distribuição dos Dados de Transações")
    plt.show()
    
    # Correlação entre features
    plt.figure(figsize=(10, 8))
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Matriz de Correlação - Características das Transações')
    plt.tight_layout()
    plt.show()
    
    # 3. Preparar dados para modelagem
    print("\n3. Preparando dados para modelagem...")
    
    # Separar features e target
    X = data.drop('fraude', axis=1)
    y = data['fraude']
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Conjunto de treino: {X_train.shape[0]} amostras")
    print(f"Conjunto de teste: {X_test.shape[0]} amostras")
    
    # 4. Lidar com desbalanceamento de classes
    print("\n4. Lidando com desbalanceamento de classes...")
    
    # Aplicar SMOTE para oversampling
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"Após balanceamento:")
    print(f"Classe 0: {sum(y_train_balanced == 0)} amostras")
    print(f"Classe 1: {sum(y_train_balanced == 1)} amostras")
    
    # 5. Treinar diferentes modelos
    print("\n5. Treinando modelos de classificação...")
    
    models = {
        'Regressão Logística': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42),
        'Isolation Forest': IsolationForest(contamination=0.1, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTreinando {name}...")
        
        # Treinar modelo
        if name == 'Isolation Forest':
            # Isolation Forest é para detecção de anomalias
            model.fit(X_train)
            y_pred = model.predict(X_test)
            y_pred = (y_pred == -1).astype(int)  # Converter -1/1 para 0/1
            y_prob = None
        else:
            model.fit(X_train_balanced, y_train_balanced)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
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
    
    # 6. Comparar modelos
    print("\n6. Comparação entre modelos...")
    
    # Criar DataFrame com resultados
    results_df = pd.DataFrame(results).T
    print("\nComparação de Métricas:")
    print(results_df.round(4))
    
    # Visualizar comparação
    n_metrics = len(results_df.columns)
    fig, axes = plt.subplots(2, (n_metrics + 1) // 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(results_df.columns):
        axes[i].bar(results_df.index, results_df[metric], alpha=0.7)
        axes[i].set_title(f'{metric}')
        axes[i].set_ylabel('Score')
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, alpha=0.3)
        if metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']:
            axes[i].set_ylim(0, 1)
    
    # Remover subplots vazios
    for i in range(n_metrics, len(axes)):
        fig.delaxes(axes[i])
    
    plt.suptitle('Comparação de Modelos de Detecção de Fraude', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 7. Exemplo de predição
    print("\n7. Exemplo de predição...")
    
    # Usar o melhor modelo (maior F1-Score)
    best_model_name = results_df['F1-Score'].idxmax()
    best_model = models[best_model_name]
    
    print(f"Melhor modelo: {best_model_name}")
    
    # Criar exemplos de transações
    exemplos = [
        {
            'nome': 'Transação Normal',
            'valor': 150.0,
            'hora': 14.5,
            'dia_semana': 2,
            'internacional': 0,
            'cliente_antigo': 1
        },
        {
            'nome': 'Transação Suspeita',
            'valor': 8500.0,
            'hora': 3.2,
            'dia_semana': 6,
            'internacional': 1,
            'cliente_antigo': 0
        }
    ]
    
    for exemplo in exemplos:
        exemplo_df = pd.DataFrame([exemplo])
        exemplo_features = exemplo_df.drop('nome', axis=1)
        
        if best_model_name == 'Isolation Forest':
            predicao = best_model.predict(exemplo_features)[0]
            predicao = 1 if predicao == -1 else 0
            probabilidade = None
        else:
            predicao = best_model.predict(exemplo_features)[0]
            probabilidade = best_model.predict_proba(exemplo_features)[0, 1] if hasattr(best_model, 'predict_proba') else None
        
        print(f"\n{exemplo['nome']}:")
        print(f"- Valor: R$ {exemplo['valor']:,.2f}")
        print(f"- Horário: {exemplo['hora']:.1f}h")
        print(f"- Dia da semana: {exemplo['dia_semana']}")
        print(f"- Tipo: {'Internacional' if exemplo['internacional'] else 'Nacional'}")
        print(f"- Cliente: {'Antigo' if exemplo['cliente_antigo'] else 'Novo'}")
        print(f"Predição: {'FRAUDE' if predicao == 1 else 'NORMAL'}")
        if probabilidade is not None:
            print(f"Probabilidade de fraude: {probabilidade:.2%}")
    
    # 8. Análise de custos
    print("\n8. Análise de custos...")
    
    # Custos típicos de fraude
    custo_fp = 10  # Custo de investigar falsos positivos
    custo_fn = 1000  # Custo de não detectar fraude
    
    for model_name in results_df.index:
        if model_name != 'Isolation Forest':  # Isolation Forest não tem probabilidades
            y_pred_model = models[model_name].predict(X_test)
            cm = confusion_matrix(y_test, y_pred_model)
            
            fp = cm[0, 1]
            fn = cm[1, 0]
            
            custo_total = fp * custo_fp + fn * custo_fn
            
            print(f"\n{model_name}:")
            print(f"Falsos Positivos: {fp}")
            print(f"Falsos Negativos: {fn}")
            print(f"Custo Total: R$ {custo_total:,.2f}")
    
    # 9. Insights e conclusões
    print("\n9. Insights e Conclusões:")
    print("-" * 40)
    print("• Detecção de fraude é um problema de classificação desbalanceado")
    print("• SMOTE ajuda a melhorar a performance em classes minoritárias")
    print("• Random Forest e XGBoost tendem a ter boa performance")
    print("• Isolation Forest é útil para detecção de anomalias")
    print("• Valor alto e horário suspeito são indicadores importantes")
    print("• Transações internacionais têm maior risco de fraude")
    print("• Clientes novos são mais propensos a fraude")
    
    return results_df, best_model

if __name__ == "__main__":
    results, best_model = main()
