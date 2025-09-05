"""
Funções de visualização para análise de modelos de regressão e classificação
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

def plot_regression_results(y_true, y_pred, title="Resultados da Regressão"):
    """
    Plota resultados de regressão: valores reais vs preditos
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot: valores reais vs preditos
    axes[0].scatter(y_true, y_pred, alpha=0.6)
    axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0].set_xlabel('Valores Reais')
    axes[0].set_ylabel('Valores Preditos')
    axes[0].set_title('Valores Reais vs Preditos')
    axes[0].grid(True, alpha=0.3)
    
    # Histograma dos resíduos
    residuos = y_true - y_pred
    axes[1].hist(residuos, bins=30, alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Resíduos')
    axes[1].set_ylabel('Frequência')
    axes[1].set_title('Distribuição dos Resíduos')
    axes[1].axvline(x=0, color='red', linestyle='--')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig

def plot_classification_results(y_true, y_pred, y_prob=None, title="Resultados da Classificação"):
    """
    Plota resultados de classificação: matriz de confusão e curva ROC
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_xlabel('Predito')
    axes[0].set_ylabel('Real')
    axes[0].set_title('Matriz de Confusão')
    
    # Curva ROC (se probabilidades disponíveis)
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        axes[1].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
        axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('Taxa de Falsos Positivos')
        axes[1].set_ylabel('Taxa de Verdadeiros Positivos')
        axes[1].set_title('Curva ROC')
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.3)
    else:
        # Se não há probabilidades, mostrar distribuição das classes
        unique, counts = np.unique(y_true, return_counts=True)
        axes[1].bar(unique, counts, alpha=0.7)
        axes[1].set_xlabel('Classe')
        axes[1].set_ylabel('Frequência')
        axes[1].set_title('Distribuição das Classes')
        axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig

def plot_feature_importance(feature_names, importance, title="Importância das Features"):
    """
    Plota importância das features para modelos de árvore
    """
    # Ordenar por importância
    indices = np.argsort(importance)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title(title)
    plt.bar(range(len(importance)), importance[indices])
    plt.xticks(range(len(importance)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    return plt.gcf()

def plot_model_comparison(models_results, title="Comparação de Modelos"):
    """
    Plota comparação entre diferentes modelos
    """
    models = list(models_results.keys())
    metrics = list(models_results[models[0]].keys())
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 6))
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        values = [models_results[model][metric] for model in models]
        axes[i].bar(models, values, alpha=0.7)
        axes[i].set_title(f'{metric}')
        axes[i].set_ylabel('Score')
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig

def plot_data_distribution(data, target_column, title="Distribuição dos Dados"):
    """
    Plota distribuição dos dados
    """
    n_features = len(data.columns) - 1  # Excluir target
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
    
    for i, column in enumerate(data.columns):
        if column != target_column:
            if data[column].dtype in ['int64', 'float64']:
                axes[i].hist(data[column], bins=30, alpha=0.7, edgecolor='black')
                axes[i].set_title(f'Distribuição de {column}')
                axes[i].set_xlabel(column)
                axes[i].set_ylabel('Frequência')
            else:
                value_counts = data[column].value_counts()
                axes[i].bar(value_counts.index, value_counts.values, alpha=0.7)
                axes[i].set_title(f'Distribuição de {column}')
                axes[i].set_xlabel(column)
                axes[i].set_ylabel('Frequência')
            axes[i].grid(True, alpha=0.3)
    
    # Remover subplots vazios
    for i in range(n_features, len(axes)):
        fig.delaxes(axes[i])
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig

def create_interactive_plot(data, x_col, y_col, color_col=None, title="Gráfico Interativo"):
    """
    Cria gráfico interativo usando Plotly
    """
    if color_col:
        fig = px.scatter(data, x=x_col, y=y_col, color=color_col, 
                        title=title, opacity=0.7)
    else:
        fig = px.scatter(data, x=x_col, y=y_col, title=title, opacity=0.7)
    
    fig.update_layout(
        width=800,
        height=600,
        showlegend=True
    )
    
    return fig
