"""
Gerador de dados sintéticos para exemplos de regressão e classificação
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
import random

def generate_house_data(n_samples=1000, random_state=42):
    """
    Gera dados sintéticos de imóveis para regressão
    """
    np.random.seed(random_state)
    
    # Características dos imóveis
    area = np.random.normal(120, 40, n_samples)
    area = np.clip(area, 30, 300)  # Área entre 30 e 300 m²
    
    quartos = np.random.poisson(3, n_samples)
    quartos = np.clip(quartos, 1, 6)  # Entre 1 e 6 quartos
    
    banheiros = np.random.poisson(2, n_samples)
    banheiros = np.clip(banheiros, 1, 4)  # Entre 1 e 4 banheiros
    
    # Localização (0 = periferia, 1 = centro)
    localizacao = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    
    # Idade do imóvel
    idade = np.random.exponential(10, n_samples)
    idade = np.clip(idade, 0, 50)  # Entre 0 e 50 anos
    
    # Preço baseado nas características (com ruído)
    preco_base = (
        area * 2000 +  # R$ 2000 por m²
        quartos * 50000 +  # R$ 50k por quarto
        banheiros * 30000 +  # R$ 30k por banheiro
        localizacao * 100000 +  # R$ 100k se centro
        (50 - idade) * 2000  # R$ 2k por ano de "novidade"
    )
    
    # Adicionar ruído
    ruido = np.random.normal(0, preco_base * 0.1, n_samples)
    preco = preco_base + ruido
    preco = np.clip(preco, 100000, 2000000)  # Entre R$ 100k e R$ 2M
    
    # Criar DataFrame
    data = pd.DataFrame({
        'area': area,
        'quartos': quartos,
        'banheiros': banheiros,
        'localizacao': localizacao,
        'idade': idade,
        'preco': preco
    })
    
    return data

def generate_spam_data(n_samples=2000, random_state=42):
    """
    Gera dados sintéticos de emails para classificação (spam/não-spam)
    """
    np.random.seed(random_state)
    
    # Características dos emails
    palavras_urgentes = np.random.poisson(2, n_samples)
    palavras_urgentes = np.clip(palavras_urgentes, 0, 10)
    
    palavras_dinheiro = np.random.poisson(1, n_samples)
    palavras_dinheiro = np.clip(palavras_dinheiro, 0, 8)
    
    palavras_gratis = np.random.poisson(1, n_samples)
    palavras_gratis = np.clip(palavras_gratis, 0, 5)
    
    tamanho_email = np.random.normal(500, 200, n_samples)
    tamanho_email = np.clip(tamanho_email, 50, 2000)
    
    links = np.random.poisson(1, n_samples)
    links = np.clip(links, 0, 10)
    
    # Determinar se é spam baseado nas características
    prob_spam = (
        palavras_urgentes * 0.1 +
        palavras_dinheiro * 0.15 +
        palavras_gratis * 0.2 +
        links * 0.1 +
        (tamanho_email > 800) * 0.05
    )
    
    spam = (prob_spam + np.random.normal(0, 0.1, n_samples)) > 0.3
    spam = spam.astype(int)
    
    # Criar DataFrame
    data = pd.DataFrame({
        'palavras_urgentes': palavras_urgentes,
        'palavras_dinheiro': palavras_dinheiro,
        'palavras_gratis': palavras_gratis,
        'tamanho_email': tamanho_email,
        'links': links,
        'spam': spam
    })
    
    return data

def generate_fraud_data(n_samples=10000, random_state=42):
    """
    Gera dados sintéticos de transações para detecção de fraude
    """
    np.random.seed(random_state)
    
    # Características das transações
    valor = np.random.lognormal(5, 1, n_samples)
    valor = np.clip(valor, 1, 10000)  # Entre R$ 1 e R$ 10k
    
    hora = np.random.uniform(0, 24, n_samples)
    
    dia_semana = np.random.choice(range(7), n_samples)
    
    # Localização (0 = nacional, 1 = internacional)
    internacional = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    
    # Histórico do cliente (0 = novo, 1 = antigo)
    cliente_antigo = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    
    # Determinar se é fraude
    prob_fraude = (
        (valor > 5000) * 0.1 +  # Valores altos
        (hora < 6) * 0.05 +  # Horário suspeito
        (hora > 22) * 0.05 +
        internacional * 0.1 +  # Transações internacionais
        (cliente_antigo == 0) * 0.05  # Clientes novos
    )
    
    fraude = (prob_fraude + np.random.normal(0, 0.02, n_samples)) > 0.08
    fraude = fraude.astype(int)
    
    # Criar DataFrame
    data = pd.DataFrame({
        'valor': valor,
        'hora': hora,
        'dia_semana': dia_semana,
        'internacional': internacional,
        'cliente_antigo': cliente_antigo,
        'fraude': fraude
    })
    
    return data

def generate_credit_risk_data(n_samples=5000, random_state=42):
    """
    Gera dados sintéticos para análise de risco de crédito
    """
    np.random.seed(random_state)
    
    # Características dos clientes
    idade = np.random.normal(35, 12, n_samples)
    idade = np.clip(idade, 18, 80)
    
    renda = np.random.lognormal(8, 0.5, n_samples)
    renda = np.clip(renda, 1000, 50000)
    
    score_credito = np.random.normal(650, 100, n_samples)
    score_credito = np.clip(score_credito, 300, 850)
    
    emprego_anos = np.random.exponential(5, n_samples)
    emprego_anos = np.clip(emprego_anos, 0, 40)
    
    divida_atual = np.random.lognormal(6, 1, n_samples)
    divida_atual = np.clip(divida_atual, 0, renda * 0.8)
    
    # Calcular probabilidade de inadimplência
    prob_inadimplencia = (
        (idade < 25) * 0.1 +
        (renda < 3000) * 0.15 +
        (score_credito < 600) * 0.2 +
        (emprego_anos < 2) * 0.1 +
        (divida_atual / renda > 0.4) * 0.15
    )
    
    inadimplencia = (prob_inadimplencia + np.random.normal(0, 0.05, n_samples)) > 0.2
    inadimplencia = inadimplencia.astype(int)
    
    # Criar DataFrame
    data = pd.DataFrame({
        'idade': idade,
        'renda': renda,
        'score_credito': score_credito,
        'emprego_anos': emprego_anos,
        'divida_atual': divida_atual,
        'inadimplencia': inadimplencia
    })
    
    return data
