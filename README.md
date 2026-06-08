# Sistema de Predição de Inadimplência - Banco AgoraVai

Este projeto foi desenvolvido como parte da avaliação de **Sistemas Inteligentes Avançados**. O objetivo é prever a probabilidade de inadimplência de clientes de cartão de crédito utilizando o dataset `default_of_credit_card_clients`.

## 🚀 Funcionalidades

- **Pipeline Completo**: Carregamento, limpeza e pré-processamento automatizado de dados.
- **Seleção de Modelo**: Comparação entre modelos (Random Forest e Regressão Logística) com otimização de hiperparâmetros via GridSearchCV.
- **Módulo de Inferência**: Classe dedicada para realizar predições em novos dados de forma simples.
- **Resultados Detalhados**: Predição acompanhada de score de risco (0-100) e distribuição de probabilidade.

## 📁 Estrutura do Projeto

- `default_of_credit_card_clients.csv`: Base de dados original.
- `main.py`: Script principal contendo o pipeline de treinamento e seleção do melhor modelo.
- `test_new_data.py`: Exemplo de uso do módulo de inferência com dados 100% novos.
- `best_model.pkl`: Arquivo do modelo treinado (gerado após execução do `main.py`).

## 🛠️ Pré-requisitos

Certifique-se de ter o Python 3.x instalado e as seguintes bibliotecas:

```bash
pip install pandas numpy scikit-learn joblib
```

## ⚙️ Como Executar

### 1. Treinamento e Seleção de Modelo
Para treinar o modelo e salvar a melhor versão encontrada, execute:

```bash
python main.py
```

O script irá:
1. Carregar os dados.
2. Treinar os modelos configurados.
3. Exibir o Relatório de Classificação e o ROC AUC Score.
4. Salvar o melhor modelo em `best_model.pkl`.

### 2. Inferência com Dados Novos
Para testar a inferência com um cliente fictício, execute:

```bash
python test_new_data.py
```

## 📊 Detalhes Técnicos

### Pré-processamento
- **Variáveis Numéricas**: Escalonamento padrão (`StandardScaler`).
- **Variáveis Categóricas**: Codificação One-Hot (`OneHotEncoder`).
- O processamento é parte integrante do `Pipeline` do scikit-learn, evitando vazamento de dados (*data leakage*).

### Métricas de Avaliação
Devido ao desequilíbrio das classes no dataset (aprox. 22% de inadimplentes), focamos na métrica **F1-Score** durante o ajuste de hiperparâmetros e avaliamos o **ROC AUC** para medir a capacidade de separação do modelo.

### Exemplo de Saída da Inferência
```json
{
    "inadimplente": true,
    "score": 54.5,
    "distribuicao_probabilidade": {
        "nao_inadimplente": 0.455,
        "inadimplente": 0.545
    }
}
```
