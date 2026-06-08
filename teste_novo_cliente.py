import joblib
import pandas as pd
from main import InferenceModule

model = joblib.load("melhor_model.pkl")
inference = InferenceModule(model)

novo_cliente = {
    "LIMIT_BAL": 500000,
    "SEX": "F",
    "EDUCATION": "Graduate School",
    "MARRIAGE": "Single",
    "AGE": 30,
    "PAY_0": 2,  # Atraso de 2 meses no pagamento atual
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 200000,
    "BILL_AMT2": 180000,
    "BILL_AMT3": 150000,
    "BILL_AMT4": 100000,
    "BILL_AMT5": 80000,
    "BILL_AMT6": 50000,
    "PAY_AMT1": 0,  # Não pagou a última fatura
    "PAY_AMT2": 5000,
    "PAY_AMT3": 5000,
    "PAY_AMT4": 5000,
    "PAY_AMT5": 5000,
    "PAY_AMT6": 5000,
}

print("--- Dados do Novo Cliente ---")
for k, v in novo_cliente.items():
    print(f"{k}: {v}")

resultado = inference.predict(novo_cliente)

print("\n--- Resultado da Análise ---")
print(
    f"Status de Inadimplência: {'RISCO DETECTADO' if resultado['inadimplente'] else 'NORMAL'}"
)
print(f"Score de Risco: {resultado['score']}%")
print(f"Probabilidades: {resultado['distribuicao_probabilidade']}")
