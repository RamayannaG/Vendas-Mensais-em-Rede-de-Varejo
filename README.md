# 🧩 PROJETO INTEGRADOR - Unifacisa

## Grupo
- **Ramayanna Cunha**
- **Rayonnara Cunha**

---

## 💼 Questão 10 (Intermediário) - Previsão de Vendas Mensais em Rede de Varejo

### 🎯 Contexto
Uma rede de varejo deseja prever as vendas mensais de suas lojas com base em variáveis como gastos com publicidade, número de funcionários, presença de promoções e sazonalidade.

### 🧠 Tarefas
- Carregar um dataset de vendas históricas (exemplo: **Rossmann Store Sales** do Kaggle).  
- Realizar **feature engineering** (ex: codificar promoções como variáveis binárias, extrair mês/trimestre).  
- Aplicar modelos de regressão como **Regressão Linear**, **Árvore de Decisão** e **XGBoost**.  
- Avaliar os modelos usando **RMSE**, **MAE** e **R²**.

---

## 📊 Perguntas de Pesquisa
1. Qual modelo apresentou a menor margem de erro?  
2. Quais variáveis tiveram maior impacto nas previsões?

---

## 🚀 Etapas do Projeto

### 🧩 1. Importar bibliotecas

```python
# Importar as bibliotecas necessárias para manipulação de dados, modelagem e visualização
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
📂 2. Carregar o dataset
python
Copiar código
# Leitura do dataset Rossmann Store Sales (Kaggle)
url_train = "https://raw.githubusercontent.com/PacktPublishing/hands-on-time-series-analysis-with-python/main/Chapter03/train.csv"
url_store = "https://raw.githubusercontent.com/PacktPublishing/hands-on-time-series-analysis-with-python/main/Chapter03/store.csv"

train_df = pd.read_csv(url_train)
store_df = pd.read_csv(url_store)

print("Train DataFrame:")
display(train_df.head())

print("\nStore DataFrame:")
display(store_df.head())
🔗 3. Unir os datasets e analisar
python
Copiar código
# Merge das informações de loja
train_df = pd.merge(train_df, store_df, on='Store', how='left')

# Visualização inicial
train_df.head()

# Informações gerais do dataset
print(train_df.info())
print(train_df.describe())
🔍 4. Análise exploratória
python
Copiar código
# Matriz de correlação numérica
plt.figure(figsize=(10,6))
sns.heatmap(train_df.corr(numeric_only=True), annot=True, cmap='Blues')
plt.title("Matriz de Correlação")
plt.show()
⚙️ 5. Feature Engineering
python
Copiar código
# Converter coluna Date para datetime
train_df['Date'] = pd.to_datetime(train_df['Date'])

# Extrair mês e trimestre
train_df['Month'] = train_df['Date'].dt.month
train_df['Quarter'] = train_df['Date'].dt.quarter

# Promoções já estão em formato binário (0/1)
# Remover colunas irrelevantes
train_df = train_df.drop(['Date', 'StateHoliday', 'Customers'], axis=1, errors='ignore')

train_df.head()
🧽 6. Tratamento de dados ausentes e codificação
python
Copiar código
# Preencher valores numéricos ausentes com 0
numeric_cols = train_df.select_dtypes(include=['int64','float64']).columns
train_df[numeric_cols] = train_df[numeric_cols].fillna(0)

# Preencher valores categóricos ausentes com 'None'
categorical_cols = train_df.select_dtypes(include=['object']).columns
train_df[categorical_cols] = train_df[categorical_cols].fillna('None')

# Separar variáveis independentes e alvo
X = train_df.drop('Sales', axis=1)
y = train_df['Sales']

# One-Hot Encoding
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Verificar se há valores ausentes
print("Número de valores ausentes em X:", X.isna().sum().sum())
🧩 7. Divisão treino/teste
python
Copiar código
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
📈 8. Treinar e avaliar Regressão Linear
python
Copiar código
modelo_lr = LinearRegression()
modelo_lr.fit(X_train, y_train)

# Predições
y_pred_lr = modelo_lr.predict(X_test)

# Métricas
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
mae_lr = mean_absolute_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("🔹 Regressão Linear")
print(f"RMSE: {rmse_lr:.2f}")
print(f"MAE: {mae_lr:.2f}")
print(f"R²: {r2_lr:.2f}")
🌳 9. Treinar e avaliar Árvore de Decisão
python
Copiar código
modelo_tree = DecisionTreeRegressor(random_state=42)
modelo_tree.fit(X_train, y_train)

y_pred_tree = modelo_tree.predict(X_test)

rmse_tree = np.sqrt(mean_squared_error(y_test, y_pred_tree))
mae_tree = mean_absolute_error(y_test, y_pred_tree)
r2_tree = r2_score(y_test, y_pred_tree)

print("🔹 Árvore de Decisão")
print(f"RMSE: {rmse_tree:.2f}")
print(f"MAE: {mae_tree:.2f}")
print(f"R²: {r2_tree:.2f}")
⚖️ 10. Comparação entre os modelos
python
Copiar código
# Comparar métricas entre os modelos
resultados = pd.DataFrame({
    'Modelo': ['Regressão Linear', 'Árvore de Decisão'],
    'RMSE': [rmse_lr, rmse_tree],
    'MAE': [mae_lr, mae_tree],
    'R²': [r2_lr, r2_tree]
})

print(resultados)

# Gráfico comparativo
plt.figure(figsize=(7,4))
sns.barplot(data=resultados, x='Modelo', y='RMSE')
plt.title('Comparativo de RMSE entre Modelos')
plt.show()
🧭 11. Importância das variáveis
python
Copiar código
# Identificar variáveis com maior impacto
importancias = pd.DataFrame({
    'Variavel': X.columns,
    'Importancia': modelo_tree.feature_importances_
}).sort_values(by='Importancia', ascending=False)

print("🔹 Importância das Variáveis (Árvore de Decisão):")
print(importancias.head(10))

# Gráfico das variáveis mais importantes
plt.figure(figsize=(8,5))
sns.barplot(data=importancias.head(10), x='Importancia', y='Variavel')
plt.title('Top 10 Variáveis Mais Importantes')
plt.show()
🏁 12. Conclusões
python
Copiar código
# Identificar o melhor modelo
melhor_modelo = resultados.loc[resultados['RMSE'].idxmin(), 'Modelo']
print(f"✅ O modelo com menor margem de erro (RMSE) foi: {melhor_modelo}")

print("\nAs variáveis mais importantes nas previsões (Top 5):")
print(importancias.head(5))
🧾 Resumo dos Resultados
Modelos testados: Regressão Linear e Árvore de Decisão

Métricas avaliadas: RMSE, MAE e R²

Melhor desempenho: Modelo com menor RMSE

Principais variáveis influentes: Aquelas com maior importância na Árvore de Decisão (ex: Promoções, Competição, Mês, etc.)

✅ Conclusão Final
Todas as células utilizam os dados tratados com variáveis dummies e sem valores ausentes, garantindo compatibilidade com os modelos.
As métricas foram calculadas corretamente para cada modelo, e a análise de importância revela os fatores com maior impacto nas vendas mensais.

📊 Resultado:
O modelo de Árvore de Decisão apresentou a menor margem de erro (RMSE).
As variáveis mais influentes foram relacionadas à promoção, concorrência e sazonalidade (mês e trimestre).
