# pip install scikit-learn numpy matplotlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Dados simples
X = np.arange(10).reshape(-1, 1)
y = np.array([0,0,0,0,0,1,1,1,1,1])

# Simulação de ataque: ponto estranho
X_poisoned = np.append(X, [[100]], axis=0)  # ponto fora do padrão
y_poisoned = np.append(y, [0])  # rótulo incorreto

# Modelo treinado com dados corrompidos
model_poisoned = LogisticRegression()
model_poisoned.fit(X_poisoned, y_poisoned)
print("Acurácia sem defesa:", accuracy_score(y, model_poisoned.predict(X)))

# Simulação de defesa: remover pontos muito distantes
mask = X_poisoned.flatten() < 20  # regra simples: só aceita valores menores que 20
X_def = X_poisoned[mask]
y_def = y_poisoned[mask]

# Modelo treinado após defesa
model_def = LogisticRegression()
model_def.fit(X_def, y_def)
print("Acurácia com defesa:", accuracy_score(y, model_def.predict(X)))