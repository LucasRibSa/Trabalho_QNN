import numpy as np
import matplotlib.pyplot as plt
from time import sleep
from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.algorithms.classifiers import NeuralNetworkClassifier
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2
from qiskit_algorithms.optimizers import COBYLA
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score


# 1️⃣ Conecta ao IBM Quantum
service = QiskitRuntimeService()
backend = service.backend("ibm_marrakesh")  

# ✅ Estimator direto no backend (modo compatível com plano gratuito)
estimator = EstimatorV2(backend)

# 2️⃣ Gera um dataset de exemplo
X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_classes=2,
    n_clusters_per_class=1,
    n_redundant=0
)

scaler = MinMaxScaler(feature_range=(0, np.pi))
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 3️⃣ Definição do modelo quântico
feature_map = ZZFeatureMap(2)
ansatz = RealAmplitudes(2, reps=1)

# 🔁 Compondo o circuito e TRANSPILANDO para o backend
circuit = feature_map.compose(ansatz)
circuit = transpile(circuit, backend=backend)
qnn = EstimatorQNN(
    circuit=circuit,
    estimator=estimator,
    input_params=feature_map.parameters,
    weight_params=ansatz.parameters
)

# ✅ Definição do otimizador
optimizer = COBYLA(maxiter=1)
classifier = NeuralNetworkClassifier(qnn, optimizer=optimizer)

# 4️⃣ Treina o modelo com monitoramento de job
print("Treinando a rede neural quântica na IBM Quantum")
def monitor_jobs(service, backend_name, interval=10):
    """Monitora jobs pendentes ou em execução no backend."""
    print(f"\n🔍 Monitorando jobs no backend {backend_name}...")
    while True:
        jobs = service.jobs(limit=3, backend_name=backend_name)
        if not jobs:
            print("Nenhum job encontrado ainda.")
            sleep(interval)
            continue
        job = jobs[0]  # mais recente
        status = job.status()
        print(f"⏳ Status atual: {status}")
        if status in ["DONE", "CANCELLED", "ERROR", "FAILED"]:
            print(f"✅ Job finalizado com status: {status}")
            break
        sleep(interval)

# Inicia o treino
classifier.fit(X_train, y_train)

# Após enviar os jobs, acompanha o status em tempo real
monitor_jobs(service, backend.name)

# 5️⃣ Avalia o desempenho
y_pred = classifier.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Acurácia do modelo: {acc * 100:.2f}%")

# 6️⃣ Visualiza os resultados
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap='coolwarm')
plt.title("Classificação com Rede Neural Quântica (QNN)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()