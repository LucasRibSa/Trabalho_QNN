# Trabalho_QNN

Projeto de **Rede Neural Quântica (QNN)** usando Qiskit e IBM Quantum.

---

## Descrição
Este projeto implementa uma QNN para classificação de dados sintéticos usando o backend da IBM Quantum.  
O modelo utiliza:
- **ZZFeatureMap** como feature map  
- **RealAmplitudes** como ansatz  
- **COBYLA** como otimizador  

O script envia jobs para o backend da IBM Quantum, treina o modelo e exibe resultados, incluindo acurácia e gráficos de classificação.

---

## Pré-requisitos
- Python 3.9+  
- Conta na IBM Quantum  
- Bibliotecas do `requirements.txt`:
  - `numpy`
  - `matplotlib`
  - `scikit-learn`
  - `qiskit`
  - `qiskit-machine-learning`
  - `qiskit-ibm-runtime`

---

## Instalação

1. Clone o repositório:

```bash
git clone https://github.com/SEU_USUARIO/NOME_DO_REPOSITORIO.git
```

2. Acesse a pasta do projeto:
```
cd Trabalho_QNN
```

3. Crie e ative o ambiente virtual (opcional, mas recomendado):
```
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

4. Instale as dependências:
```
pip install -r requirements.txt
```

## Uso

1. Configure sua API Key da IBM Quantum como variável de ambiente:
```
export IBM_API_KEY="SUA_CHAVE_AQUI"  # Linux/Mac
set IBM_API_KEY="SUA_CHAVE_AQUI"     # Windows
```

2. Execute o script:
```
python qnn_ibm_train.py
```

3. O script irá:

* Treinar a QNN no backend da IBM Quantum
* Monitorar o status dos jobs
* Imprimir a acurácia do modelo
* Gerar um gráfico da classificação dos dados

## Estrutura do Projeto
```
Trabalho_QNN/
│
├── qnn_ibm_train.py      # Código principal
├── requirements.txt      # Dependências do projeto
├── .gitignore            # Arquivos ignorados pelo Git
└── README.md             # Documentação
```
## Boas práticas

* Nunca inclua sua chave de API diretamente no código
* Use variáveis de ambiente para armazenar credenciais
* Adicione arquivos sensíveis ao .gitignore

## Resultados Esperados

* Acurácia do modelo impressa no terminal
* Gráfico mostrando a classificação dos dados de teste
