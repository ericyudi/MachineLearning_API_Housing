# API de Previsão de Preços de Imóveis (FastAPI + Scikit-Learn)

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5.0-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **"Colocar um modelo de Machine Learning em produção não precisa ser um bicho de sete cabeças. Esta API serve previsões em menos de 100ms."** 

---

## Sobre o Projeto

Este projeto demonstra o **ciclo completo de Data Science** integrado com **Engenharia de Software**:

- **Análise Exploratória (EDA)** detalhada do dataset *California Housing*, com gráficos e insights salvos na pasta `reports/figures/`.
- **Treinamento** de um modelo `RandomForestRegressor` com pipeline de pré-processamento (`StandardScaler`) – script em `notebooks/treino.py`.
- **Disponibilização** via API RESTful construída com **FastAPI**, com validação automática (Pydantic) e documentação interativa.
- **Testes automatizados** para garantir a integridade do modelo e dos endpoints (`app/test_model.py`).

O modelo prevê o valor mediano de imóveis em quarteirões da Califórnia (em unidades de \$100.000), utilizando características como renda média, idade das casas, número de cômodos e localização geográfica.

---

## 🛠️ Tecnologias Utilizadas

| Ferramenta | Finalidade |
|------------|------------|
| **Python 3.9+** | Linguagem base |
| **FastAPI** | Framework web para criação da API |
| **Uvicorn** | Servidor ASGI para execução da API |
| **Scikit-Learn** | Treino do modelo e pré-processamento |
| **Pandas / NumPy** | Manipulação e transformação dos dados |
| **Pydantic** | Validação automática dos dados de entrada |
| **Joblib** | Serialização e carregamento do modelo treinado |
| **Pytest** (opcional) | Testes unitários e de integração |
| **Matplotlib / Seaborn** | Geração dos gráficos de EDA |

---

## 📂 Estrutura do Projeto

```bash
ML_API_Housing/
├── app/
│   ├── __init__.py          # Torna 'app' um pacote Python
│   ├── main.py              # Endpoints da API (FastAPI)
│   ├── model.py             # Lógica de carregamento e predição
│   ├── schemas.py           # Schemas de validação (Pydantic)
│   └── test_model.py        # Testes automatizados (pytest)
├── models/
│   └── housing_model.pkl    # Modelo treinado e salvo
├── notebooks/
│   └── treino.py            # Script de treinamento do modelo (pode ser .ipynb)
├── reports/
│   └── figures/             # Gráficos gerados na EDA
│       ├── distribuicao_features.png
│       ├── correlacao_heatmap.png
│       └── ... (outros gráficos)
├── requirements.txt         # Dependências do projeto
└── README.md                # Este arquivo
