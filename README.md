# Classificação de risco em saúde materna

Esta é uma aplicação full stack que usa um modelo de _machine learning_ para apoiar a triagem de risco materno a partir de seis sinais vitais. O resultado é **apoio à triagem** e **não substitui avaliação médica**.

O projeto entrega:

- notebook de _machine learning_ executável de ponta a ponta no Google Colab;
- backend Flask que carrega o modelo embarcado e expõe uma API de predição;
- frontend estático em HTML, CSS e JavaScript puro;
- teste PyTest que bloqueia a implantação de um modelo abaixo dos thresholds definidos;
- reflexão sobre segurança, privacidade e uso responsável.

---

## 1. Dataset

| Item                                     | Valor                                                                    |
| ---------------------------------------- | ------------------------------------------------------------------------ |
| Dataset                                  | Maternal Health Risk                                                     |
| Fonte                                    | UCI Machine Learning Repository, id 863                                  |
| URL usada no notebook                    | `https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip` |
| Registros brutos                         | 1.014                                                                    |
| Registros após remover duplicatas exatas | 452                                                                      |
| Atributos                                | `Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`        |
| Alvo original                            | `low risk`, `mid risk`, `high risk`                                      |
| Licença                                  | CC BY 4.0                                                                |

O notebook baixa o ZIP diretamente da UCI com `urllib`, lê o CSV em memória com `zipfile` e `pandas` e remove duplicatas exatas antes da modelagem. Nenhum upload manual é necessário.

**Citação:** Ahmed, M. (2020). _Maternal Health Risk_ [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5DP5D](https://doi.org/10.24432/C5DP5D).

---

## 2. Decisão de modelagem: por que alvo binário

O notebook primeiro compara os quatro algoritmos exigidos no problema original de três classes. O resultado evidencia uma limitação real: a classe `mid risk` tem recall muito baixo (em torno de 0,10), porque seus sinais vitais se sobrepõem aos das classes vizinhas. Um modelo de três classes com boa acurácia pode, portanto, falhar justamente nos casos intermediários.

Para o projeto, o alvo implantado é binário e operacional:

- `1` = `high risk`;
- `0` = `low risk` ou `mid risk`.

A pergunta respondida pela aplicação é: **“esta gestante tem maior probabilidade de estar no grupo de alto risco?”**. A decisão final permanece humana. A comparação de três classes fica documentada no notebook como motivação da decisão.

---

## 3. Modelo e métricas

Foram comparados KNN, Árvore de Classificação, Naive Bayes e SVM, todos em pipelines com `StandardScaler`, `GridSearchCV` e validação cruzada estratificada de 5 folds. O modelo é escolhido pela maior acurácia balanceada média na validação cruzada.

**Modelo selecionado:** Decision Tree (`criterion=gini`, `max_depth=3`, `min_samples_leaf=10`, `class_weight=balanced`).

| Métrica              | Valor no holdout | Threshold mínimo |
| -------------------- | ---------------: | ---------------: |
| Acurácia             |           0,8571 |             0,80 |
| Acurácia balanceada  |           0,8900 |             0,80 |
| F1                   |           0,7719 |             0,70 |
| Recall de alto risco |           0,9565 |             0,80 |
| ROC AUC              |           0,9520 |             0,85 |

Os thresholds foram definidos antes da avaliação final, considerando o custo assimétrico dos erros: em triagem, é preferível sinalizar casos a mais do que deixar passar um caso de alto risco.

O teste `backend/tests/test_model_performance.py` recalcula essas métricas a partir do holdout exportado. Se o modelo for substituído por outro que não atenda aos thresholds, o PyTest falha.

---

## 4. Arquitetura

```text
mvp/
├── notebooks/
│   └── mvp_classificacao_risco_materno.ipynb   # relatório e treino do modelo
├── backend/
│   ├── app.py                                  # Flask, rotas e tratamento de erros
│   ├── model_service.py                        # carga do modelo e predição
│   ├── validation.py                           # contrato de entrada e validação
│   ├── requirements.txt
│   ├── pytest.ini
│   ├── models/
│   │   ├── maternal_health_risk_model.joblib   # pipeline treinado
│   │   └── model_metrics.json                  # métricas, thresholds e metadados
│   ├── data/
│   │   └── holdout.csv                         # conjunto de avaliação do teste
│   └── tests/
│       ├── test_api.py                         # contrato HTTP
│       └── test_model_performance.py           # gate de desempenho
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── data/
│   └── maternal_health_risk.csv                # cópia do dataset tratado
├── reports/                                    # gráficos gerados pelo notebook
├── README.md
└── README-opencode-kit.md
```

Separação de responsabilidades:

- `validation.py` concentra o contrato de entrada e as faixas aceitas;
- `model_service.py` concentra carga, validação de compatibilidade das features e predição;
- `app.py` apenas orquestra HTTP, CORS e respostas de erro;
- o frontend não contém regra de negócio: valida faixas para UX e exibe o que a API retorna.

---

## 5. Como executar

### 5.1 Pré-requisitos

- Python 3.12 (testado com 3.12.10);
- Node.js apenas para validar a sintaxe do JavaScript (opcional);
- Google Colab apenas para executar o notebook (opcional).

### 5.2 Ambiente virtual e dependências

No PowerShell, a partir da pasta `mvp`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

### 5.3 Backend

Os artefatos do modelo já estão versionados em `backend/models` e `backend/data`. Para subir a API:

```powershell
cd backend
..\.venv\Scripts\python.exe app.py
```

A API fica em `http://127.0.0.1:5000`.

Endpoints:

| Método | Rota          | Uso                                                    |
| ------ | ------------- | ------------------------------------------------------ |
| `GET`  | `/health`     | Verifica se a API está no ar e o modelo foi carregado. |
| `GET`  | `/model-info` | Retorna modelo, features, métricas e thresholds.       |
| `POST` | `/predict`    | Executa a predição para um conjunto de sinais vitais.  |

### 5.4 Frontend

Opção A — abrir diretamente o arquivo:

```powershell
start frontend\index.html
```

Opção B — servir por HTTP (recomendado para evitar restrições do navegador):

```powershell
cd frontend
..\.venv\Scripts\python.exe -m http.server 8000
```

Depois acesse `http://localhost:8000`.

A base da API pode ser configurada de duas formas:

- `window.MVP_API_BASE = 'http://outro-host:5000'` antes de carregar `app.js`;
- parâmetro de URL: `http://localhost:8000/?api=http://localhost:5000`.

O padrão é `http://localhost:5000`.

### 5.5 Testes

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest
```

Resultado esperado: **14 testes aprovados**.

- `test_api.py` cobre `/health`, `/model-info`, predição válida, campos ausentes, valores não numéricos, booleanos, fora de faixa, `Content-Type` inválido (415), JSON inválido (400) e campos extras ignorados.
- `test_model_performance.py` cobre contrato dos metadados, formato do holdout, probabilidades válidas e o gate de desempenho.

### 5.6 Notebook no Google Colab

1. Abra `notebooks/mvp_classificacao_risco_materno.ipynb` no Colab.
2. Execute todas as células (`Runtime > Run all`).
3. O notebook baixa o dataset por URL, treina e compara os modelos, avalia o holdout, aplica os thresholds e exporta os artefatos.
4. No Colab, o modelo e o JSON de métricas são baixados automaticamente. Os gráficos e o holdout permanecem em `/content` na sessão.

O notebook não depende de arquivos locais, upload manual ou instalação de pacotes extras: `pandas`, `numpy`, `scikit-learn`, `matplotlib` e `joblib` já fazem parte do ambiente do Colab.

Para regenerar os artefatos localmente:

```powershell
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=1800 `
  notebooks\mvp_classificacao_risco_materno.ipynb
```

---

## 6. Contrato da API

### `POST /predict`

Requisição:

```json
{
  "age": 25,
  "systolic_bp": 130,
  "diastolic_bp": 80,
  "blood_sugar": 15.0,
  "body_temp": 98.0,
  "heart_rate": 86
}
```

Resposta `200`:

```json
{
  "prediction": 1,
  "risk_level": "high",
  "risk_label": "Risco elevado",
  "probability_high_risk": 1.0,
  "probabilities": {
    "not_high_risk": 0.0,
    "high_risk": 1.0
  },
  "model": {
    "name": "decision_tree",
    "version": "1.0.0"
  },
  "disclaimer": "Apoio à triagem; não substitui avaliação médica."
}
```

Resposta `400` (validação):

```json
{
  "error": "validation_error",
  "message": "Dados inválidos.",
  "details": {
    "age": "deve estar entre 10 e 70 anos"
  }
}
```

Resposta `415` (corpo não JSON):

```json
{
  "error": "unsupported_media_type",
  "message": "Envie o corpo com Content-Type: application/json."
}
```

Faixas aceitas:

| Campo          | Faixa  | Unidade |
| -------------- | ------ | ------- |
| `age`          | 10–70  | anos    |
| `systolic_bp`  | 60–200 | mmHg    |
| `diastolic_bp` | 40–140 | mmHg    |
| `blood_sugar`  | 1–30   | mmol/L  |
| `body_temp`    | 90–110 | °F      |
| `heart_rate`   | 30–180 | bpm     |

Campos extras são ignorados. Campos obrigatórios ausentes, valores não numéricos, booleanos, não finitos ou fora de faixa são rejeitados com `400`.

---

## 7. Segurança, privacidade e uso responsável

O dataset não contém identificadores diretos, mas sinais vitais e idade são dados de saúde sensíveis. Em um cenário real, a combinação desses atributos poderia permitir reidentificação em grupos pequenos.

O que foi aplicado neste MVP:

- **minimização de dados:** a API recebe apenas os seis sinais vitais necessários;
- **não persistência:** o backend não grava payloads, histórico de pacientes nem valores clínicos em log;
- **validação de entrada:** tipos, limites plausíveis e rejeição de valores não finitos;
- **sem dados pessoais no frontend:** não há nome, documento, e-mail ou telemetria;
- **dependências fixadas:** versões declaradas em `backend/requirements.txt`;
- **gate de desempenho:** um modelo pior falha no PyTest e não deve ser implantado;
- **CORS restrito em produção:** no MVP local o CORS é aberto para a demonstração; em produção deve ser limitado às origens reais;
- **HTTPS, autenticação e rate limiting** são necessários antes de qualquer uso real.

O que seria necessário em produção:

- anonimização ou pseudonimização de quase-identificadores, com generalização de idade quando aplicável;
- base legal e governança LGPD para dados de saúde, com finalidade, retenção, consentimento e auditoria;
- controle de acesso por perfil e trilha de auditoria;
- hash ou assinatura do artefato do modelo e validação na carga;
- monitoramento de deriva (_data drift_) e reavaliação periódica por subgrupos;
- supervisão humana obrigatória: o modelo não é dispositivo médico nem diagnóstico.

---

## 8. Limitações

- O dataset foi coletado em Bangladesh; a distribuição pode não representar a população brasileira.
- A classe `mid risk` é pouco separável com os seis atributos disponíveis; por isso o MVP adota o alvo binário.
- As métricas vêm de um único holdout e têm variabilidade estatística.
- Falsos negativos continuam possíveis. O sistema deve ser usado como apoio, nunca como substituto de julgamento clínico.
- O frontend não possui teste automatizado de navegador neste MVP; a validação foi feita por inspeção, `node --check` e teste HTTP da API.

---

## 9. Referências

- Ahmed, M. (2020). _Maternal Health Risk_ [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5DP5D.
- Documentação do dataset: <https://archive.ics.uci.edu/dataset/863/maternal+health+risk>
- scikit-learn: `Pipeline`, `GridSearchCV`, `StratifiedKFold` e métricas de classificação.
- Flask: documentação oficial de rotas e tratamento de requisições.
"# puc-rio-mvp-triagem-de-risco-materno" 
