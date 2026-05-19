# N2 — Sistema Inteligente de Perfil de Investidor

Alunos: Lucas Affonso Klemke, Kalebe Fukuda, Isaac e João Duarte

Sistema acadêmico em Python que combina três camadas de inteligência artificial para recomendar
e otimizar carteiras de investimento com base no perfil do investidor e em notícias financeiras.

---

## Diagrama do Pipeline

```
 Notícias Financeiras
        │
        ▼
┌─────────────────────────────────┐
│  CAMADA I — PLN + Naive Bayes   │
│  Classifica sentimento:         │
│  positive | neutral | negative  │
│  Saída: prob_positive [0, 1]    │
└───────────────┬─────────────────┘
                │ prob_positive
                ▼
┌─────────────────────────────────┐
│  CAMADA II — Fuzzy (Mamdani)    │
│  Entradas: sentimento + risco   │
│  9 Regras Mamdani               │
│  Saída: score de rec. [0, 10]   │
└───────────────┬─────────────────┘
                │ fuzzy_scores[8 ativos]
                ▼
┌─────────────────────────────────┐
│  CAMADA III — Algoritmo Genético│
│  Otimiza pesos da carteira      │
│  Fitness = retorno - penalidade │
│  Saída: alocação % por ativo    │
└───────────────┬─────────────────┘
                │
                ▼
      Carteira Otimizada
  {"PETR4": 23.4%, "VALE3": 18.1%, ...}
```

---

## Estrutura de Arquivos

```
n2_investor/
├── data/
│   └── financial_phrasebank_sample.csv  # 300 frases financeiras sintéticas
├── models/
│   └── nb_model.joblib                  # Modelo NB treinado (gerado automaticamente)
├── outputs/
│   ├── confusion_matrix.png             # Matriz de confusão do NB
│   ├── top_features.png                 # Top 10 palavras por sentimento (NB)
│   ├── fuzzy_surface.png                # Superfície 3D do sistema Fuzzy
│   ├── ga_convergence.png               # Convergência do GA
│   └── final_report.png                 # Relatório visual completo
├── layer1_nlp.py      # Camada I: PLN + Naive Bayes
├── layer2_fuzzy.py    # Camada II: Sistema Fuzzy Mamdani
├── layer3_ga.py       # Camada III: Algoritmo Genético
├── main.py            # Pipeline integrado das 3 camadas
├── requirements.txt   # Dependências do projeto
└── README.md          # Este arquivo
```

---

## Instalação

```bash
pip install -r requirements.txt
```

---

## Execução

### Pipeline completo (recomendado)
```bash
python main.py
```

### Camadas individuais
```bash
python layer1_nlp.py   # Treina e avalia o modelo Naive Bayes
python layer2_fuzzy.py # Testa o sistema Fuzzy e gera superfície 3D
python layer3_ga.py    # Executa o GA e gera gráfico de convergência
```

---

## Descrição das Camadas

### Camada I — PLN + Naive Bayes (`layer1_nlp.py`)

- **Pré-processamento:** lowercase → remoção de pontuação → tokenização (NLTK) →
  remoção de stopwords → stemming (Porter)
- **Modelo:** Pipeline `TfidfVectorizer(ngram_range=(1,2))` + `MultinomialNB(alpha=0.5)`
- **Dataset:** 300 frases sintéticas financeiras (100 por classe)
- **Saída:** `{"label": "positive", "prob_positive": 0.82, ...}`
- **Visualização:** matriz de confusão + top 10 palavras mais discriminativas por classe (`outputs/top_features.png`)

### Camada II — Sistema Fuzzy Mamdani (`layer2_fuzzy.py`)

- **Entradas:** `sentiment_score` [0,1] e `risk_profile` [0,1]
- **Saída:** `recommendation_score` [0,10]
- **9 regras Mamdani** cobrindo todas as combinações de sentimento × perfil
- **Defuzzificação:** método do centroide

### Camada III — Algoritmo Genético (`layer3_ga.py`)

- **Cromossomo:** vetor de 8 pesos normalizados (soma = 1.0)
- **Fitness:** `retorno_esperado - risk_penalty * HHI`
- **Operadores:** seleção por torneio, crossover aritmético, mutação gaussiana
- **Elitismo:** o melhor indivíduo é sempre preservado
- **Parâmetros:** 100 indivíduos, 80 gerações, taxa de mutação 15%

---

## Exemplo de Saída

```
=======================================================
  PERFIL: ARROJADO
=======================================================

Análise de sentimentos:
  PETR4: positivo  (prob=0.85) → score Fuzzy: 8.1
  VALE3: positivo  (prob=0.78) → score Fuzzy: 7.6
  ITUB4: positivo  (prob=0.72) → score Fuzzy: 7.2
  BBDC4: positivo  (prob=0.68) → score Fuzzy: 6.9
  ABEV3: neutro    (prob=0.50) → score Fuzzy: 5.5
  WEGE3: positivo  (prob=0.88) → score Fuzzy: 8.4
  MGLU3: positivo  (prob=0.74) → score Fuzzy: 7.4
  RENT3: neutro    (prob=0.53) → score Fuzzy: 5.7

Carteira otimizada (GA):
  PETR4:  18.2%  ██████
  VALE3:  15.1%  █████
  WEGE3:  20.3%  ███████
  ...
  Retorno esperado: 7.24
```

---

## Referências

- **Financial PhraseBank:** Malo, P. et al. (2014). "Good debt or bad debt: Detecting semantic
  orientations in economic texts." — Dataset original disponível no Kaggle.
- **scikit-fuzzy:** Warner, J. et al. — Biblioteca de lógica Fuzzy para Python.
  https://github.com/scikit-fuzzy/scikit-fuzzy
- **scikit-learn:** Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.
- **DEAP:** De Rainville et al. (2012). DEAP: Evolutionary Algorithms Made Easy. JMLR 13.
  (Nota: este projeto implementa o GA do zero com NumPy, sem uso do DEAP.)
- **NumPy:** Harris et al. (2020). Array programming with NumPy. Nature 585.
