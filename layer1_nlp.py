"""
Camada I — Processamento de Linguagem Natural com Naive Bayes.
Classifica o sentimento de notícias financeiras em: positive, negative, neutral.
"""

import os
import re
import string

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Baixa recursos do NLTK se ainda não estiverem disponíveis
for _resource in ("punkt", "stopwords", "punkt_tab"):
    try:
        _path = f"tokenizers/{_resource}" if "punkt" in _resource else f"corpora/{_resource}"
        nltk.data.find(_path)
    except (LookupError, OSError):
        nltk.download(_resource, quiet=True)

_stemmer = PorterStemmer()
_stop_words = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    """Pré-processa uma frase financeira para uso no modelo NB.

    Etapas:
        1. Lowercase
        2. Remove pontuação e números
        3. Tokenização via NLTK
        4. Remoção de stopwords
        5. Stemming (Porter)

    Args:
        text: Frase bruta em inglês.

    Returns:
        String com tokens processados separados por espaço.
    """
    # Lowercase
    text = text.lower()
    # Remove pontuação e dígitos
    text = re.sub(r"[^a-z\s]", " ", text)
    # Tokeniza
    tokens = nltk.word_tokenize(text)
    # Remove stopwords e aplica stemming
    tokens = [_stemmer.stem(t) for t in tokens if t not in _stop_words and len(t) > 1]
    return " ".join(tokens)


def train_model(csv_path: str) -> tuple:
    """Treina o pipeline TF-IDF + Naive Bayes com os dados do CSV.

    Fluxo:
        - Lê o CSV e aplica pré-processamento
        - Divide 80/20 treino/teste
        - Treina Pipeline(TfidfVectorizer, MultinomialNB)
        - Salva o modelo em models/nb_model.joblib

    Args:
        csv_path: Caminho para o CSV com colunas 'sentence' e 'label'.

    Returns:
        Tupla (pipeline, metrics) onde metrics contém accuracy e classification_report.
    """
    df = pd.read_csv(csv_path)
    df["processed"] = df["sentence"].apply(preprocess)

    X = df["processed"].values
    y = df["label"].values

    # Split estratificado para manter proporção de classes
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline: vetorização TF-IDF seguida de Naive Bayes Multinomial
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)),
        ("nb", MultinomialNB(alpha=0.5)),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    metrics = {
        "accuracy": acc,
        "classification_report": report,
        "y_test": y_test,
        "y_pred": y_pred,
        "classes": pipeline.classes_,
    }

    # Persiste o modelo treinado
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/nb_model.joblib")

    # Gera visualização das features mais discriminativas por classe
    _plot_top_features(pipeline)

    return pipeline, metrics


def predict_sentiment(text: str, model_path: str = "models/nb_model.joblib") -> dict:
    """Classifica o sentimento de uma frase financeira.

    Args:
        text: Frase em inglês a ser classificada.
        model_path: Caminho para o modelo joblib salvo.

    Returns:
        Dicionário com label predito e probabilidades por classe.
    """
    pipeline = joblib.load(model_path)
    processed = preprocess(text)
    proba = pipeline.predict_proba([processed])[0]
    classes = list(pipeline.classes_)

    # Garante que todas as classes estejam no resultado
    prob_map = dict(zip(classes, proba))
    label = classes[int(np.argmax(proba))]

    return {
        "label": label,
        "prob_positive": float(prob_map.get("positive", 0.0)),
        "prob_negative": float(prob_map.get("negative", 0.0)),
        "prob_neutral": float(prob_map.get("neutral", 0.0)),
    }


def _plot_top_features(pipeline, n: int = 10):
    """Gera e salva gráfico com as top N palavras mais discriminativas por classe.

    Usa os log-probabilidades do MultinomialNB para rankear as features
    mais relevantes para cada sentimento (positivo, negativo, neutro).

    Args:
        pipeline: Pipeline treinado com TfidfVectorizer + MultinomialNB.
        n:        Número de features top a exibir por classe.
    """
    vectorizer = pipeline.named_steps["tfidf"]
    nb_model   = pipeline.named_steps["nb"]

    feature_names = np.array(vectorizer.get_feature_names_out())
    classes       = nb_model.classes_

    cores = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"}

    fig, axes = plt.subplots(1, len(classes), figsize=(14, 5), sharey=False)
    fig.suptitle("Top Features por Sentimento — Naive Bayes (Camada I)", fontsize=13, fontweight="bold")

    for ax, classe in zip(axes, classes):
        log_probs = nb_model.feature_log_prob_[list(classes).index(classe)]
        top_indices = np.argsort(log_probs)[-n:]
        top_words  = feature_names[top_indices]
        top_scores = log_probs[top_indices]

        cor = cores.get(classe, "#3498db")
        bars = ax.barh(top_words, top_scores, color=cor, alpha=0.85)
        ax.set_title(f"Sentimento: {classe.capitalize()}", fontweight="bold")
        ax.set_xlabel("Log-Probabilidade")
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/top_features.png", dpi=150)
    plt.close()


def _plot_confusion_matrix(y_test, y_pred, classes):
    """Gera e salva a matriz de confusão em outputs/confusion_matrix.png."""
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Classe Predita",
        ylabel="Classe Real",
        title="Matriz de Confusão — Naive Bayes (Camada I)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # Anota cada célula com o valor
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print("=" * 55)
    print("  CAMADA I — Treinamento do Modelo Naive Bayes")
    print("=" * 55)

    pipeline, metrics = train_model("data/financial_phrasebank_sample.csv")

    print(f"\nAcurácia no conjunto de teste: {metrics['accuracy']:.2%}")
    print("\nRelatório de Classificação:")
    print(metrics["classification_report"])

    # Gera e salva a matriz de confusão
    _plot_confusion_matrix(metrics["y_test"], metrics["y_pred"], metrics["classes"])
    print("Matriz de confusão salva em outputs/confusion_matrix.png")
    print("Top features por sentimento salvo em outputs/top_features.png")

    # Testa com frases de exemplo
    exemplos = [
        "The company reported record quarterly earnings, beating all expectations.",
        "Shares plunged after the company reported massive losses and cut guidance.",
        "Revenue remained stable and in line with analyst consensus estimates.",
    ]

    print("\nTestes de predição:")
    for frase in exemplos:
        resultado = predict_sentiment(frase)
        print(f"  [{resultado['label'].upper():8s}] prob_pos={resultado['prob_positive']:.2f} | {frase[:60]}...")
