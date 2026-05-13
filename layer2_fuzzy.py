"""
Camada II — Sistema de Inferência Fuzzy (Mamdani).
Recebe o score de sentimento e o perfil de risco e retorna
um score de recomendação de 0 a 10 para cada ativo.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ---------------------------------------------------------------------------
# Definição das variáveis e funções de pertinência
# ---------------------------------------------------------------------------

def _build_fuzzy_system():
    """Constrói e retorna o sistema de controle Fuzzy (Mamdani).

    Variáveis de entrada:
        - sentiment_score [0, 1]: probabilidade positiva do NB
        - risk_profile    [0, 1]: 0=conservador, 0.5=moderado, 1=arrojado

    Variável de saída:
        - recommendation_score [0, 10]: score de recomendação do ativo

    Returns:
        Objeto ControlSystemSimulation pronto para uso.
    """
    # Universos de discurso
    sentiment = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "sentiment_score")
    risk = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "risk_profile")
    recommendation = ctrl.Consequent(np.arange(0, 10.01, 0.01), "recommendation_score")

    # Funções de pertinência — sentimento
    sentiment["negative"] = fuzz.trimf(sentiment.universe, [0.0, 0.0, 0.4])
    sentiment["neutral"]  = fuzz.trimf(sentiment.universe, [0.3, 0.5, 0.7])
    sentiment["positive"] = fuzz.trimf(sentiment.universe, [0.6, 1.0, 1.0])

    # Funções de pertinência — perfil de risco
    risk["conservative"] = fuzz.trimf(risk.universe, [0.0, 0.0, 0.4])
    risk["moderate"]     = fuzz.trimf(risk.universe, [0.3, 0.5, 0.7])
    risk["aggressive"]   = fuzz.trimf(risk.universe, [0.6, 1.0, 1.0])

    # Funções de pertinência — recomendação (saída)
    recommendation["very_low"]  = fuzz.trimf(recommendation.universe, [0,  0,  3])
    recommendation["low"]       = fuzz.trimf(recommendation.universe, [1,  3,  5])
    recommendation["medium"]    = fuzz.trimf(recommendation.universe, [3,  5,  7])
    recommendation["high"]      = fuzz.trimf(recommendation.universe, [5,  7,  9])
    recommendation["very_high"] = fuzz.trimf(recommendation.universe, [7, 10, 10])

    # Método de defuzzificação: centroide (Mamdani)
    recommendation.defuzzify_method = "centroid"

    # ---------------------------------------------------------------------------
    # 9 Regras Mamdani
    # ---------------------------------------------------------------------------
    rules = [
        ctrl.Rule(sentiment["positive"] & risk["aggressive"],   recommendation["very_high"]),  # R1
        ctrl.Rule(sentiment["positive"] & risk["moderate"],     recommendation["high"]),        # R2
        ctrl.Rule(sentiment["positive"] & risk["conservative"], recommendation["medium"]),      # R3
        ctrl.Rule(sentiment["neutral"]  & risk["aggressive"],   recommendation["medium"]),      # R4
        ctrl.Rule(sentiment["neutral"]  & risk["moderate"],     recommendation["low"]),         # R5
        ctrl.Rule(sentiment["neutral"]  & risk["conservative"], recommendation["very_low"]),    # R6
        ctrl.Rule(sentiment["negative"] & risk["aggressive"],   recommendation["low"]),         # R7
        ctrl.Rule(sentiment["negative"] & risk["moderate"],     recommendation["very_low"]),    # R8
        ctrl.Rule(sentiment["negative"] & risk["conservative"], recommendation["very_low"]),    # R9
    ]

    system = ctrl.ControlSystem(rules)
    return ctrl.ControlSystemSimulation(system)


# Instância global do sistema (criada uma vez, reutilizada em todas as chamadas)
_fuzzy_sim = _build_fuzzy_system()


def compute_recommendation(prob_positive: float, risk_profile: float) -> float:
    """Calcula o score de recomendação via inferência Fuzzy (Mamdani).

    Args:
        prob_positive: Probabilidade de sentimento positivo — saída do NB [0, 1].
        risk_profile:  Nível de risco do investidor [0=conservador, 1=arrojado].

    Returns:
        Score de recomendação entre 0 e 10 (defuzzificação por centroide).
    """
    # Clampa entradas para os limites do universo (evita erros de borda)
    prob_positive = float(np.clip(prob_positive, 0.01, 0.99))
    risk_profile  = float(np.clip(risk_profile,  0.01, 0.99))

    _fuzzy_sim.input["sentiment_score"] = prob_positive
    _fuzzy_sim.input["risk_profile"]    = risk_profile
    _fuzzy_sim.compute()

    return float(_fuzzy_sim.output["recommendation_score"])


# ---------------------------------------------------------------------------
# Bloco de execução autônomo
# ---------------------------------------------------------------------------

def _plot_fuzzy_surface():
    """Gera a superfície 3D do sistema Fuzzy e salva em outputs/fuzzy_surface.png."""
    sentimentos = np.linspace(0.01, 0.99, 30)
    riscos      = np.linspace(0.01, 0.99, 30)
    Z = np.zeros((len(riscos), len(sentimentos)))

    # Calcula o score para cada combinação de entrada
    for i, r in enumerate(riscos):
        for j, s in enumerate(sentimentos):
            Z[i, j] = compute_recommendation(s, r)

    S, R = np.meshgrid(sentimentos, riscos)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(S, R, Z, cmap="viridis", edgecolor="none", alpha=0.9)

    ax.set_xlabel("Score de Sentimento (prob_positive)")
    ax.set_ylabel("Perfil de Risco (0=conserv., 1=arrojado)")
    ax.set_zlabel("Score de Recomendação [0-10]")
    ax.set_title("Superfície do Sistema Fuzzy Mamdani — Camada II")
    fig.colorbar(surf, ax=ax, shrink=0.5, label="Recomendação")

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/fuzzy_surface.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print("=" * 55)
    print("  CAMADA II — Sistema de Inferência Fuzzy (Mamdani)")
    print("=" * 55)

    cenarios = [
        (0.90, 0.90, "Arrojado  + Sentimento Positivo"),
        (0.15, 0.10, "Conserv.  + Sentimento Negativo"),
        (0.50, 0.50, "Moderado  + Sentimento Neutro  "),
        (0.80, 0.10, "Conserv.  + Sentimento Positivo"),
    ]

    print(f"\n{'Cenário':<40} {'Sentim.':>8} {'Risco':>7} {'Score':>7}")
    print("-" * 66)
    for prob, risco, desc in cenarios:
        score = compute_recommendation(prob, risco)
        print(f"  {desc:<38} {prob:>8.2f} {risco:>7.2f} {score:>7.2f}")

    print("\nGerando superfície 3D do sistema Fuzzy...")
    _plot_fuzzy_surface()
    print("Superfície salva em outputs/fuzzy_surface.png")
