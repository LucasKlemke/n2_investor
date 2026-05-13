"""
Camada III — Algoritmo Genético para Otimização de Carteira.
Implementado do zero com NumPy (sem bibliotecas externas de GA)
para fins didáticos. Otimiza a alocação de ativos com base nos
scores Fuzzy e no perfil de risco do investidor.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Parâmetros do Algoritmo Genético
# ---------------------------------------------------------------------------
N_ASSETS        = 8
POPULATION_SIZE = 100
N_GENERATIONS   = 80
MUTATION_RATE   = 0.15
CROSSOVER_RATE  = 0.8
TOURNAMENT_SIZE = 5

ASSET_NAMES = ["PETR4", "VALE3", "ITUB4", "BBDC4", "ABEV3", "WEGE3", "MGLU3", "RENT3"]

# Mapeamento perfil → fator de penalidade de concentração
RISK_PENALTY = {
    "conservative": 2.0,
    "moderate":     1.0,
    "aggressive":   0.3,
}


# ---------------------------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------------------------

def _normalize(chromosome: np.ndarray) -> np.ndarray:
    """Normaliza o cromossomo para que a soma dos genes seja 1.0.

    Se a soma for zero (caso degenerado), distribui igualmente.
    """
    total = chromosome.sum()
    if total <= 0:
        return np.ones(N_ASSETS) / N_ASSETS
    return chromosome / total


def _random_chromosome() -> np.ndarray:
    """Cria um cromossomo aleatório normalizado."""
    chrom = np.random.uniform(0, 1, N_ASSETS)
    return _normalize(np.abs(chrom))


# ---------------------------------------------------------------------------
# Função de fitness
# ---------------------------------------------------------------------------

def fitness(chromosome: np.ndarray, fuzzy_scores: np.ndarray, risk_penalty_factor: float) -> float:
    """Calcula o fitness de um cromossomo (alocação de carteira).

    Fórmula:
        fitness = retorno_esperado - penalidade_concentracao
        retorno_esperado = sum(chromosome * fuzzy_scores)
        penalidade       = risk_penalty_factor * sum(chromosome ** 2)

    A penalidade de concentração (HHI) incentiva diversificação:
    quanto maior o risk_penalty_factor, mais espalhada a carteira.

    Args:
        chromosome:          Array de pesos normalizados [0,1], soma=1.
        fuzzy_scores:        Scores Fuzzy [0,10] para cada ativo.
        risk_penalty_factor: Intensidade da penalidade de concentração.

    Returns:
        Valor escalar do fitness.
    """
    retorno = np.dot(chromosome, fuzzy_scores)
    penalidade = risk_penalty_factor * np.sum(chromosome ** 2)
    return float(retorno - penalidade)


# ---------------------------------------------------------------------------
# Operadores genéticos
# ---------------------------------------------------------------------------

def _tournament_selection(population: np.ndarray, fitnesses: np.ndarray) -> np.ndarray:
    """Seleciona um indivíduo por torneio (tamanho TOURNAMENT_SIZE).

    Escolhe aleatoriamente TOURNAMENT_SIZE indivíduos e retorna
    o de maior fitness, simulando seleção natural competitiva.
    """
    indices = np.random.choice(len(population), TOURNAMENT_SIZE, replace=False)
    vencedor = indices[np.argmax(fitnesses[indices])]
    return population[vencedor].copy()


def _arithmetic_crossover(pai1: np.ndarray, pai2: np.ndarray) -> tuple:
    """Crossover aritmético entre dois pais.

    Gera dois filhos como combinação linear ponderada dos pais:
        filho1 = alpha * pai1 + (1-alpha) * pai2
        filho2 = (1-alpha) * pai1 + alpha * pai2

    O parâmetro alpha é sorteado uniformemente a cada crossover.
    """
    if np.random.rand() > CROSSOVER_RATE:
        return pai1.copy(), pai2.copy()

    alpha = np.random.rand()
    filho1 = _normalize(alpha * pai1 + (1 - alpha) * pai2)
    filho2 = _normalize((1 - alpha) * pai1 + alpha * pai2)
    return filho1, filho2


def _mutate(chromosome: np.ndarray) -> np.ndarray:
    """Mutação gaussiana: adiciona ruído a genes selecionados aleatoriamente.

    Cada gene tem probabilidade MUTATION_RATE de ser perturbado.
    Após mutação, aplica abs() para evitar pesos negativos e renormaliza.
    """
    mutado = chromosome.copy()
    for i in range(N_ASSETS):
        if np.random.rand() < MUTATION_RATE:
            # Ruído proporcional ao valor atual do gene
            mutado[i] += np.random.normal(0, 0.05)
    return _normalize(np.abs(mutado))


# ---------------------------------------------------------------------------
# Função principal do GA
# ---------------------------------------------------------------------------

def optimize_portfolio(fuzzy_scores: list, risk_profile: str) -> dict:
    """Otimiza a alocação de carteira com Algoritmo Genético.

    Fluxo do GA:
        1. Inicializa população aleatória
        2. Para cada geração:
           a. Avalia fitness de cada indivíduo
           b. Seleciona os pais por torneio
           c. Gera filhos via crossover aritmético
           d. Aplica mutação gaussiana
           e. Elitismo: mantém o melhor indivíduo
        3. Retorna o melhor cromossomo e histórico de convergência

    Args:
        fuzzy_scores: Lista de scores Fuzzy [0,10] para cada ativo.
        risk_profile: "conservative" | "moderate" | "aggressive"

    Returns:
        Dicionário com pesos, retorno esperado, histórico e alocação por ativo.
    """
    risk_penalty_factor = RISK_PENALTY[risk_profile]
    scores = np.array(fuzzy_scores, dtype=float)

    # Inicialização da população
    populacao = np.array([_random_chromosome() for _ in range(POPULATION_SIZE)])

    melhor_fitness_historia = []
    melhor_global = None
    melhor_fitness_global = -np.inf

    for geracao in range(N_GENERATIONS):
        # Avalia fitness de toda a população
        fits = np.array([fitness(ind, scores, risk_penalty_factor) for ind in populacao])

        # Rastreia o melhor indivíduo global (elitismo simples)
        idx_melhor = int(np.argmax(fits))
        if fits[idx_melhor] > melhor_fitness_global:
            melhor_fitness_global = fits[idx_melhor]
            melhor_global = populacao[idx_melhor].copy()

        melhor_fitness_historia.append(melhor_fitness_global)

        # Gera nova geração por seleção, crossover e mutação
        nova_populacao = []
        while len(nova_populacao) < POPULATION_SIZE - 1:
            pai1 = _tournament_selection(populacao, fits)
            pai2 = _tournament_selection(populacao, fits)
            filho1, filho2 = _arithmetic_crossover(pai1, pai2)
            nova_populacao.append(_mutate(filho1))
            if len(nova_populacao) < POPULATION_SIZE - 1:
                nova_populacao.append(_mutate(filho2))

        # Elitismo: garante que o melhor global sobreviva
        nova_populacao.append(melhor_global.copy())
        populacao = np.array(nova_populacao)

    # Calcula o retorno esperado final (sem a penalidade, para interpretabilidade)
    retorno_final = float(np.dot(melhor_global, scores))

    alocacao = {ativo: round(float(peso), 4) for ativo, peso in zip(ASSET_NAMES, melhor_global)}

    return {
        "weights": melhor_global.tolist(),
        "expected_return": retorno_final,
        "best_fitness_history": melhor_fitness_historia,
        "asset_allocation": alocacao,
    }


# ---------------------------------------------------------------------------
# Bloco de execução autônomo
# ---------------------------------------------------------------------------

def _plot_convergence(history_agg: dict):
    """Gera gráfico de convergência do fitness por geração."""
    fig, ax = plt.subplots(figsize=(9, 5))

    cores = {"aggressive": "#e74c3c", "moderate": "#3498db", "conservative": "#2ecc71"}
    for perfil, historico in history_agg.items():
        ax.plot(historico, label=f"Perfil {perfil}", color=cores.get(perfil), linewidth=2)

    ax.set_xlabel("Geração")
    ax.set_ylabel("Melhor Fitness Acumulado")
    ax.set_title("Convergência do Algoritmo Genético — Camada III")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/ga_convergence.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print("=" * 55)
    print("  CAMADA III — Algoritmo Genético")
    print("=" * 55)

    # Scores sintéticos para teste: arrojado vs conservador
    scores_pos = [8.5, 7.2, 6.8, 9.1, 5.5, 7.9, 6.3, 8.0]
    scores_neg = [3.1, 2.8, 4.2, 3.5, 2.1, 4.8, 3.9, 2.5]

    historico_convergencia = {}

    for perfil, scores in [("aggressive", scores_pos), ("conservative", scores_neg), ("moderate", scores_pos)]:
        resultado = optimize_portfolio(scores, perfil)
        historico_convergencia[perfil] = resultado["best_fitness_history"]

        print(f"\nPerfil: {perfil.upper()}")
        print(f"  Retorno esperado: {resultado['expected_return']:.4f}")
        print("  Alocação:")
        for ativo, peso in resultado["asset_allocation"].items():
            barra = "█" * int(peso * 30)
            print(f"    {ativo}: {peso*100:5.1f}%  {barra}")

    _plot_convergence(historico_convergencia)
    print("\nGráfico de convergência salvo em outputs/ga_convergence.png")
