"""
Sistema Inteligente de Perfil de Investidor
Camada I (PLN + NB) → Camada II (Fuzzy) → Camada III (GA)

Pipeline completo: analisa notícias financeiras, gera scores via
inferência Fuzzy e otimiza a carteira com Algoritmo Genético,
adaptado ao perfil de risco do investidor.
"""

import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from layer1_nlp import predict_sentiment, train_model
from layer2_fuzzy import compute_recommendation
from layer3_ga import ASSET_NAMES, optimize_portfolio

# Mapeamento do perfil textual para o valor contínuo de risco Fuzzy
RISK_FLOAT = {
    "conservative": 0.1,
    "moderate":     0.5,
    "aggressive":   0.9,
}

# Rótulos em português para exibição
PERFIL_PT = {
    "conservative": "CONSERVADOR",
    "moderate":     "MODERADO",
    "aggressive":   "ARROJADO",
}


# ---------------------------------------------------------------------------
# Funções do pipeline
# ---------------------------------------------------------------------------

def analyze_news(news_list: list, asset_name: str) -> dict:
    """Analisa um conjunto de notícias sobre um ativo e agrega os sentimentos.

    Para cada notícia, aplica o modelo NB (Camada I) e calcula:
        - Média de prob_positive entre todas as notícias
        - Label dominante (moda dos labels individuais)

    Args:
        news_list:  Lista de strings com notícias sobre o ativo.
        asset_name: Nome do ativo (ex.: "PETR4").

    Returns:
        Dicionário com o nome do ativo, prob_positive média e sentimento dominante.
    """
    if not news_list:
        return {"asset": asset_name, "avg_prob_positive": 0.5, "dominant_sentiment": "neutral"}

    resultados = [predict_sentiment(noticia) for noticia in news_list]

    avg_prob_positive = sum(r["prob_positive"] for r in resultados) / len(resultados)
    labels = [r["label"] for r in resultados]
    dominant_sentiment = Counter(labels).most_common(1)[0][0]

    return {
        "asset": asset_name,
        "avg_prob_positive": float(avg_prob_positive),
        "dominant_sentiment": dominant_sentiment,
    }


def run_pipeline(investor_profile: str, news_by_asset: dict) -> dict:
    """Executa o pipeline completo das 3 camadas para um perfil de investidor.

    Fluxo:
        1. Para cada ativo: analisa notícias (Camada I)
        2. Calcula score Fuzzy com base no sentimento e perfil (Camada II)
        3. Otimiza a carteira com os scores Fuzzy (Camada III)

    Args:
        investor_profile: "conservative" | "moderate" | "aggressive"
        news_by_asset:    Dict {nome_ativo: [lista de notícias]}

    Returns:
        Dicionário completo com análises intermediárias e resultado final.
    """
    risk_float = RISK_FLOAT[investor_profile]

    analises      = []
    fuzzy_scores  = []

    # Camadas I e II para cada ativo
    for ativo in ASSET_NAMES:
        noticias = news_by_asset.get(ativo, [])
        analise  = analyze_news(noticias, ativo)
        score    = compute_recommendation(analise["avg_prob_positive"], risk_float)
        analise["fuzzy_score"] = score
        analises.append(analise)
        fuzzy_scores.append(score)

    # Camada III: otimização da carteira
    resultado_ga = optimize_portfolio(fuzzy_scores, investor_profile)

    return {
        "profile":      investor_profile,
        "risk_float":   risk_float,
        "asset_analysis": analises,
        "fuzzy_scores":   fuzzy_scores,
        "portfolio":      resultado_ga,
    }


# ---------------------------------------------------------------------------
# Geração do relatório visual
# ---------------------------------------------------------------------------

def _generate_report(resultado: dict, output_path: str = "outputs/final_report.png"):
    """Gera relatório visual com 4 subplots e salva em PNG.

    Subplots:
        1. Distribuição de sentimentos (pizza)
        2. Scores Fuzzy por ativo (barras horizontais)
        3. Alocação da carteira otimizada (pizza)
        4. Convergência do GA (linha)
    """
    analises = resultado["asset_analysis"]
    portfolio = resultado["portfolio"]
    perfil_pt = PERFIL_PT[resultado["profile"]]

    # --- Dados para os gráficos ---
    sentimentos = [a["dominant_sentiment"] for a in analises]
    contagem_sent = Counter(sentimentos)

    ativos        = [a["asset"] for a in analises]
    fuzzy_scores  = [a["fuzzy_score"] for a in analises]
    pesos         = [portfolio["asset_allocation"][a] for a in ativos]
    historico     = portfolio["best_fitness_history"]

    cores_sent = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Relatório — Perfil {perfil_pt}", fontsize=15, fontweight="bold")

    # --- Subplot 1: Pizza de sentimentos ---
    ax1 = axes[0, 0]
    labels_s = list(contagem_sent.keys())
    valores_s = list(contagem_sent.values())
    cores_s   = [cores_sent.get(l, "#bdc3c7") for l in labels_s]
    ax1.pie(valores_s, labels=labels_s, colors=cores_s, autopct="%1.0f%%", startangle=90)
    ax1.set_title("Distribuição de Sentimentos")

    # --- Subplot 2: Barras horizontais dos scores Fuzzy ---
    ax2 = axes[0, 1]
    cores_barra = ["#e74c3c" if s < 4 else "#f39c12" if s < 7 else "#2ecc71" for s in fuzzy_scores]
    bars = ax2.barh(ativos, fuzzy_scores, color=cores_barra)
    ax2.set_xlabel("Score de Recomendação [0–10]")
    ax2.set_title("Scores Fuzzy por Ativo")
    ax2.set_xlim(0, 10)
    ax2.bar_label(bars, fmt="%.1f", padding=3)
    ax2.grid(True, axis="x", alpha=0.3)

    # --- Subplot 3: Pizza da carteira otimizada ---
    ax3 = axes[1, 0]
    pesos_pct = [p * 100 for p in pesos]
    # Filtra ativos com peso < 1% para não poluir o gráfico
    filtrado = [(a, p) for a, p in zip(ativos, pesos_pct) if p >= 1.0]
    ativos_f, pesos_f = zip(*filtrado) if filtrado else (ativos, pesos_pct)
    ax3.pie(pesos_f, labels=ativos_f, autopct="%1.1f%%", startangle=90)
    ax3.set_title("Alocação da Carteira Otimizada (GA)")

    # --- Subplot 4: Convergência do GA ---
    ax4 = axes[1, 1]
    ax4.plot(historico, color="#3498db", linewidth=2, label="Melhor fitness")
    ax4.set_xlabel("Geração")
    ax4.set_ylabel("Fitness")
    ax4.set_title("Convergência do Algoritmo Genético")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Bloco principal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Garante que o modelo NB está treinado
    import os as _os
    if not _os.path.exists("models/nb_model.joblib"):
        print("Treinando modelo NB pela primeira vez...\n")
        train_model("data/financial_phrasebank_sample.csv")

    # Conjuntos de notícias por perfil de investidor
    noticias_arrojado = {
        "PETR4": [
            "Petrobras reported record quarterly earnings, beating all analyst forecasts.",
            "Oil production surged 15% in Q3, driving massive revenue growth for Petrobras.",
            "Petrobras raised annual dividend guidance after strong cash flow generation.",
        ],
        "VALE3": [
            "Vale posted robust iron ore shipments and exceeded revenue estimates.",
            "Strong demand from China lifted Vale's quarterly profits significantly.",
        ],
        "ITUB4": [
            "Itaú reported solid loan growth and improving net interest margins.",
            "Bank shares rose after strong Q2 results beat expectations.",
        ],
        "BBDC4": [
            "Bradesco delivered strong earnings with improved credit quality.",
        ],
        "ABEV3": [
            "Ambev reported flat revenue, broadly in line with consensus.",
        ],
        "WEGE3": [
            "WEG expanded its export markets and posted record quarterly results.",
            "Strong international demand boosted WEG's revenue by 22%.",
        ],
        "MGLU3": [
            "Magazine Luiza reported improved margins after restructuring efforts.",
            "E-commerce growth accelerated, driving better-than-expected results.",
        ],
        "RENT3": [
            "Localiza reported steady fleet expansion and solid earnings growth.",
        ],
    }

    noticias_moderado = {
        "PETR4": [
            "Petrobras revenue remained stable and in line with analyst estimates.",
        ],
        "VALE3": [
            "Vale maintained its market position as iron ore prices held steady.",
            "Q2 results from Vale met consensus estimates without major surprises.",
        ],
        "ITUB4": [
            "Itaú's quarterly results were consistent with prior guidance.",
        ],
        "BBDC4": [
            "Bradesco reported flat earnings, with no significant deviations.",
        ],
        "ABEV3": [
            "Ambev provided no update on guidance at the earnings call.",
            "Macro trends continued to weigh on Ambev's margins throughout Q2.",
        ],
        "WEGE3": [
            "WEG reported results consistent with industry average performance.",
        ],
        "MGLU3": [
            "Magazine Luiza met consensus estimates for Q3 with no surprises.",
        ],
        "RENT3": [
            "Localiza maintained its market share as sector conditions held steady.",
        ],
    }

    noticias_conservador = {
        "PETR4": [
            "Petrobras shares tumbled after weak earnings disappointed investors.",
            "Rising costs squeezed Petrobras margins, which fell 18% in Q3.",
        ],
        "VALE3": [
            "Vale reported a significant drop in iron ore shipments amid weak demand.",
            "Shares of Vale fell sharply after missing revenue targets.",
        ],
        "ITUB4": [
            "Itaú warned of rising loan delinquency rates affecting profitability.",
        ],
        "BBDC4": [
            "Bradesco posted worse-than-expected results as credit costs rose.",
            "Analysts downgraded Bradesco after missing earnings estimates by 15%.",
        ],
        "ABEV3": [
            "Ambev reported declining volumes as consumer confidence weakened.",
        ],
        "WEGE3": [
            "WEG faces margin pressure from rising raw material costs.",
        ],
        "MGLU3": [
            "Magazine Luiza suspended dividends following a challenging quarter.",
            "Shares plunged after the company reported massive operating losses.",
        ],
        "RENT3": [
            "Localiza reported declining fleet utilization amid economic uncertainty.",
        ],
    }

    cenarios = [
        ("aggressive",   noticias_arrojado,    "outputs/final_report_arrojado.png"),
        ("moderate",     noticias_moderado,    "outputs/final_report_moderado.png"),
        ("conservative", noticias_conservador, "outputs/final_report_conservador.png"),
    ]

    ultimo_resultado = None

    for perfil, noticias, caminho_relatorio in cenarios:
        print(f"\n{'='*55}")
        print(f"  PERFIL: {PERFIL_PT[perfil]}")
        print(f"{'='*55}")

        resultado = run_pipeline(perfil, noticias)

        # Exibe análise de sentimentos e scores Fuzzy
        print("\nAnálise de sentimentos:")
        for analise in resultado["asset_analysis"]:
            sent_pt = {"positive": "positivo", "neutral": "neutro", "negative": "negativo"}
            print(
                f"  {analise['asset']}: {sent_pt[analise['dominant_sentiment']]:<8} "
                f"(prob={analise['avg_prob_positive']:.2f}) "
                f"→ score Fuzzy: {analise['fuzzy_score']:.1f}"
            )

        # Exibe alocação da carteira otimizada
        print("\nCarteira otimizada (GA):")
        for ativo, peso in resultado["portfolio"]["asset_allocation"].items():
            barra = "█" * int(peso * 40)
            print(f"  {ativo}:  {peso*100:5.1f}%  {barra}")
        print(f"  Retorno esperado: {resultado['portfolio']['expected_return']:.2f}")

        # Gera relatório visual individual por perfil
        _generate_report(resultado, caminho_relatorio)
        print(f"\nRelatório visual salvo em {caminho_relatorio}")

        ultimo_resultado = resultado

    # Relatório final consolidado (usa o último perfil como base visual)
    _generate_report(ultimo_resultado, "outputs/final_report.png")

    print("\n" + "=" * 55)
    print("  Pipeline concluído. Arquivos em outputs/:")
    for arq in sorted(os.listdir("outputs")):
        print(f"    - {arq}")
    print("=" * 55)
