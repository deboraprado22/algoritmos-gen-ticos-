import time
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. BASES DE DADOS (5 Instâncias da Literatura - Mochila 0/1)
# Fonte: https://people.sc.fsu.edu/~jburkardt/datasets/knapsack_01/knapsack_01.html
# ==============================================================================
INSTANCIAS_MOCHILA = {
    "Instancia_1 (10 itens)": {
        "capacidade": 269,
        "otimo_conhecido": 295,
        "pesos": np.array([95, 4, 60, 32, 23, 72, 80, 62, 65, 46]),
        "valores": np.array([55, 10, 47, 5, 4, 50, 8, 61, 85, 87]),
    },
    "Instancia_2 (20 itens)": {
        "capacidade": 878,
        "otimo_conhecido": 1024,
        "pesos": np.array([
            92, 4, 43, 83, 84, 68, 92, 82, 6, 44,
            32, 18, 56, 83, 25, 96, 70, 48, 14, 58,
        ]),
        "valores": np.array([
            44, 46, 90, 72, 91, 40, 75, 35, 8, 54,
            78, 40, 77, 15, 61, 17, 75, 29, 75, 63,
        ]),
    },
    "Instancia_3 (23 itens)": {
        "capacidade": 10000,
        "otimo_conhecido": 9767,
        "pesos": np.array([
            983, 982, 981, 980, 979, 978, 488, 976, 972, 486, 486, 972,
            972, 485, 485, 969, 966, 483, 964, 963, 961, 958, 959,
        ]),
        "valores": np.array([
            981, 980, 979, 978, 977, 976, 487, 974, 970, 485, 485, 970,
            970, 484, 484, 976, 974, 482, 962, 961, 959, 958, 857,
        ]),
    },
    "Instancia_4 (50 itens)": {
        "capacidade": 1000,
        "otimo_conhecido": 3103,
        "pesos": np.array([
            80, 82, 85, 70, 72, 70, 66, 50, 55, 25, 50, 55, 40, 48, 50, 32, 22,
            60, 30, 32, 40, 38, 35, 32, 25, 28, 30, 22, 50, 30, 45, 30, 60, 50,
            20, 65, 20, 25, 30, 10, 20, 25, 15, 10, 10, 10, 4, 4, 2, 1,
        ]),
        "valores": np.array([
            220, 208, 198, 192, 180, 180, 165, 162, 160, 158, 155, 130, 125,
            122, 120, 118, 115, 110, 105, 101, 100, 100, 98, 96, 95, 90, 88,
            82, 80, 77, 75, 73, 72, 70, 69, 66, 65, 63, 60, 58, 56, 50, 30,
            20, 15, 10, 8, 5, 3, 1,
        ]),
    },
    "Instancia_5 (100 itens)": {
        "capacidade": 995,
        "otimo_conhecido": 1514,
        "pesos": np.array([
            54, 95, 36, 18, 4, 71, 83, 16, 27, 84, 88, 45, 94, 64, 14, 80, 4,
            23, 75, 36, 90, 20, 77, 32, 58, 6, 14, 86, 84, 59, 71, 21, 30, 22,
            96, 49, 81, 48, 37, 28, 6, 84, 19, 55, 88, 38, 51, 52, 79, 55, 70,
            53, 64, 99, 61, 86, 1, 64, 32, 60, 42, 45, 34, 22, 49, 37, 33, 1,
            78, 43, 85, 24, 96, 32, 99, 57, 23, 8, 10, 74, 59, 89, 95, 40, 46,
            65, 6, 89, 84, 83, 6, 19, 45, 59, 26, 13, 8, 26, 5, 9,
        ]),
        "valores": np.array([
            29, 19, 29, 47, 22, 23, 42, 17, 34, 14, 26, 25, 3, 11, 47, 11, 31,
            35, 21, 41, 35, 27, 29, 20, 16, 21, 49, 31, 24, 16, 33, 35, 14, 21,
            28, 14, 22, 29, 15, 11, 45, 29, 39, 14, 43, 22, 34, 23, 33, 21, 17,
            39, 25, 13, 24, 23, 34, 15, 42, 35, 17, 16, 28, 18, 13, 41, 32, 44,
            30, 25, 11, 32, 17, 48, 22, 28, 47, 18, 23, 16, 24, 20, 14, 45, 23,
            31, 36, 19, 23, 31, 48, 14, 36, 25, 22, 24, 36, 15, 32, 38,
        ]),
    },
}


# ==============================================================================
# 2. POPULAÇÃO INICIAL E FITNESS
# ==============================================================================
def criar_populacao_mochila(tam_pop, num_itens):
    """Gera população inicial binária (0 = fora, 1 = dentro da mochila)."""
    return np.random.randint(0, 2, size=(tam_pop, num_itens))


def fitness_mochila(cromossomo, valores, pesos, capacidade):
    """Calcula lucro total; aplica penalidade linear se ultrapassar a capacidade."""
    valor_total = np.sum(cromossomo * valores)
    peso_total = np.sum(cromossomo * pesos)

    if peso_total <= capacidade:
        return float(valor_total)
    else:
        fator_penalidade = np.max(valores / pesos) * 10
        excesso = peso_total - capacidade
        return float(valor_total - fator_penalidade * excesso)


# ==============================================================================
# 3. OPERADORES GENÉTICOS (Seleção por Torneio, Crossover 1-Ponto, Bit-Flip)
# ==============================================================================
def selecao_torneio(populacao, notas_fitness, k=3):
    indices = np.random.choice(len(populacao), size=k, replace=False)
    melhor_idx = indices[np.argmax(notas_fitness[indices])]
    return populacao[melhor_idx].copy()


def crossover_um_ponto(pai1, pai2, taxa_crossover=0.85):
    if np.random.rand() < taxa_crossover and len(pai1) > 1:
        ponto = np.random.randint(1, len(pai1))
        filho1 = np.concatenate([pai1[:ponto], pai2[ponto:]])
        filho2 = np.concatenate([pai2[:ponto], pai1[ponto:]])
        return filho1, filho2
    return pai1.copy(), pai2.copy()


def mutacao_bitflip(cromossomo, taxa_mutacao=0.02):
    for i in range(len(cromossomo)):
        if np.random.rand() < taxa_mutacao:
            cromossomo[i] = 1 - cromossomo[i]
    return cromossomo


# ==============================================================================
# 4. MOTOR DO ALGORITMO GENÉTICO
# ==============================================================================
def executar_ag_mochila(
    dados,
    tam_pop=100,
    num_geracoes=250,
    taxa_crossover=0.85,
    taxa_mutacao=0.02,
    num_elite=2,
    semente=42,
):
    np.random.seed(semente)
    valores = dados["valores"]
    pesos = dados["pesos"]
    capacidade = dados["capacidade"]
    num_itens = len(pesos)

    populacao = criar_populacao_mochila(tam_pop, num_itens)
    historico_melhor_fitness = []

    melhor_solucao = None
    melhor_fitness_global = -np.inf

    for _ in range(num_geracoes):
        notas = np.array([
            fitness_mochila(ind, valores, pesos, capacidade) for ind in populacao
        ])

        idx_melhor_atual = np.argmax(notas)
        if notas[idx_melhor_atual] > melhor_fitness_global:
            melhor_fitness_global = notas[idx_melhor_atual]
            melhor_solucao = populacao[idx_melhor_atual].copy()

        historico_melhor_fitness.append(melhor_fitness_global)

        # Elitismo
        indices_ordenados = np.argsort(notas)[::-1]
        nova_populacao = [populacao[i].copy() for i in indices_ordenados[:num_elite]]

        # Reprodução
        while len(nova_populacao) < tam_pop:
            pai1 = selecao_torneio(populacao, notas)
            pai2 = selecao_torneio(populacao, notas)

            filho1, filho2 = crossover_um_ponto(pai1, pai2, taxa_crossover)
            filho1 = mutacao_bitflip(filho1, taxa_mutacao)
            filho2 = mutacao_bitflip(filho2, taxa_mutacao)

            nova_populacao.append(filho1)
            if len(nova_populacao) < tam_pop:
                nova_populacao.append(filho2)

        populacao = np.array(nova_populacao)

    peso_final = np.sum(melhor_solucao * pesos)
    return {
        "melhor_fitness": melhor_fitness_global,
        "peso_final": peso_final,
        "historico": historico_melhor_fitness,
    }


# ==============================================================================
# 5. EXPERIMENTOS FINAIS (5 EXECUÇÕES INDEPENDENTES + TABELA ESTATÍSTICA)
# ==============================================================================
if __name__ == "__main__":
    SEMENTES = [42, 100, 2026, 7, 99]  # 5 execuções independentes
    TAM_POP = 100
    GERACOES = 250
    TAXA_CROSS = 0.85
    TAXA_MUT = 0.02
    ELITE = 2

    print("=" * 98)
    print("TABELA DE RESULTADOS - PROBLEMA DA MOCHILA 0/1 (5 EXECUÇÕES INDEPENDENTES)")
    print(f"Parâmetros fixos: Pop={TAM_POP} | Gerações={GERACOES} | Cross={TAXA_CROSS} | Mut={TAXA_MUT} | Elite={ELITE}")
    print("=" * 98)
    print(f"{'Base de dados / Funcao':<24} | {'Media':>9} | {'Desv.Pad':>9} | {'Melhor':>9} | {'Pior':>9} | {'Otimo Conh.':>11}")
    print("-" * 98)

    historicos_medios = {}

    for nome_inst, dados in INSTANCIAS_MOCHILA.items():
        resultados = []
        historicos_execucoes = []

        for semente in SEMENTES:
            res = executar_ag_mochila(
                dados,
                tam_pop=TAM_POP,
                num_geracoes=GERACOES,
                taxa_crossover=TAXA_CROSS,
                taxa_mutacao=TAXA_MUT,
                num_elite=ELITE,
                semente=semente,
            )
            resultados.append(res["melhor_fitness"])
            historicos_execucoes.append(res["historico"])

        media = np.mean(resultados)
        desvio = np.std(resultados)
        melhor = np.max(resultados)
        pior = np.min(resultados)
        otimo = dados["otimo_conhecido"]

        historicos_medios[nome_inst] = np.mean(historicos_execucoes, axis=0)

        print(f"{nome_inst:<24} | {media:>9.2f} | {desvio:>9.2f} | {melhor:>9.2f} | {pior:>9.2f} | {otimo:>11}")

    print("=" * 98)

    # Gera e salva gráfico da evolução média nas instâncias maiores
    plt.figure(figsize=(9, 4.5))
    for inst in ["Instancia_3 (23 itens)", "Instancia_4 (50 itens)", "Instancia_5 (100 itens)"]:
        curva_normalizada = (historicos_medios[inst] / INSTANCIAS_MOCHILA[inst]["otimo_conhecido"]) * 100
        plt.plot(curva_normalizada, label=inst)

    plt.axhline(y=100, color="red", linestyle="--", label="Ótimo Conhecido (100%)")
    plt.title("Convergência Média (% do Ótimo Conhecido) - Mochila 0/1 (5 Sementes)")
    plt.xlabel("Geração")
    plt.ylabel("Qualidade da Solução (% do Ótimo)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("evolucao_mochila.png", dpi=150)
    plt.show()