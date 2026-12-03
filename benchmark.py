import time
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. DEFINIÇÃO DAS FUNÇÕES DE BENCHMARK (Equações Oficiais)
# ==============================================================================
def sphere_1d(x):
    """Ótimo global: f(0) = 0"""
    return x**2


def rastrigin_1d(x):
    """Ótimo global: f(0) = 0"""
    A = 10
    return A + (x**2 - A * np.cos(2 * np.pi * x))


def rosenbrock_2d(x1, x2):
    """Ótimo global: f(1, 1) = 0"""
    return 100 * (x2 - x1**2) ** 2 + (1 - x1) ** 2


# ==============================================================================
# 2. POPULAÇÃO BINÁRIA, DECODIFICAÇÃO E FITNESS
# ==============================================================================
def criar_populacao_binaria(tam_pop, total_bits):
    return np.random.randint(0, 2, size=(tam_pop, total_bits))


def binario_para_real(bits, lim_inf, lim_sup):
    """Fórmula de conversão: x = a + (d / (2^n - 1)) * (b - a)"""
    n = len(bits)
    decimal = int("".join(str(b) for b in bits), 2)
    return lim_inf + (decimal / (2**n - 1)) * (lim_sup - lim_inf)


def avaliar_individuo(cromossomo, nome_funcao, lim_inf, lim_sup):
    if nome_funcao == "Sphere (1D)":
        x = binario_para_real(cromossomo, lim_inf, lim_sup)
        fx = sphere_1d(x)
        reais = (x,)

    elif nome_funcao == "Rastrigin (1D)":
        x = binario_para_real(cromossomo, lim_inf, lim_sup)
        fx = rastrigin_1d(x)
        reais = (x,)

    elif nome_funcao == "Rosenbrock (2D)":
        meio = len(cromossomo) // 2
        x1 = binario_para_real(cromossomo[:meio], lim_inf, lim_sup)
        x2 = binario_para_real(cromossomo[meio:], lim_inf, lim_sup)
        fx = rosenbrock_2d(x1, x2)
        reais = (x1, x2)

    fitness = 1.0 / (1.0 + fx)
    return fitness, fx, reais


# ==============================================================================
# 3. OPERADORES GENÉTICOS (Seleção por Roleta, Crossover 1-Ponto, Bit-Flip)
# ==============================================================================
def selecao_roleta(populacao, notas_fitness):
    soma_fitness = np.sum(notas_fitness)
    if soma_fitness == 0:
        return populacao[np.random.randint(len(populacao))].copy()
    probabilidades = notas_fitness / soma_fitness
    idx = np.random.choice(len(populacao), p=probabilidades)
    return populacao[idx].copy()


def crossover_um_ponto(pai1, pai2, taxa_crossover=0.85):
    if np.random.rand() < taxa_crossover and len(pai1) > 1:
        ponto = np.random.randint(1, len(pai1))
        filho1 = np.concatenate([pai1[:ponto], pai2[ponto:]])
        filho2 = np.concatenate([pai2[:ponto], pai1[ponto:]])
        return filho1, filho2
    return pai1.copy(), pai2.copy()


def mutacao_bitflip(cromossomo, taxa_mutacao=0.03):
    for i in range(len(cromossomo)):
        if np.random.rand() < taxa_mutacao:
            cromossomo[i] = 1 - cromossomo[i]
    return cromossomo


# ==============================================================================
# 4. MOTOR DO ALGORITMO GENÉTICO
# ==============================================================================
def executar_ag_benchmark(
    nome_funcao,
    total_bits,
    lim_inf,
    lim_sup,
    tam_pop=80,
    num_geracoes=200,
    taxa_crossover=0.85,
    taxa_mutacao=0.03,
    num_elite=2,
    semente=42,
):
    np.random.seed(semente)
    populacao = criar_populacao_binaria(tam_pop, total_bits)

    historico_melhor_fitness = []
    melhor_fitness_global = -np.inf
    melhor_fx = None
    melhores_reais = None

    for _ in range(num_geracoes):
        avaliacoes = [
            avaliar_individuo(ind, nome_funcao, lim_inf, lim_sup) for ind in populacao
        ]
        notas = np.array([av[0] for av in avaliacoes])

        idx_melhor = np.argmax(notas)
        if notas[idx_melhor] > melhor_fitness_global:
            melhor_fitness_global = notas[idx_melhor]
            melhor_fx = avaliacoes[idx_melhor][1]
            melhores_reais = avaliacoes[idx_melhor][2]

        historico_melhor_fitness.append(melhor_fitness_global)

        # Elitismo
        indices_ordenados = np.argsort(notas)[::-1]
        nova_populacao = [populacao[i].copy() for i in indices_ordenados[:num_elite]]

        # Reprodução
        while len(nova_populacao) < tam_pop:
            pai1 = selecao_roleta(populacao, notas)
            pai2 = selecao_roleta(populacao, notas)

            filho1, filho2 = crossover_um_ponto(pai1, pai2, taxa_crossover)
            filho1 = mutacao_bitflip(filho1, taxa_mutacao)
            filho2 = mutacao_bitflip(filho2, taxa_mutacao)

            nova_populacao.append(filho1)
            if len(nova_populacao) < tam_pop:
                nova_populacao.append(filho2)

        populacao = np.array(nova_populacao)

    return {
        "melhor_fitness": melhor_fitness_global,
        "melhor_fx": melhor_fx,
        "melhores_reais": melhores_reais,
        "historico": historico_melhor_fitness,
    }


# ==============================================================================
# 5. EXPERIMENTOS FINAIS (5 EXECUÇÕES INDEPENDENTES + TABELA ESTATÍSTICA)
# ==============================================================================
if __name__ == "__main__":
    SEMENTES = [42, 100, 2026, 7, 99]  # 5 execuções independentes exigidas
    TAM_POP = 80
    GERACOES = 200
    BITS_POR_VAR = 16
    TAXA_CROSS = 0.85
    TAXA_MUT = 0.03
    ELITE = 2

    funcoes = [
        ("Sphere (1D)", BITS_POR_VAR, -5.12, 5.12),
        ("Rastrigin (1D)", BITS_POR_VAR, -5.12, 5.12),
        ("Rosenbrock (2D)", BITS_POR_VAR * 2, -5.0, 10.0),
    ]

    print("=" * 95)
    print("RELATÓRIO EXPERIMENTAL FINAL - FUNÇÕES DE BENCHMARK (5 EXECUÇÕES POR FUNÇÃO)")
    print(f"Parâmetros: Pop={TAM_POP} | Gerações={GERACOES} | Bits/var={BITS_POR_VAR} | Cross={TAXA_CROSS} | Mut={TAXA_MUT}")
    print("=" * 95)
    print(f"{'Função':<18} | {'Melhor Fit':>10} | {'Média Fit':>10} | {'Desv.Pad':>10} | {'Melhor f(x)':>12} | {'Tempo(s)':>8}")
    print("-" * 95)

    plt.figure(figsize=(9, 4.5))

    for nome, bits, inf, sup in funcoes:
        fitness_execucoes = []
        fx_execucoes = []
        tempos = []
        historicos = []

        for semente in SEMENTES:
            t0 = time.time()
            res = executar_ag_benchmark(
                nome,
                bits,
                inf,
                sup,
                tam_pop=TAM_POP,
                num_geracoes=GERACOES,
                taxa_crossover=TAXA_CROSS,
                taxa_mutacao=TAXA_MUT,
                num_elite=ELITE,
                semente=semente,
            )
            tempos.append(time.time() - t0)
            fitness_execucoes.append(res["melhor_fitness"])
            fx_execucoes.append(res["melhor_fx"])
            historicos.append(res["historico"])

        melhor_fit = np.max(fitness_execucoes)
        media_fit = np.mean(fitness_execucoes)
        desvio_fit = np.std(fitness_execucoes)
        melhor_fx = np.min(fx_execucoes)
        tempo_medio = np.mean(tempos)

        print(f"{nome:<18} | {melhor_fit:>10.6f} | {media_fit:>10.6f} | {desvio_fit:>10.6f} | {melhor_fx:>12.6f} | {tempo_medio:>8.4f}")

        curva_media = np.mean(historicos, axis=0)
        plt.plot(curva_media, label=nome)

    print("=" * 95)

    plt.axhline(y=1.0, color="red", linestyle="--", label="Fitness Ótimo (1.0)")
    plt.title("Convergência Média do Fitness - Funções de Benchmark (5 Sementes)")
    plt.xlabel("Geração")
    plt.ylabel("Fitness Médio (1 / (1 + f(x)))")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("evolucao_benchmarks.png", dpi=150)
    plt.show()