import math
import random
import time
import matplotlib.pyplot as plt
import numpy as np

def linear_search_max(array):
    start_time = time.perf_counter()
    max_idx, max_val = 0, array[0]
    for i, val in enumerate(array):
        if val > max_val:
            max_idx, max_val = i, val
    elapsed_time = time.perf_counter() - start_time
    return max_idx, max_val, elapsed_time, len(array)

def genetic_search_max(
    array, pop_size=40, max_generations=80, mutation_rate=0.03, patience=15):
    start_time = time.perf_counter()
    checks_count = 0
    n = len(array)
    def get_fitness(index):
        nonlocal checks_count
        checks_count += 1
        return array[index]
    actual_pop_size = min(pop_size, n)
    population = [random.randint(0, n - 1) for _ in range(actual_pop_size)]
    best_individual = population[0]
    best_fitness = get_fitness(best_individual)
    stagnation_counter = 0
    for gen in range(1, max_generations + 1):
        current_best = max(population, key=get_fitness)
        current_fitness = get_fitness(current_best)
        if current_fitness > best_fitness:
            best_fitness = current_fitness
            best_individual = current_best
            stagnation_counter = 0
        else:
            stagnation_counter += 1
        if patience is not None and stagnation_counter >= patience:
            break
        def tournament():
            k = min(3, len(population))
            candidates = random.sample(population, k)
            return max(candidates, key=get_fitness)
        new_population = [best_individual]
        while len(new_population) < actual_pop_size:
            p1 = tournament()
            p2 = tournament()
            child = random.randint(min(p1, p2), max(p1, p2))
            if random.random() < mutation_rate:
                offset = random.randint(-max(1, n // 100), max(1, n // 100))
                child = (child + offset) % n
            new_population.append(child)
        population = new_population
    elapsed_time = time.perf_counter() - start_time
    return best_individual, best_fitness, elapsed_time, checks_count

if __name__ == "__main__":
    sizes = [ 10,50,100,500,1_000,5_000,10_000,50_000,100_000,500_000,]
    lin_times, ga_times = [], []
    lin_checks, ga_checks = [], []
    accuracies = []
    headers = ["Размер (N)","Линейный max","ГА max","Время Лин (с)","Время ГА (с)","Проверок Лин","Проверок ГА","Точность ГА",]
    rows = []
    for size in sizes:
        arr = np.random.randint(0, 1_000_000, size=size)
        _, lin_val, lt, lc = linear_search_max(arr)
        _, ga_val, gt, gc = genetic_search_max(arr)
        acc = (ga_val / lin_val) * 100
        lin_times.append(lt)
        ga_times.append(gt)
        lin_checks.append(lc)
        ga_checks.append(gc)
        accuracies.append(acc)
        rows.append( [  f"{size:,}",
                f"{lin_val}",
                f"{ga_val}",
                f"{lt:.6f}",
                f"{gt:.6f}",
                f"{lc:,}",
                f"{gc:,}",
                f"{acc:.2f}%",  ]  )
    col_widths = [12, 14, 12, 14, 14, 14, 14, 13]
    def format_row(row):
        return ( "| "+ " | ".join( f"{str(val):<{w}}" for val, w in zip(row, col_widths) ) + " |" )
    sep_line = ( "+-" + "-+-".join("-" * w for w in col_widths) + "-+"  )
    table_text = []
    table_text.append(sep_line)
    table_text.append(format_row(headers))
    table_text.append(sep_line)
    for r in rows:
        table_text.append(format_row(r))
    table_text.append(sep_line)
    full_table = "\n".join(table_text)
    print(full_table)
    with open("results_table.txt", "w", encoding="utf-8") as f:
        f.write(full_table)
    plt.figure(figsize=(9, 5))
    plt.plot(sizes, lin_times, "bo-", linewidth=2,markersize=6, label="Линейный поиск", )
    plt.plot(sizes,  ga_times, "ro-", linewidth=2, markersize=6, label="Генетический алгоритм",  )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Размер массива (N, лог. шкала)", fontsize=11)
    plt.ylabel("Время работы в сек (лог. шкала)", fontsize=11)
    plt.title("Сравнение времени выполнения (шкала 10 - 500 000)", fontsize=12 )
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.figure(figsize=(9, 5))
    plt.plot(sizes,lin_checks,"b^-",linewidth=2,markersize=6,label="Линейный поиск ($O(N)$)", )
    plt.plot(sizes,ga_checks,"rs-",linewidth=2,markersize=6,label="Генетический алгоритм (с Patience)",  )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Размер массива (N, лог. шкала)", fontsize=11)
    plt.ylabel("Число проверок элементов (лог. шкала)", fontsize=11)
    plt.title("Нагрузка на память (Количество проверок элементов)", fontsize=12, )
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.figure(figsize=(9, 5))
    plt.plot(sizes, accuracies,"go-",linewidth=2, markersize=6, label="Точность ГА (%)", )
    plt.xscale("log")
    plt.ylim(90, 101)
    plt.xlabel("Размер массива (N, лог. шкала)", fontsize=11)
    plt.ylabel("Точность относительно истинного максимума (%)", fontsize=11)
    plt.title("Стабильность точности ГА при росте массива", fontsize=12)
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()

    plt.show()