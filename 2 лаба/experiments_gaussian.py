"""
Модуль для проведения вычислительных экспериментов с методом Гаусса
"""

from vector import Vector
from dense_matrix import DenseMatrix
from gaussian_method import gaussian_elimination, calculate_errors
from data_generator_dense import (
    generate_dense_matrix,
    generate_well_conditioned_dense_matrix,
    generate_ill_conditioned_dense_matrix,
    generate_random_solution
)


def single_experiment(A: DenseMatrix, x_exact: Vector) -> tuple[float, float]:
    """
    Одиночный вычислительный эксперимент (A)
    
    Процедура:
    1. На входе - плотная матрица A и заранее известное точное решение x_exact
    2. Вычисляется соответствующий точному решению вектор правой части b = A * x_exact
    3. Вычисляется решение полученной системы методом Гаусса
    4. На выходе - абсолютная и относительная погрешности найденного решения
    
    Args:
        A: плотная матрица коэффициентов
        x_exact: заранее известное точное решение
    
    Returns:
        tuple: (абсолютная_погрешность, относительная_погрешность)
    """
    # Вычисляем соответствующий точному решению вектор правой части
    b = A.multiply(x_exact)
    
    # Вычисляем решение полученной системы методом Гаусса
    x_computed = gaussian_elimination(A, b)
    
    # Вычисляем погрешности
    abs_error, rel_error = calculate_errors(x_computed, x_exact)
    
    return abs_error, rel_error


def computational_experiment(sizes: list[int], num_trials: int = 5) -> list[tuple[int, float, float]]:
    """
    Вычислительный эксперимент для исследования зависимости погрешности от размера системы
    
    Проводит серию вычислительных экспериментов для различных размеров системы.
    Для каждого размера проводится num_trials испытаний, результаты усредняются.
    
    Args:
        sizes: список размеров систем для исследования (предпочтительно логарифмическая шкала)
        num_trials: количество испытаний для каждого размера (для усреднения)
    
    Returns:
        list: список кортежей (размер, средняя_абс_погр, средняя_отн_погр)
    """
    results = []
    
    print("\nВычислительный эксперимент: зависимость от размера системы")
    print("=" * 70)
    print(f"{'Размер':<10} {'Абс. погр.':<20} {'Отн. погр.':<20}")
    print("-" * 70)
    
    for n in sizes:
        abs_errors = []
        rel_errors = []
        
        for trial in range(num_trials):
            try:
                # Генерируем случайную хорошо обусловленную матрицу и решение
                # Используем seed для воспроизводимости результатов
                seed = n * 1000 + trial
                # Создаем диагонально доминирующую матрицу (хорошо обусловленную)
                A = generate_well_conditioned_dense_matrix(n, -10, 10, dominance_factor=2.0, seed=seed)
                # Генерируем случайное точное решение
                x_exact = generate_random_solution(n, -5, 5, seed + 1)
                
                # Проводим одиночный эксперимент: решаем систему и вычисляем погрешности
                abs_err, rel_err = single_experiment(A, x_exact)
                abs_errors.append(abs_err)
                rel_errors.append(rel_err)
            except ValueError as e:
                # Пропускаем вырожденные матрицы (если система неразрешима)
                print(f"  Предупреждение: размер {n}, испытание {trial+1} - {e}")
                continue
        
        # Если все матрицы оказались вырожденными, пропускаем этот размер
        if not abs_errors:
            print(f"{n:<10} {'N/A (все матрицы вырождены)':<50}")
            results.append((n, float('inf'), float('inf')))
            continue
        
        # Вычисляем средние значения погрешностей по всем испытаниям
        # Усреднение необходимо для получения статистически значимых результатов
        avg_abs_error = sum(abs_errors) / len(abs_errors)
        avg_rel_error = sum(rel_errors) / len(rel_errors)
        
        results.append((n, avg_abs_error, avg_rel_error))
        
        print(f"{n:<10} {avg_abs_error:<20.2e} {avg_rel_error:<20.2e}")
    
    print("=" * 70)
    return results


def condition_experiment(sizes: list[int], num_trials: int = 3) -> None:
    """
    Эксперимент для исследования влияния обусловленности матрицы на точность
    
    Для каждого размера системы:
    - генерируется хорошо обусловленная матрица
    - генерируется плохо обусловленная матрица
    - сравниваются погрешности решения
    
    Args:
        sizes: список размеров систем для исследования
        num_trials: количество испытаний для каждого размера
    """
    print("\nИсследование влияния обусловленности матрицы на точность")
    print("=" * 80)
    print(f"{'Размер':<10} {'Хорошо обусл. (абс.)':<25} {'Плохо обусл. (абс.)':<25} {'Ухудшение':<15}")
    print("-" * 80)
    
    for n in sizes:
        abs_errs_good = []
        abs_errs_bad = []
        
        for trial in range(num_trials):
            try:
                seed = n * 1000 + trial
                # Генерируем одно и то же точное решение для обоих экспериментов
                # Это необходимо для корректного сравнения результатов
                x_exact = generate_random_solution(n, -5, 5, seed + 1)
                
                # Хорошо обусловленная матрица (сильное диагональное преобладание)
                # Большой коэффициент преобладания (1000.0) обеспечивает очень хорошую обусловленность
                A_good = generate_well_conditioned_dense_matrix(n, -10, 10, 
                                                                 dominance_factor=1000.0, 
                                                                 seed=seed)
                abs_err_good, _ = single_experiment(A_good, x_exact)
                abs_errs_good.append(abs_err_good)
                
                # Плохо обусловленная матрица (слабое диагональное преобладание)
                # Коэффициент преобладания близок к 1.0, что ухудшает обусловленность
                A_bad = generate_ill_conditioned_dense_matrix(n, -10, 10, seed=seed, 
                                                              dominance_factor=1.0001)
                abs_err_bad, _ = single_experiment(A_bad, x_exact)
                abs_errs_bad.append(abs_err_bad)
                
            except ValueError as e:
                print(f"  Предупреждение: размер {n}, испытание {trial+1} - {e}")
                continue
        
        if not abs_errs_good or not abs_errs_bad:
            print(f"{n:<10} {'N/A':<25} {'N/A':<25} {'N/A':<15}")
            continue
        
        # Усредняем результаты по всем испытаниям для данного размера
        avg_abs_err_good = sum(abs_errs_good) / len(abs_errs_good)
        avg_abs_err_bad = sum(abs_errs_bad) / len(abs_errs_bad)
        
        # Вычисляем коэффициент ухудшения точности из-за плохой обусловленности
        # Показывает, во сколько раз увеличивается погрешность при ухудшении обусловленности
        if avg_abs_err_good > 0:
            degradation = avg_abs_err_bad / avg_abs_err_good
        else:
            # Если хорошо обусловленная матрица дала нулевую погрешность,
            # используем специальные значения
            degradation = float('inf') if avg_abs_err_bad > 0 else 1.0
        
        print(f"{n:<10} {avg_abs_err_good:<25.2e} {avg_abs_err_bad:<25.2e} {degradation:<15.1f}x")
    
    print("=" * 80)


def table_experiment_by_range(well_conditioned: bool = True, num_trials: int = 10, max_size: int = 512) -> None:
    """
    Таблица погрешностей для разных диапазонов значений и размеров
    
    Тестирует матрицы с разными диапазонами значений:
    - [-0.1, 0.1], [-10, 10], [-1000, 1000]
    И разными размерами: 4, 8, 16, 32, 64, 128, 256, 512 (по умолчанию до 512)
    
    Args:
        well_conditioned: True для хорошо обусловленных матриц, False для плохо обусловленных
        num_trials: количество испытаний для каждого сочетания (по умолчанию 10)
        max_size: максимальный размер матрицы (по умолчанию 512 для ускорения)
    """
    import sys
    
    condition_name = "Хорошо обусловленная" if well_conditioned else "Плохо обусловленная"
    print(f"\n{condition_name} матрица:")
    print("=" * 80)
    print(f"{'Диапазон значений':<25} {'Размерность':<15} {'Средняя погрешность':<20}")
    print("-" * 80)
    sys.stdout.flush()  # Принудительный вывод
    
    # Генерируем список диапазонов значений для тестирования
    # Используем логарифмическую шкалу: [-0.1, 0.1], [-10, 10], [-1000, 1000]
    ranges = []
    A = -0.1  # Нижняя граница
    B = 0.1   # Верхняя граница
    while A >= -1000 and B <= 1000:
        ranges.append((A, B))
        # Расширяем диапазон в 100 раз для следующей итерации
        A *= 100
        B *= 100
    
    # Генерируем список размеров для тестирования (степени двойки)
    sizes = []
    n = 4  # Начальный размер
    while n <= max_size:
        sizes.append(n)
        n *= 2  # Увеличиваем размер в 2 раза
    
    total_combinations = len(ranges) * len(sizes)
    current = 0
    
    for range_idx, (A, B) in enumerate(ranges):
        for size_idx, n in enumerate(sizes):
            current += 1
            
            # Показываем прогресс для больших размеров (где вычисления занимают много времени)
            if n >= 128:
                progress = (current / total_combinations) * 100
                print(f"\rВычисление: [{range_idx+1}/{len(ranges)}] диапазон, [{size_idx+1}/{len(sizes)}] размер (n={n}), прогресс: {progress:.1f}%...", end="", flush=True)
            
            # Переменные для накопления погрешностей
            average_error = 0.0
            count = 0  # Количество успешных испытаний
            
            # Проводим num_trials испытаний для усреднения результатов
            for trial in range(num_trials):
                try:
                    # Генерируем матрицу в зависимости от типа обусловленности
                    if well_conditioned:
                        # Хорошо обусловленная матрица (сильное диагональное преобладание)
                        matrix = generate_well_conditioned_dense_matrix(n, A, B, 
                                                                        dominance_factor=1000.0, 
                                                                        seed=int(n * 1000 + trial))
                    else:
                        # Плохо обусловленная матрица (слабое диагональное преобладание)
                        matrix = generate_ill_conditioned_dense_matrix(n, A, B, 
                                                                       seed=int(n * 1000 + trial),
                                                                       dominance_factor=1.0001)
                    
                    # Генерируем точное решение из того же диапазона, что и элементы матрицы
                    exact_x = generate_random_solution(n, A, B, seed=int(n * 1000 + trial + 1))
                    
                    # Вычисляем правую часть системы: f = A * x_exact
                    f = matrix.multiply(exact_x)
                    
                    # Решаем систему методом Гаусса
                    x = gaussian_elimination(matrix, f)
                    
                    # Вычисляем вектор погрешности и его норму
                    error_vector = exact_x - x
                    error = error_vector.norm()  # Максимальная абсолютная погрешность
                    
                    # Накапливаем погрешности для последующего усреднения
                    average_error += error
                    count += 1
                    
                except ValueError as e:
                    continue
                except Exception as e:
                    continue
            
            # Очищаем строку прогресса
            if n >= 128:
                print("\r" + " " * 80, end="\r", flush=True)
            
            if count > 0:
                average_error /= count
            else:
                average_error = float('inf')
            
            A_str = f"{A:>5.1f}" if abs(A) < 10 else f"{A:>5.0f}"
            B_str = f"{B:>4.1f}" if abs(B) < 10 else f"{B:>4.0f}"
            range_str = f"[{A_str} {B_str}]"
            
            if average_error == float('inf'):
                print(f"{range_str:<25} {n:<15} {'N/A':<20}")
            else:
                print(f"{range_str:<25} {n:<15} {average_error:<20.6e}")
            sys.stdout.flush()
    
    print("=" * 80)


def save_results_to_file(results: list[tuple[int, float, float]], filename: str) -> None:
    """
    Сохраняет результаты экспериментов в файл
    
    Формат:
    Размер | Абс. погр. | Отн. погр.
    
    Args:
        results: список результатов (размер, абс_погр, отн_погр)
        filename: имя файла для сохранения
    """
    with open(filename, "w", encoding="utf-8") as f:
        f.write("ИССЛЕДОВАНИЕ МЕТОДА ГАУССА (СХЕМА ЕДИНСТВЕННОГО ДЕЛЕНИЯ)\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'Размер':<10} {'Абс. погр.':<20} {'Отн. погр.':<20}\n")
        f.write("-" * 70 + "\n")
        for n, abs_err, rel_err in results:
            if abs_err == float('inf'):
                f.write(f"{n:<10} {'N/A':<20} {'N/A':<20}\n")
            else:
                f.write(f"{n:<10} {abs_err:<20.2e} {rel_err:<20.2e}\n")
        f.write("=" * 70 + "\n")
