"""
Модуль для генерации тестовых данных для экспериментов с плотными матрицами
"""

import random
from vector import Vector
from dense_matrix import DenseMatrix


def generate_dense_matrix(n: int, low: float = -10.0, high: float = 10.0, 
                          seed: int = None) -> DenseMatrix:
    """
    Генерирует плотную матрицу со случайными элементами в заданном диапазоне
    
    Args:
        n: размер матрицы
        low: минимальное значение элементов
        high: максимальное значение элементов
        seed: начальное значение для генератора случайных чисел
    
    Returns:
        DenseMatrix: случайная плотная матрица
    """
    if seed is not None:
        random.seed(seed)
    
    matrix = DenseMatrix(n)
    matrix.fill_random(low, high, seed)
    
    return matrix


def generate_well_conditioned_dense_matrix(n: int, low: float = -10.0, high: float = 10.0,
                                            dominance_factor: float = 2.0,
                                            seed: int = None) -> DenseMatrix:
    """
    Генерирует хорошо обусловленную плотную матрицу (диагонально доминирующую)
    
    Args:
        n: размер матрицы
        low: минимальное значение для недиагональных элементов
        high: максимальное значение для недиагональных элементов
        dominance_factor: коэффициент диагонального преобладания (чем больше, тем лучше обусловленность)
        seed: начальное значение для генератора случайных чисел
    
    Returns:
        DenseMatrix: хорошо обусловленная плотная матрица
    """
    if seed is not None:
        random.seed(seed)
    
    matrix = DenseMatrix(n)
    matrix.fill_diagonally_dominant(low, high, dominance_factor, seed)
    
    return matrix


def generate_ill_conditioned_dense_matrix(n: int, low: float = -10.0, high: float = 10.0,
                                           seed: int = None, 
                                           dominance_factor: float = 1.001) -> DenseMatrix:
    """
    Генерирует плохо обусловленную плотную матрицу (слабо доминирующую или без доминирования)
    
    Args:
        n: размер матрицы
        low: минимальное значение для недиагональных элементов
        high: максимальное значение для недиагональных элементов
        seed: начальное значение для генератора случайных чисел
        dominance_factor: коэффициент преобладания (чем ближе к 1.0, тем хуже обусловленность)
    
    Returns:
        DenseMatrix: плохо обусловленная плотная матрица
    """
    if seed is not None:
        random.seed(seed)
    
    matrix = DenseMatrix(n)
    matrix.fill_diagonally_dominant(low, high, dominance_factor=dominance_factor, seed=seed)
    
    return matrix


def generate_random_solution(n: int, low: float = -5.0, high: float = 5.0, 
                             seed: int = None) -> Vector:
    """
    Генерирует случайное решение в заданном диапазоне
    
    Args:
        n: размер вектора
        low: минимальное значение
        high: максимальное значение
        seed: начальное значение для генератора случайных чисел
    
    Returns:
        Vector: случайный вектор решения
    """
    if seed is not None:
        random.seed(seed)
    
    x = Vector(n)
    x.fill_random(low, high)
    
    return x


def read_dense_matrix_from_file(filename: str) -> tuple[DenseMatrix, Vector]:
    """
    Чтение плотной матрицы и вектора правой части из файла
    
    Формат файла:
    - n строк с n числами (матрица A)
    - 1 строка с n числами (вектор b)
    
    Args:
        filename: имя файла с данными
    
    Returns:
        tuple: (матрица, вектор_правой_части)
    """
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Фильтруем пустые строки (игнорируем пробельные строки)
    data_lines = []
    for line in lines:
        line = line.strip()
        if line:  # Если строка не пустая после удаления пробелов
            data_lines.append(line)
    
    # Определяем размер матрицы по количеству строк
    # Последняя строка - это вектор правой части b, поэтому размер = количество строк - 1
    n = len(data_lines) - 1
    
    if n <= 0:
        raise ValueError("Неверный формат файла: недостаточно данных")
    
    # Создаем матрицу размера n x n
    A = DenseMatrix(n)
    
    # Читаем матрицу A (первые n строк файла)
    for i in range(n):
        # Разбиваем строку на числа (разделитель - пробел)
        values = list(map(float, data_lines[i].split()))
        # Проверяем, что в строке ровно n чисел
        if len(values) != n:
            raise ValueError(f"Строка {i+1}: ожидалось {n} чисел, получено {len(values)}")
        
        # Заполняем i-ю строку матрицы (индексация в матрице начинается с 1)
        for j in range(n):
            A[i + 1, j + 1] = values[j]
    
    # Читаем вектор правой части b (последняя строка файла)
    b = Vector(n)
    values = list(map(float, data_lines[n].split()))
    # Проверяем, что в строке ровно n чисел
    if len(values) != n:
        raise ValueError(f"Вектор правой части: ожидалось {n} чисел, получено {len(values)}")
    
    # Заполняем вектор правой части (индексация начинается с 1)
    for i in range(n):
        b[i + 1] = values[i]
    
    return A, b
