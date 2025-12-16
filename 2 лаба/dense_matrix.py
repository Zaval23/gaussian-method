import random
import math
from vector import Vector


class DenseMatrix:
    """
    Класс для представления плотной матрицы размера n x n
    Использует индексирование начиная с 1 (для удобства работы с математическими формулами)
    
    Матрица хранится как двумерный список (n+1) x (n+1), где элементы [0][*] и [*][0] не используются,
    а элементы [1..n][1..n] содержат значения матрицы.
    """
    
    def __init__(self, n: int, fill: float = 0.0):
        """
        Создает матрицу n x n, заполненную значением fill
        
        Args:
            n: размер матрицы (количество строк и столбцов)
            fill: начальное значение для заполнения всех элементов матрицы
        """
        self.n = n  # Размер матрицы
        # Создаем матрицу (n+1) x (n+1) для индексирования с 1
        # Нулевые строка и столбец не используются
        self.data = [[fill] * (n + 1) for _ in range(n + 1)]
    
    def __getitem__(self, key):
        """Получение элемента матрицы A[i][j]"""
        if isinstance(key, tuple):
            i, j = key
            return self.data[i][j]
        return self.data[key]
    
    def __setitem__(self, key, value):
        """Установка элемента матрицы A[i][j] = value"""
        if isinstance(key, tuple):
            i, j = key
            self.data[i][j] = value
        else:
            self.data[key] = value
    
    def __add__(self, other: 'DenseMatrix') -> 'DenseMatrix':
        """Сложение двух матриц"""
        if self.n != other.n:
            raise ValueError("Размеры матриц должны совпадать")
        
        result = DenseMatrix(self.n)
        for i in range(1, self.n + 1):
            for j in range(1, self.n + 1):
                result[i, j] = self[i, j] + other[i, j]
        return result
    
    def __sub__(self, other: 'DenseMatrix') -> 'DenseMatrix':
        """Вычитание двух матриц"""
        if self.n != other.n:
            raise ValueError("Размеры матриц должны совпадать")
        
        result = DenseMatrix(self.n)
        for i in range(1, self.n + 1):
            for j in range(1, self.n + 1):
                result[i, j] = self[i, j] - other[i, j]
        return result
    
    def multiply(self, x: Vector) -> Vector:
        """
        Умножение матрицы на вектор: A * x
        
        Args:
            x: вектор размерности n
        
        Returns:
            Vector: результат умножения
        """
        if len(x) != self.n:
            raise ValueError(f"Размерность вектора ({len(x)}) не совпадает с размером матрицы ({self.n})")
        
        result = Vector(self.n)
        for i in range(1, self.n + 1):
            for j in range(1, self.n + 1):
                result[i] += self[i, j] * x[j]
        return result
    
    def fill_random(self, low: float = -10.0, high: float = 10.0, seed: int = None):
        """
        Заполнение матрицы случайными числами из заданного диапазона
        
        Args:
            low: минимальное значение
            high: максимальное значение
            seed: начальное значение для генератора случайных чисел
        """
        if seed is not None:
            random.seed(seed)
        
        for i in range(1, self.n + 1):
            for j in range(1, self.n + 1):
                self[i, j] = random.uniform(low, high)
    
    def fill_diagonally_dominant(self, low: float = -10.0, high: float = 10.0, 
                                  dominance_factor: float = 2.0, seed: int = None):
        """
        Заполнение матрицы случайными числами с обеспечением диагонального преобладания
        
        Args:
            low: минимальное значение для недиагональных элементов
            high: максимальное значение для недиагональных элементов
            dominance_factor: коэффициент преобладания (чем больше, тем лучше обусловленность)
            seed: начальное значение для генератора случайных чисел
        """
        if seed is not None:
            random.seed(seed)
        
        for i in range(1, self.n + 1):
            # Сначала заполняем недиагональные элементы строки i случайными значениями
            row_sum = 0.0  # Сумма модулей недиагональных элементов
            for j in range(1, self.n + 1):
                if i != j:
                    # Недиагональный элемент: случайное значение из диапазона
                    self[i, j] = random.uniform(low, high)
                    # Накапливаем сумму модулей для обеспечения диагонального преобладания
                    row_sum += abs(self[i, j])
                else:
                    # Диагональный элемент пока обнуляем (заполним позже)
                    self[i, j] = 0.0
            
            # Диагональный элемент делаем доминирующим
            # Условие диагонального преобладания: |a_ii| > sum(|a_ij|) для j≠i
            # Здесь: |a_ii| = row_sum * dominance_factor > row_sum (при dominance_factor > 1)
            self[i, i] = row_sum * dominance_factor + random.uniform(0, 1)
    
    def read_from_file(self, filename: str):
        """
        Считывание матрицы из файла
        
        Формат файла:
        - n строк, в каждой n чисел
        - числа разделены пробелами
        
        Args:
            filename: имя файла
        """
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        data_lines = [line.strip() for line in lines if line.strip()]
        n = len(data_lines)
        
        if n != self.n:
            raise ValueError(f"Размер матрицы в файле ({n}) не совпадает с размером объекта ({self.n})")
        
        for i in range(n):
            values = list(map(float, data_lines[i].split()))
            if len(values) != n:
                raise ValueError(f"Строка {i+1}: ожидалось {n} чисел, получено {len(values)}")
            
            for j in range(n):
                self[i + 1, j + 1] = values[j]
    
    def read_from_console(self):
        """Считывание матрицы с экрана (консоли)"""
        print(f"Введите матрицу {self.n}x{self.n}:")
        for i in range(1, self.n + 1):
            line = input(f"Строка {i}: ").strip()
            values = list(map(float, line.split()))
            if len(values) != self.n:
                raise ValueError(f"Строка {i}: ожидалось {self.n} чисел, получено {len(values)}")
            
            for j in range(1, self.n + 1):
                self[i, j] = values[j - 1]
    
    def write_to_file(self, filename: str):
        """
        Вывод матрицы в файл
        
        Args:
            filename: имя файла
        """
        with open(filename, 'w', encoding='utf-8') as f:
            for i in range(1, self.n + 1):
                row = [f"{self[i, j]:.6f}" for j in range(1, self.n + 1)]
                f.write(" ".join(row) + "\n")
    
    def __str__(self) -> str:
        """Строковое представление матрицы"""
        lines = []
        for i in range(1, self.n + 1):
            row = [f"{self[i, j]:8.4f}" for j in range(1, self.n + 1)]
            lines.append(" ".join(row))
        return "\n".join(lines)
    
    def copy(self) -> 'DenseMatrix':
        """Создание копии матрицы"""
        result = DenseMatrix(self.n)
        for i in range(1, self.n + 1):
            for j in range(1, self.n + 1):
                result[i, j] = self[i, j]
        return result
