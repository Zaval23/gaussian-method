#include "gaussian_method.h"
#include <sstream>
#include <stdexcept>

// ========== Vector Implementation ==========

Vector::Vector(int size, double fill) : n(size) {
    data.resize(n + 1, fill);  // Индексация с 1, data[0] не используется
}

int Vector::size() const {
    return n;
}

double& Vector::operator[](int i) {
    return data[i];
}

const double& Vector::operator[](int i) const {
    return data[i];
}

Vector Vector::operator+(const Vector& other) const {
    if (n != other.n) {
        throw std::runtime_error("Размеры векторов должны совпадать");
    }
    Vector res(n);
    for (int i = 1; i <= n; i++) {
        res[i] = data[i] + other[i];
    }
    return res;
}

Vector Vector::operator-(const Vector& other) const {
    if (n != other.n) {
        throw std::runtime_error("Размеры векторов должны совпадать");
    }
    Vector res(n);
    for (int i = 1; i <= n; i++) {
        res[i] = data[i] - other[i];
    }
    return res;
}

double Vector::dot(const Vector& other) const {
    if (n != other.n) {
        throw std::runtime_error("Размеры векторов должны совпадать");
    }
    double sum = 0.0;
    for (int i = 1; i <= n; i++) {
        sum += data[i] * other[i];
    }
    return sum;
}

double Vector::norm() const {
    double maxVal = 0.0;
    for (int i = 1; i <= n; i++) {
        double absVal = std::abs(data[i]);
        if (absVal > maxVal) {
            maxVal = absVal;
        }
    }
    return maxVal;
}

void Vector::fillRandom(double low, double high, int seed) {
    std::mt19937 gen(seed == 0 ? std::random_device{}() : seed);
    std::uniform_real_distribution<double> dist(low, high);
    for (int i = 1; i <= n; i++) {
        data[i] = dist(gen);
    }
}

std::string Vector::toString() const {
    std::ostringstream oss;
    for (int i = 1; i <= n; i++) {
        if (i > 1) oss << " ";
        oss << std::fixed << std::setprecision(4) << data[i];
    }
    return oss.str();
}

// ========== DenseMatrix Implementation ==========

DenseMatrix::DenseMatrix(int size, double fill) : n(size) {
    data.resize(n + 1);
    for (int i = 0; i <= n; i++) {
        data[i].resize(n + 1, fill);
    }
}

int DenseMatrix::getSize() const {
    return n;
}

double& DenseMatrix::operator()(int i, int j) {
    return data[i][j];
}

const double& DenseMatrix::operator()(int i, int j) const {
    return data[i][j];
}

DenseMatrix DenseMatrix::operator+(const DenseMatrix& other) const {
    if (n != other.n) {
        throw std::runtime_error("Размеры матриц должны совпадать");
    }
    DenseMatrix result(n);
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            result(i, j) = data[i][j] + other(i, j);
        }
    }
    return result;
}

DenseMatrix DenseMatrix::operator-(const DenseMatrix& other) const {
    if (n != other.n) {
        throw std::runtime_error("Размеры матриц должны совпадать");
    }
    DenseMatrix result(n);
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            result(i, j) = data[i][j] - other(i, j);
        }
    }
    return result;
}

Vector DenseMatrix::multiply(const Vector& x) const {
    if (x.size() != n) {
        throw std::runtime_error("Размерность вектора не совпадает с размером матрицы");
    }
    Vector result(n);
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            result[i] += data[i][j] * x[j];
        }
    }
    return result;
}

void DenseMatrix::fillRandom(double low, double high, int seed) {
    std::mt19937 gen(seed == 0 ? std::random_device{}() : seed);
    std::uniform_real_distribution<double> dist(low, high);
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            data[i][j] = dist(gen);
        }
    }
}

void DenseMatrix::fillDiagonallyDominant(double low, double high, 
                                         double dominanceFactor, int seed) {
    std::mt19937 gen(seed == 0 ? std::random_device{}() : seed);
    std::uniform_real_distribution<double> dist(low, high);
    std::uniform_real_distribution<double> distSmall(0.0, 1.0);
    
    for (int i = 1; i <= n; i++) {
        double rowSum = 0.0;
        for (int j = 1; j <= n; j++) {
            if (i != j) {
                data[i][j] = dist(gen);
                rowSum += std::abs(data[i][j]);
            } else {
                data[i][j] = 0.0;
            }
        }
        data[i][i] = rowSum * dominanceFactor + distSmall(gen);
    }
}

bool DenseMatrix::readFromFile(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        return false;
    }
    
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        // Удаляем пробелы в начале и конце
        line.erase(0, line.find_first_not_of(" \t"));
        line.erase(line.find_last_not_of(" \t") + 1);
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    
    if (lines.size() != n) {
        return false;
    }
    
    for (int i = 0; i < n; i++) {
        std::istringstream iss(lines[i]);
        for (int j = 0; j < n; j++) {
            double val;
            if (!(iss >> val)) {
                return false;
            }
            data[i + 1][j + 1] = val;
        }
    }
    
    return true;
}

void DenseMatrix::readFromConsole() {
    std::cout << "Введите матрицу " << n << "x" << n << ":\n";
    for (int i = 1; i <= n; i++) {
        std::cout << "Строка " << i << ": ";
        std::string line;
        std::getline(std::cin, line);
        std::istringstream iss(line);
        for (int j = 1; j <= n; j++) {
            double val;
            if (!(iss >> val)) {
                throw std::runtime_error("Ошибка чтения данных");
            }
            data[i][j] = val;
        }
    }
}

void DenseMatrix::writeToFile(const std::string& filename) const {
    std::ofstream file(filename);
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            if (j > 1) file << " ";
            file << std::fixed << std::setprecision(6) << data[i][j];
        }
        file << "\n";
    }
}

std::string DenseMatrix::toString() const {
    std::ostringstream oss;
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            if (j > 1) oss << " ";
            oss << std::fixed << std::setprecision(4) << std::setw(8) << data[i][j];
        }
        if (i < n) oss << "\n";
    }
    return oss.str();
}

DenseMatrix DenseMatrix::copy() const {
    DenseMatrix result(n);
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            result(i, j) = data[i][j];
        }
    }
    return result;
}

// ========== Gaussian Elimination ==========

Vector gaussianElimination(const DenseMatrix& A, const Vector& b) {
    int n = A.getSize();
    if (b.size() != n) {
        throw std::runtime_error("Размер вектора не совпадает с размером матрицы");
    }
    
    DenseMatrix A_copy = A.copy();
    Vector b_copy(n);
    for (int i = 1; i <= n; i++) {
        b_copy[i] = b[i];
    }
    
    // Прямой ход
    for (int k = 1; k < n; k++) {
        if (std::abs(A_copy(k, k)) < 1e-15) {
            throw std::runtime_error("Матрица вырождена: ведущий элемент близок к нулю");
        }
        
        for (int i = k + 1; i <= n; i++) {
            double l_ik = A_copy(i, k) / A_copy(k, k);
            
            for (int j = k + 1; j <= n; j++) {
                A_copy(i, j) = A_copy(i, j) - l_ik * A_copy(k, j);
            }
            b_copy[i] = b_copy[i] - l_ik * b_copy[k];
            A_copy(i, k) = 0.0;
        }
    }
    
    if (std::abs(A_copy(n, n)) < 1e-15) {
        throw std::runtime_error("Матрица вырождена: ведущий элемент близок к нулю");
    }
    
    // Обратный ход
    Vector x(n);
    x[n] = b_copy[n] / A_copy(n, n);
    
    for (int i = n - 1; i >= 1; i--) {
        double s = 0.0;
        for (int j = i + 1; j <= n; j++) {
            s += A_copy(i, j) * x[j];
        }
        x[i] = (b_copy[i] - s) / A_copy(i, i);
    }
    
    return x;
}

// ========== Error Calculation ==========

std::pair<double, double> calculateErrors(const Vector& xComputed, const Vector& xExact) {
    int n = xComputed.size();
    if (xExact.size() != n) {
        throw std::runtime_error("Размеры векторов должны совпадать");
    }
    
    double machineEpsilon = std::sqrt(1e-15);
    Vector absErrors(n);
    Vector relErrors(n);
    
    for (int i = 1; i <= n; i++) {
        double absError = std::abs(xComputed[i] - xExact[i]);
        absErrors[i] = absError;
        
        if (std::abs(xExact[i]) < machineEpsilon) {
            relErrors[i] = absError;
        } else {
            relErrors[i] = absError / std::abs(xExact[i]);
        }
    }
    
    return std::make_pair(absErrors.norm(), relErrors.norm());
}

// ========== Data Generation ==========

DenseMatrix generateDenseMatrix(int n, double low, double high, int seed) {
    DenseMatrix matrix(n);
    matrix.fillRandom(low, high, seed);
    return matrix;
}

DenseMatrix generateWellConditionedMatrix(int n, double low, double high,
                                          double dominanceFactor, int seed) {
    DenseMatrix matrix(n);
    matrix.fillDiagonallyDominant(low, high, dominanceFactor, seed);
    return matrix;
}

DenseMatrix generateIllConditionedMatrix(int n, double low, double high,
                                        int seed, double dominanceFactor) {
    DenseMatrix matrix(n);
    matrix.fillDiagonallyDominant(low, high, dominanceFactor, seed);
    return matrix;
}

Vector generateRandomSolution(int n, double low, double high, int seed) {
    Vector x(n);
    x.fillRandom(low, high, seed);
    return x;
}

std::pair<DenseMatrix, Vector> readMatrixFromFile(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Файл не найден");
    }
    
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        // Удаляем пробелы в начале и конце
        size_t start = line.find_first_not_of(" \t");
        if (start == std::string::npos) continue;
        size_t end = line.find_last_not_of(" \t");
        line = line.substr(start, end - start + 1);
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    
    if (lines.empty()) {
        throw std::runtime_error("Файл пуст");
    }
    
    // Определяем размер матрицы по первой строке
    std::istringstream firstLine(lines[0]);
    int count = 0;
    double dummy;
    while (firstLine >> dummy) count++;
    
    if (count == 0) {
        throw std::runtime_error("Неверный формат файла");
    }
    
    int n = count;
    
    // Проверяем, что есть n строк для матрицы и 1 строка для вектора
    if (lines.size() < n + 1) {
        throw std::runtime_error("Недостаточно данных в файле");
    }
    
    DenseMatrix A(n);
    for (int i = 0; i < n; i++) {
        std::istringstream iss(lines[i]);
        for (int j = 0; j < n; j++) {
            double val;
            if (!(iss >> val)) {
                throw std::runtime_error("Ошибка чтения матрицы");
            }
            A(i + 1, j + 1) = val;
        }
    }
    
    Vector b(n);
    std::istringstream iss(lines[n]);
    for (int i = 0; i < n; i++) {
        double val;
        if (!(iss >> val)) {
            throw std::runtime_error("Ошибка чтения вектора");
        }
        b[i + 1] = val;
    }
    
    return std::make_pair(A, b);
}

// ========== Experiments ==========

std::pair<double, double> singleExperiment(const DenseMatrix& A, const Vector& xExact) {
    Vector b = A.multiply(xExact);
    Vector xComputed = gaussianElimination(A, b);
    return calculateErrors(xComputed, xExact);
}

void computationalExperiment(const std::vector<int>& sizes, int numTrials) {
    std::cout << "\nВычислительный эксперимент: зависимость от размера системы\n";
    std::cout << std::string(70, '=') << "\n";
    std::cout << std::left << std::setw(10) << "Размер" 
              << std::setw(20) << "Абс. погр." 
              << std::setw(20) << "Отн. погр." << "\n";
    std::cout << std::string(70, '-') << "\n";
    
    for (int n : sizes) {
        std::vector<double> absErrors, relErrors;
        
        for (int trial = 0; trial < numTrials; trial++) {
            try {
                int seed = n * 1000 + trial;
                DenseMatrix A = generateWellConditionedMatrix(n, -10, 10, 2.0, seed);
                Vector xExact = generateRandomSolution(n, -5, 5, seed + 1);
                
                auto errors = singleExperiment(A, xExact);
                absErrors.push_back(errors.first);
                relErrors.push_back(errors.second);
            } catch (...) {
                continue;
            }
        }
        
        if (absErrors.empty()) {
            std::cout << std::left << std::setw(10) << n 
                      << "N/A (все матрицы вырождены)\n";
            continue;
        }
        
        double avgAbs = 0.0, avgRel = 0.0;
        for (size_t i = 0; i < absErrors.size(); i++) {
            avgAbs += absErrors[i];
            avgRel += relErrors[i];
        }
        avgAbs /= absErrors.size();
        avgRel /= relErrors.size();
        
        std::cout << std::left << std::setw(10) << n
                  << std::scientific << std::setprecision(2)
                  << std::setw(20) << avgAbs
                  << std::setw(20) << avgRel << "\n";
    }
    
    std::cout << std::string(70, '=') << "\n";
}

void conditionExperiment(const std::vector<int>& sizes, int numTrials) {
    std::cout << "\nИсследование влияния обусловленности матрицы на точность\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << std::left << std::setw(10) << "Размер"
              << std::setw(25) << "Хорошо обусл. (абс.)"
              << std::setw(25) << "Плохо обусл. (абс.)"
              << std::setw(15) << "Ухудшение" << "\n";
    std::cout << std::string(80, '-') << "\n";
    
    for (int n : sizes) {
        std::vector<double> absErrsGood, absErrsBad;
        
        for (int trial = 0; trial < numTrials; trial++) {
            try {
                int seed = n * 1000 + trial;
                Vector xExact = generateRandomSolution(n, -5, 5, seed + 1);
                
                DenseMatrix A_good = generateWellConditionedMatrix(n, -10, 10, 1000.0, seed);
                auto errGood = singleExperiment(A_good, xExact);
                absErrsGood.push_back(errGood.first);
                
                DenseMatrix A_bad = generateIllConditionedMatrix(n, -10, 10, seed, 1.0001);
                auto errBad = singleExperiment(A_bad, xExact);
                absErrsBad.push_back(errBad.first);
            } catch (...) {
                continue;
            }
        }
        
        if (absErrsGood.empty() || absErrsBad.empty()) {
            std::cout << std::left << std::setw(10) << n
                      << std::setw(25) << "N/A"
                      << std::setw(25) << "N/A"
                      << std::setw(15) << "N/A" << "\n";
            continue;
        }
        
        double avgGood = 0.0, avgBad = 0.0;
        for (double err : absErrsGood) avgGood += err;
        for (double err : absErrsBad) avgBad += err;
        avgGood /= absErrsGood.size();
        avgBad /= absErrsBad.size();
        
        double degradation = (avgGood > 0) ? avgBad / avgGood : 
                            (avgBad > 0 ? 1e10 : 1.0);
        
        std::cout << std::left << std::setw(10) << n
                  << std::scientific << std::setprecision(2)
                  << std::setw(25) << avgGood
                  << std::setw(25) << avgBad
                  << std::fixed << std::setprecision(1)
                  << std::setw(15) << degradation << "x\n";
    }
    
    std::cout << std::string(80, '=') << "\n";
}

void tableExperimentByRange(bool wellConditioned, int numTrials, int maxSize) {
    std::string conditionName = wellConditioned ? "Хорошо обусловленная" : "Плохо обусловленная";
    std::cout << "\n" << conditionName << " матрица:\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << std::left << std::setw(25) << "Диапазон значений"
              << std::setw(15) << "Размерность"
              << std::setw(20) << "Средняя погрешность" << "\n";
    std::cout << std::string(80, '-') << "\n";
    
    std::vector<std::pair<double, double>> ranges;
    double A = -0.1, B = 0.1;
    while (A >= -1000 && B <= 1000) {
        ranges.push_back({A, B});
        A *= 100;
        B *= 100;
    }
    
    std::vector<int> sizes;
    for (int n = 4; n <= maxSize; n *= 2) {
        sizes.push_back(n);
    }
    
    for (const auto& range : ranges) {
        for (int n : sizes) {
            double averageError = 0.0;
            int count = 0;
            
            for (int trial = 0; trial < numTrials; trial++) {
                try {
                    DenseMatrix matrix = wellConditioned ?
                        generateWellConditionedMatrix(n, range.first, range.second, 1000.0, n * 1000 + trial) :
                        generateIllConditionedMatrix(n, range.first, range.second, n * 1000 + trial, 1.0001);
                    
                    Vector exactX = generateRandomSolution(n, range.first, range.second, n * 1000 + trial + 1);
                    Vector f = matrix.multiply(exactX);
                    Vector x = gaussianElimination(matrix, f);
                    Vector errorVec = exactX - x;
                    averageError += errorVec.norm();
                    count++;
                } catch (...) {
                    continue;
                }
            }
            
            if (count > 0) {
                averageError /= count;
            } else {
                averageError = 1e10;
            }
            
            std::ostringstream rangeStr;
            rangeStr << "[" << std::fixed << std::setprecision(1) << range.first 
                     << " " << range.second << "]";
            
            std::cout << std::left << std::setw(25) << rangeStr.str()
                      << std::setw(15) << n;
            if (averageError >= 1e10) {
                std::cout << std::setw(20) << "N/A\n";
            } else {
                std::cout << std::scientific << std::setprecision(6)
                          << std::setw(20) << averageError << "\n";
            }
        }
    }
    
    std::cout << std::string(80, '=') << "\n";
}

// ========== User Interface ==========

void showMenu() {
    std::cout << "\n" << std::string(60, '=') << "\n";
    std::cout << "МЕТОД ГАУССА - СХЕМА ЕДИНСТВЕННОГО ДЕЛЕНИЯ\n";
    std::cout << "Вычислительные эксперименты\n";
    std::cout << std::string(60, '=') << "\n";
    std::cout << "1. Решить систему из файла\n";
    std::cout << "2. Одиночный эксперимент с пользовательскими параметрами\n";
    std::cout << "3. Исследование зависимости от размера системы\n";
    std::cout << "4. Таблица погрешностей для разных размеров\n";
    std::cout << "5. Исследование влияния обусловленности\n";
    std::cout << "0. Выход\n";
    std::cout << std::string(60, '-') << "\n";
}

void testFromFile() {
    std::cout << "Введите имя файла (или нажмите Enter для input_data_dense.txt): ";
    std::string filename;
    std::getline(std::cin, filename);
    if (filename.empty()) {
        filename = "input_data_dense.txt";
    }
    
    try {
        auto [A, b] = readMatrixFromFile(filename);
        int n = A.getSize();
        
        std::cout << "\nЗагружены данные из файла: " << filename << "\n";
        std::cout << "Размер системы: " << n << "\n";
        std::cout << "\nМатрица A:\n" << A.toString() << "\n";
        std::cout << "\nВектор правой части b: " << b.toString() << "\n";
        
        Vector x = gaussianElimination(A, b);
        std::cout << "\nРешение x: " << x.toString() << "\n";
        
        Vector Ax = A.multiply(x);
        std::cout << "\nПроверка корректности решения:\n";
        std::cout << "A * x = " << Ax.toString() << "\n";
        std::cout << "Исходный вектор b = " << b.toString() << "\n";
        Vector diff = Ax - b;
        std::cout << "Разность (A*x - b) = " << diff.toString() << "\n";
        std::cout << "Норма разности (невязка) = " 
                  << std::scientific << std::setprecision(2) 
                  << diff.norm() << "\n";
    } catch (const std::exception& e) {
        std::cout << "Ошибка: " << e.what() << "\n";
    }
}

void singleTest() {
    std::cout << "Одиночный вычислительный эксперимент (A)\n";
    std::cout << std::string(50, '-') << "\n";
    
    try {
        std::cout << "Введите размер системы (n): ";
        int n;
        std::cin >> n;
        std::cin.ignore();
        if (n <= 0) {
            std::cout << "Размер должен быть положительным числом!\n";
            return;
        }
        
        std::cout << "Введите минимальное значение элементов матрицы: ";
        double A_min, A_max;
        std::cin >> A_min;
        std::cout << "Введите максимальное значение элементов матрицы: ";
        std::cin >> A_max;
        std::cin.ignore();
        
        if (A_min >= A_max) {
            std::cout << "Минимальное значение должно быть меньше максимального!\n";
            return;
        }
        
        std::cout << "Введите минимальное значение решения: ";
        double x_min, x_max;
        std::cin >> x_min;
        std::cout << "Введите максимальное значение решения: ";
        std::cin >> x_max;
        std::cin.ignore();
        
        if (x_min >= x_max) {
            std::cout << "Минимальное значение решения должно быть меньше максимального!\n";
            return;
        }
        
        std::cout << "Введите коэффициент диагонального преобладания (>= 1.0, рекомендуется 2.0-3.0): ";
        double dominance;
        std::cin >> dominance;
        std::cin.ignore();
        if (dominance < 1.0) {
            std::cout << "Коэффициент должен быть >= 1.0!\n";
            return;
        }
        
        DenseMatrix A = generateWellConditionedMatrix(n, A_min, A_max, dominance, 123);
        Vector xExact = generateRandomSolution(n, x_min, x_max, 456);
        
        std::cout << "\nСгенерированная матрица (" << n << "x" << n << "):\n";
        std::cout << A.toString() << "\n";
        std::cout << "\nТочное решение: " << xExact.toString() << "\n";
        
        auto [absErr, relErr] = singleExperiment(A, xExact);
        
        std::cout << "\nРезультаты эксперимента:\n";
        std::cout << "Абсолютная погрешность: " 
                  << std::scientific << std::setprecision(2) << absErr << "\n";
        std::cout << "Относительная погрешность: " 
                  << std::scientific << std::setprecision(2) << relErr << "\n";
        
        Vector b = A.multiply(xExact);
        Vector xComputed = gaussianElimination(A, b);
        
        std::cout << "\nПодробная проверка решения:\n";
        std::cout << "Вычисленное решение: " << xComputed.toString() << "\n";
        std::cout << "Точное решение: " << xExact.toString() << "\n";
        Vector diff = xComputed - xExact;
        std::cout << "Разность (вычисленное - точное): " << diff.toString() << "\n";
    } catch (const std::exception& e) {
        std::cout << "Ошибка: " << e.what() << "\n";
    }
}

void sizeDependencyTest() {
    std::cout << "Исследование зависимости погрешности от размера системы\n";
    std::cout << std::string(60, '-') << "\n";
    
    std::cout << "Введите количество испытаний для каждого размера (по умолчанию 5): ";
    std::string input;
    std::getline(std::cin, input);
    int numTrials = input.empty() ? 5 : std::stoi(input);
    if (numTrials <= 0) numTrials = 5;
    
    std::vector<int> sizes = {4, 8, 16, 32, 64, 128, 256, 512};
    computationalExperiment(sizes, numTrials);
}

void tableExperiment() {
    std::cout << "Таблица погрешностей для разных диапазонов значений и размеров\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << "ВНИМАНИЕ: Для больших размеров вычисления могут занять значительное время!\n";
    std::cout << "Рекомендуется использовать максимальный размер 512 для быстрого тестирования.\n";
    std::cout << std::string(80, '=') << "\n";
    
    std::cout << "Введите количество испытаний для каждого сочетания (по умолчанию 10): ";
    std::string input;
    std::getline(std::cin, input);
    int numTrials = input.empty() ? 10 : std::stoi(input);
    if (numTrials <= 0) numTrials = 10;
    
    std::cout << "Введите максимальный размер матрицы (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, по умолчанию 512): ";
    std::getline(std::cin, input);
    int maxSize = input.empty() ? 512 : std::stoi(input);
    std::vector<int> validSizes = {4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    auto it = std::lower_bound(validSizes.begin(), validSizes.end(), maxSize);
    if (it != validSizes.end()) {
        maxSize = *it;
    } else {
        maxSize = 512;
    }
    
    std::cout << "\nИспользуется максимальный размер: " << maxSize << "\n";
    std::cout << "Начало вычислений...\n\n";
    
    tableExperimentByRange(true, numTrials, maxSize);
    tableExperimentByRange(false, numTrials, maxSize);
}

void conditionTest() {
    std::cout << "Исследование влияния обусловленности матрицы на точность\n";
    std::cout << std::string(60, '-') << "\n";
    
    std::vector<int> sizes = {2, 4, 8, 16, 32, 64, 128, 256, 512};
    conditionExperiment(sizes);
}

void mainLoop() {
    while (true) {
        showMenu();
        std::cout << "Выберите пункт меню: ";
        std::string choice;
        std::getline(std::cin, choice);
        
        if (choice == "1") {
            testFromFile();
            std::cout << "\nНажмите Enter для продолжения...";
            std::cin.ignore();
            std::cin.get();
        } else if (choice == "2") {
            singleTest();
            std::cout << "\nНажмите Enter для продолжения...";
            std::cin.ignore();
            std::cin.get();
        } else if (choice == "3") {
            sizeDependencyTest();
            std::cout << "\nНажмите Enter для продолжения...";
            std::cin.ignore();
            std::cin.get();
        } else if (choice == "4") {
            tableExperiment();
            std::cout << "\nНажмите Enter для продолжения...";
            std::cin.ignore();
            std::cin.get();
        } else if (choice == "5") {
            conditionTest();
            std::cout << "\nНажмите Enter для продолжения...";
            std::cin.ignore();
            std::cin.get();
        } else if (choice == "0") {
            std::cout << "Выход из программы.\n";
            break;
        } else {
            std::cout << "Неверный выбор! Попробуйте снова.\n";
        }
    }
}

