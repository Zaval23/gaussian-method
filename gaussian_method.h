#ifndef GAUSSIAN_METHOD_H
#define GAUSSIAN_METHOD_H

#include <vector>
#include <string>
#include <random>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <algorithm>

// Класс для работы с векторами (индексация с 1)
class Vector {
private:
    std::vector<double> data;  // data[0] не используется, индексация с 1
    int n;  // Размерность вектора

public:
    Vector(int size, double fill = 0.0);
    int size() const;
    double& operator[](int i);
    const double& operator[](int i) const;
    Vector operator+(const Vector& other) const;
    Vector operator-(const Vector& other) const;
    double dot(const Vector& other) const;
    double norm() const;  // Максимальная норма
    void fillRandom(double low = -10.0, double high = 10.0, int seed = 0);
    std::string toString() const;
};

// Класс для работы с плотными матрицами (индексация с 1)
class DenseMatrix {
private:
    std::vector<std::vector<double>> data;  // data[0][*] и data[*][0] не используются
    int n;  // Размер матрицы n x n

public:
    DenseMatrix(int size, double fill = 0.0);
    int getSize() const;
    double& operator()(int i, int j);
    const double& operator()(int i, int j) const;
    DenseMatrix operator+(const DenseMatrix& other) const;
    DenseMatrix operator-(const DenseMatrix& other) const;
    Vector multiply(const Vector& x) const;
    void fillRandom(double low = -10.0, double high = 10.0, int seed = 0);
    void fillDiagonallyDominant(double low = -10.0, double high = 10.0, 
                                double dominanceFactor = 2.0, int seed = 0);
    bool readFromFile(const std::string& filename);
    void readFromConsole();
    void writeToFile(const std::string& filename) const;
    std::string toString() const;
    DenseMatrix copy() const;
};

// Метод Гаусса для решения системы Ax = b
Vector gaussianElimination(const DenseMatrix& A, const Vector& b);

// Вычисление погрешностей
std::pair<double, double> calculateErrors(const Vector& xComputed, const Vector& xExact);

// Генерация данных
DenseMatrix generateDenseMatrix(int n, double low = -10.0, double high = 10.0, int seed = 0);
DenseMatrix generateWellConditionedMatrix(int n, double low = -10.0, double high = 10.0,
                                          double dominanceFactor = 2.0, int seed = 0);
DenseMatrix generateIllConditionedMatrix(int n, double low = -10.0, double high = 10.0,
                                         int seed = 0, double dominanceFactor = 1.001);
Vector generateRandomSolution(int n, double low = -5.0, double high = 5.0, int seed = 0);
std::pair<DenseMatrix, Vector> readMatrixFromFile(const std::string& filename);

// Эксперименты
std::pair<double, double> singleExperiment(const DenseMatrix& A, const Vector& xExact);
void computationalExperiment(const std::vector<int>& sizes, int numTrials = 5);
void conditionExperiment(const std::vector<int>& sizes, int numTrials = 3);
void tableExperimentByRange(bool wellConditioned, int numTrials = 10, int maxSize = 512);

// Пользовательский интерфейс
void showMenu();
void testFromFile();
void singleTest();
void sizeDependencyTest();
void tableExperiment();
void conditionTest();
void mainLoop();

#endif // GAUSSIAN_METHOD_H


