CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O2
TARGET = gaussian_method
SOURCES = main.cpp gaussian_method.cpp
OBJECTS = $(SOURCES:.cpp=.o)

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(OBJECTS) -o $(TARGET)

%.o: %.cpp gaussian_method.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJECTS) $(TARGET)

.PHONY: all clean


