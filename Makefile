CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O2

TARGET = neural_net
SRCS = main.cpp neural_net.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRCS) -lm

clean:
	rm -f $(TARGET)
