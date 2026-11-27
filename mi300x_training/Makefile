CXX ?= g++
CXXFLAGS ?= -O3 -march=x86-64-v3 -mrecip=none -mno-fma -Wall -Wextra
ALL_CXXFLAGS = $(CXXFLAGS) -std=c++20 -I.. -I../src -I../external/fx2-cmix-transformer/src

PPMD_SRCS = ../external/fx2-cmix-transformer/src/models/ppmd.cpp \
            ../external/fx2-cmix-transformer/src/models/byte-model.cpp

all: precompute_full205_ppmd

precompute_full205_ppmd: precompute_full205_ppmd.cpp ufp8.h $(PPMD_SRCS) ../src/neural_kda/common.h ../src/neural_kda/ppmd_adapter.h
	$(CXX) $(ALL_CXXFLAGS) -o $@ precompute_full205_ppmd.cpp $(PPMD_SRCS)

clean:
	rm -f precompute_full205_ppmd
