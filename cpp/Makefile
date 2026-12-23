CXX ?= c++
# -ffp-contract=off keeps a * b + c as two roundings, as in Python and Java.
CXXFLAGS ?= -std=c++17 -O2 -ffp-contract=off

all: main_sopph main_sopph_heldout

main_sopph: main_sopph.cpp sopph.hpp sopph_metrics.hpp
	$(CXX) $(CXXFLAGS) -o $@ main_sopph.cpp

main_sopph_heldout: main_sopph_heldout.cpp sopph.hpp sopph_metrics.hpp
	$(CXX) $(CXXFLAGS) -o $@ main_sopph_heldout.cpp

clean:
	rm -f main_sopph main_sopph_heldout

.PHONY: all clean
