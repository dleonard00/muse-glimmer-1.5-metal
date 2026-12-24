CXX      = clang++
OBJCXX   = clang++
METAL    = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib

CXXFLAGS    = -O3 -std=c++20 -arch arm64 -I native -I src
OBJCXXFLAGS = -O3 -std=c++20 -fobjc-arc -arch arm64 -I native
METALFLAGS  = -std=metal4.1 -O3 -ffast-math -I metal
LDFLAGS     = -lpthread -framework Metal -framework Foundation -framework Accelerate

all: test http
test: build/muse-glimmer-test
http: build/muse-glimmer-http
metallib: build/muse_glimmer.metallib

build:
	mkdir -p build

build/kernels_glimmer15.air: metal/kernels_glimmer15.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_glimmer15.metal -o $@

build/muse_glimmer.metallib: build/kernels_glimmer15.air
	$(METALLIB) $< -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/muse-glimmer-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/http_server.o: src/http_server.cpp src/engine.hpp src/bpe_detok.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/muse-glimmer-http: build/http_server.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
