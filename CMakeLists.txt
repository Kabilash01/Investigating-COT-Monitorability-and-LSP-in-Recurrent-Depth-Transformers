cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(recurrent_depth_transformers CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

list(APPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/libtorch")
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(test_cuda test_cuda.cpp)
target_link_libraries(test_cuda "${TORCH_LIBRARIES}")
