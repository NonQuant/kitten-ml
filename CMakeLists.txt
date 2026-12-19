cmake_minimum_required(VERSION 3.18)
project(kittenlearn LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(KITTENLEARN_BUILD_TESTS "Build the C++ tests" OFF)

include(FetchContent)
# SOURCE_SUBDIR points nowhere so that Eigen's own targets are not configured.
FetchContent_Declare(eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4.0
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR headers-only)
FetchContent_MakeAvailable(eigen)
add_library(Eigen3::Eigen INTERFACE IMPORTED)
target_include_directories(Eigen3::Eigen INTERFACE ${eigen_SOURCE_DIR})

# Header-only interface library for your own kittenlearn code (cpp/include/)
add_library(kittenlearn INTERFACE)
target_include_directories(kittenlearn INTERFACE ${CMAKE_SOURCE_DIR}/cpp/include)
target_link_libraries(kittenlearn INTERFACE Eigen3::Eigen)

# Phase 1 explicit scalar instantiations; the interface remains until Phase 2.
add_library(kittenlearn_engine OBJECT cpp/src/core/storage.cpp
  cpp/src/kernels/cpu/elementwise.cpp cpp/src/autograd/tensor.cpp
  cpp/src/classical/supervised.cpp
  cpp/src/classical/unsupervised.cpp)
target_include_directories(kittenlearn_engine PRIVATE ${CMAKE_SOURCE_DIR}/cpp/include)
target_link_libraries(kittenlearn_engine PRIVATE Eigen3::Eigen)
target_sources(kittenlearn INTERFACE $<TARGET_OBJECTS:kittenlearn_engine>)

# Neural-network demo
add_executable(demo src/main.cpp)
target_link_libraries(demo PRIVATE kittenlearn)

# Classical ML examples
foreach(example IN ITEMS knn kmeans pca decision_tree linear_regression logistic_regression)
  add_executable(${example}_demo examples/classical/${example}.cpp)
  target_link_libraries(${example}_demo PRIVATE kittenlearn)
endforeach()

if(KITTENLEARN_BUILD_TESTS)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.8.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(Catch2)
  find_package(Threads REQUIRED)

  enable_testing()
  add_executable(tests tests/test_basic.cpp tests/test_data_loader.cpp
                       tests/test_namespace.cpp
                       tests/test_gradients.cpp tests/test_nn.cpp
                       tests/classical/test_knn.cpp
                       tests/classical/test_estimators.cpp
                       tests/classical/test_supervised.cpp
                       tests/classical/test_kmeans.cpp
                       tests/classical/test_pca.cpp)
  target_sources(tests PRIVATE
    tests/core/test_storage.cpp
    tests/core/test_tensor.cpp
    tests/data/test_csv.cpp
    tests/data/test_split.cpp
    tests/preprocessing/test_standard_scaler.cpp
    tests/metrics/test_metrics.cpp)
  target_link_libraries(tests PRIVATE kittenlearn Catch2::Catch2WithMain Threads::Threads)
  add_test(NAME UnitTests COMMAND tests)
endif()
