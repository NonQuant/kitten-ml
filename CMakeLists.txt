cmake_minimum_required(VERSION 3.18)
project(kittenlearn LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(KITTENLEARN_BUILD_TESTS "Build the C++ tests" OFF)
option(KITTENLEARN_BUILD_PYTHON "Build the Python extension" OFF)

if(MSVC)
  set(KITTENLEARN_WARNINGS /W4 /WX)
else()
  set(KITTENLEARN_WARNINGS -Wall -Wextra -Wpedantic -Werror)
endif()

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

add_library(kittenlearn_core STATIC cpp/src/core/storage.cpp
  cpp/src/core/sampling.cpp
  cpp/src/kernels/cpu/elementwise.cpp cpp/src/autograd/tensor.cpp
  cpp/src/classical/knn.cpp cpp/src/classical/decision_tree.cpp
  cpp/src/classical/linear_models.cpp cpp/src/classical/kmeans.cpp
  cpp/src/classical/pca.cpp cpp/src/preprocessing/statistics.cpp
  cpp/src/datasets/generators.cpp)
set_target_properties(kittenlearn_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(kittenlearn_core PRIVATE ${KITTENLEARN_WARNINGS})
target_include_directories(kittenlearn_core PUBLIC ${PROJECT_SOURCE_DIR}/cpp/include)
target_link_libraries(kittenlearn_core PUBLIC Eigen3::Eigen)

add_library(kittenlearn INTERFACE)
target_link_libraries(kittenlearn INTERFACE kittenlearn_core)

if(NOT KITTENLEARN_BUILD_PYTHON)
  # Neural-network demo
  add_executable(demo src/main.cpp)
  target_link_libraries(demo PRIVATE kittenlearn)

  # Classical ML examples
  foreach(example IN ITEMS knn kmeans pca decision_tree linear_regression logistic_regression)
    add_executable(${example}_demo examples/classical/${example}.cpp)
    target_link_libraries(${example}_demo PRIVATE kittenlearn)
  endforeach()
endif()

if(KITTENLEARN_BUILD_PYTHON)
  find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  FetchContent_Declare(nanobind
    GIT_REPOSITORY https://github.com/wjakob/nanobind.git
    GIT_TAG v3.1.0
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(nanobind)

  nanobind_add_module(_core NB_STATIC cpp/bindings/module.cpp
    cpp/bindings/tensor.cpp cpp/bindings/ops.cpp cpp/bindings/autograd.cpp
    cpp/bindings/supervised.cpp cpp/bindings/unsupervised.cpp
    cpp/bindings/errors.cpp cpp/bindings/data.cpp)
  target_link_libraries(_core PRIVATE kittenlearn_core)
  target_compile_definitions(_core PRIVATE
    KITTENLEARN_VERSION="${SKBUILD_PROJECT_VERSION_FULL}")
  target_compile_options(_core PRIVATE ${KITTENLEARN_WARNINGS})
  install(TARGETS _core DESTINATION kittenlearn)
endif()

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
    tests/core/test_sampling.cpp
    tests/datasets/test_generators.cpp
    tests/core/test_tensor.cpp
    tests/data/test_csv.cpp
    tests/data/test_split.cpp
    tests/preprocessing/test_standard_scaler.cpp
    tests/preprocessing/test_statistics.cpp
    tests/metrics/test_metrics.cpp)
  target_link_libraries(tests PRIVATE kittenlearn Catch2::Catch2WithMain Threads::Threads)
  target_compile_options(tests PRIVATE ${KITTENLEARN_WARNINGS})
  add_test(NAME UnitTests COMMAND tests)
endif()
