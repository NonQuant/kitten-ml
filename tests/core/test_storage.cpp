#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/core/random.hpp>
#include <kittenlearn/core/shape.hpp>
#include <kittenlearn/core/storage.hpp>
#include <limits>

TEST_CASE("Storage is aligned, shared and typed", "[core]") {
  kittenlearn::Storage<> a(12);
  REQUIRE(reinterpret_cast<std::uintptr_t>(a.data()) % 64 == 0);
  a.data()[3] = 4;
  auto b = a;
  REQUIRE(b.data()[3] == 4);
  REQUIRE(b.data() == a.data());
  REQUIRE(a.dtype() == kittenlearn::Dtype::Float32);
  REQUIRE(kittenlearn::Storage<double>(0).dtype() ==
          kittenlearn::Dtype::Float64);
  REQUIRE(kittenlearn::Storage<>(0).data() == nullptr);
  REQUIRE_THROWS_AS(
      kittenlearn::Storage<double>(std::numeric_limits<std::size_t>::max()),
      std::overflow_error);
}
TEST_CASE("Shape stores ND contiguous strides and validates broadcasting",
          "[core]") {
  kittenlearn::Shape shape{2, 3, 4};
  REQUIRE(shape.strides() == std::vector<std::size_t>{12, 4, 1});
  REQUIRE(shape.size() == 24);
  REQUIRE_THROWS_AS(shape.require_matrix(), std::invalid_argument);
  REQUIRE(kittenlearn::Shape{}.size() == 1);
  REQUIRE(kittenlearn::Shape{2, 0}.size() == 0);
  REQUIRE(kittenlearn::broadcast_shape({2, 1}, {1, 3}) ==
          kittenlearn::Shape{2, 3});
  REQUIRE(kittenlearn::broadcast_shape({0, 3}, {1, 3}) ==
          kittenlearn::Shape{0, 3});
  REQUIRE_THROWS_AS(kittenlearn::broadcast_shape({2, 3}, {4, 3}),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(
      (kittenlearn::Shape{std::numeric_limits<std::size_t>::max(), 2}),
      std::overflow_error);
}
TEST_CASE("Independent RNGs reproduce the same seed", "[core]") {
  kittenlearn::Random a(42), b(42), c(43);
  REQUIRE(a.engine()() == b.engine()());
  REQUIRE(b.engine()() != c.engine()());
}
