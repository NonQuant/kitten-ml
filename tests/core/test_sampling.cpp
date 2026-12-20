#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/core/sampling.hpp>
#include <numeric>
#include <set>
#include <stdexcept>

namespace {
using kittenlearn::Indices;
using kittenlearn::SplitIndices;

std::set<std::int64_t> as_set(const Indices &indices) {
  return {indices.data(), indices.data() + indices.size()};
}
void require_partition(const SplitIndices &split, Eigen::Index n) {
  std::set<std::int64_t> seen;
  for (const auto *part : {&split.train, &split.val, &split.test})
    for (Eigen::Index i = 0; i < part->size(); ++i) {
      REQUIRE((*part)(i) >= 0);
      REQUIRE((*part)(i) < n);
      REQUIRE(seen.insert((*part)(i)).second);
    }
  REQUIRE(static_cast<Eigen::Index>(seen.size()) == n);
}
kittenlearn::Labels labels_with_counts(std::initializer_list<int> counts) {
  kittenlearn::Labels y(std::accumulate(counts.begin(), counts.end(), 0));
  Eigen::Index row = 0;
  std::int32_t label = 0;
  for (int count : counts) {
    for (int i = 0; i < count; ++i)
      y(row++) = label;
    ++label;
  }
  return y;
}
std::set<std::int32_t> classes_in(const Indices &part,
                                  const kittenlearn::Labels &y) {
  std::set<std::int32_t> classes;
  for (Eigen::Index i = 0; i < part.size(); ++i)
    classes.insert(y(part(i)));
  return classes;
}
} // namespace

TEST_CASE("shuffled_indices is a seeded permutation", "[core][sampling]") {
  const auto first = kittenlearn::shuffled_indices(50, 3);
  REQUIRE(first == kittenlearn::shuffled_indices(50, 3));
  REQUIRE(first != kittenlearn::shuffled_indices(50, 4));
  REQUIRE(as_set(first).size() == 50);
  REQUIRE(*as_set(first).rbegin() == 49);
  REQUIRE_THROWS_AS(kittenlearn::shuffled_indices(-1, 0),
                    std::invalid_argument);
}

TEST_CASE("split_indices rounds test and validation sizes up",
          "[core][sampling]") {
  const auto split = kittenlearn::split_indices(101, 0.2, 0.1, 0);
  REQUIRE(split.test.size() == 21);
  REQUIRE(split.val.size() == 11);
  REQUIRE(split.train.size() == 69);
  require_partition(split, 101);
}

TEST_CASE("split_indices is reproducible for a seed", "[core][sampling]") {
  const auto first = kittenlearn::split_indices(40, 0.25, 0.25, 7);
  const auto second = kittenlearn::split_indices(40, 0.25, 0.25, 7);
  REQUIRE(first.train == second.train);
  REQUIRE(first.val == second.val);
  REQUIRE(first.test == second.test);
  REQUIRE(first.test != kittenlearn::split_indices(40, 0.25, 0.25, 8).test);
}

TEST_CASE("split_indices without validation leaves val empty",
          "[core][sampling]") {
  const auto split = kittenlearn::split_indices(10, 0.3, 0.0, 0);
  REQUIRE(split.val.size() == 0);
  REQUIRE(split.test.size() == 3);
  require_partition(split, 10);
}

TEST_CASE("split_indices refuses fractions that leave no training rows",
          "[core][sampling]") {
  REQUIRE_THROWS_AS(kittenlearn::split_indices(10, 0.0, 0.1, 0),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(kittenlearn::split_indices(10, 0.2, -0.1, 0),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(kittenlearn::split_indices(10, 0.6, 0.4, 0),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(kittenlearn::split_indices(2, 0.5, 0.5, 0),
                    std::invalid_argument);
}

TEST_CASE("stratified split keeps every class in every partition",
          "[core][sampling]") {
  const auto y = labels_with_counts({60, 30, 10});
  const auto split = kittenlearn::stratified_split_indices(y, 3, 0.2, 0.1, 1);
  require_partition(split, 100);
  REQUIRE(split.test.size() == 20);
  REQUIRE(split.val.size() == 10);
  for (const auto *part : {&split.train, &split.val, &split.test})
    REQUIRE(classes_in(*part, y).size() == 3);
}

TEST_CASE("stratified split keeps class proportions", "[core][sampling]") {
  const auto y = labels_with_counts({80, 20});
  const auto split = kittenlearn::stratified_split_indices(y, 2, 0.2, 0.0, 0);
  int rare = 0;
  for (Eigen::Index i = 0; i < split.test.size(); ++i)
    rare += y(split.test(i));
  REQUIRE(split.test.size() == 20);
  REQUIRE(rare == 4);
}

TEST_CASE("stratified split gives a rare class one row per partition",
          "[core][sampling]") {
  const auto y = labels_with_counts({97, 3});
  const auto split = kittenlearn::stratified_split_indices(y, 2, 0.2, 0.1, 0);
  require_partition(split, 100);
  for (const auto *part : {&split.train, &split.val, &split.test})
    REQUIRE(classes_in(*part, y).count(1) == 1);
}

TEST_CASE("stratified split is reproducible for a seed", "[core][sampling]") {
  const auto y = labels_with_counts({20, 20});
  const auto first = kittenlearn::stratified_split_indices(y, 2, 0.2, 0.2, 5);
  const auto second = kittenlearn::stratified_split_indices(y, 2, 0.2, 0.2, 5);
  REQUIRE(first.train == second.train);
  REQUIRE(first.test == second.test);
}

TEST_CASE("stratified split refuses a class too small for every partition",
          "[core][sampling]") {
  const auto y = labels_with_counts({20, 2});
  REQUIRE_THROWS_AS(kittenlearn::stratified_split_indices(y, 2, 0.2, 0.1, 0),
                    std::invalid_argument);
  REQUIRE_NOTHROW(kittenlearn::stratified_split_indices(y, 2, 0.2, 0.0, 0));
}
