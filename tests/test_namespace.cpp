#include <kittenlearn/kittenlearn.hpp>

#include <catch2/catch_test_macros.hpp>
#include <type_traits>

// These names must stay available in the root namespace after the migration.
namespace kittenlearn {
struct Dataset;
struct Batch;
class DataLoader;
} // namespace kittenlearn

static_assert(std::is_same_v<decltype(kittenlearn::make_xor()),
                             kittenlearn::data::Dataset>);

TEST_CASE("Renamed umbrella exposes the data namespace", "[namespace][data]") {
  kittenlearn::data::DataLoader loader(kittenlearn::make_xor(), 3, false);
  kittenlearn::data::Batch batch;

  REQUIRE(loader.next(batch));
  REQUIRE(batch.X.eigen().rows() == 3);
  REQUIRE(batch.y.eigen().rows() == 3);
  REQUIRE(loader.next(batch));
  REQUIRE(batch.X.eigen().rows() == 1);
  REQUIRE(batch.y.eigen().rows() == 1);
  REQUIRE_FALSE(loader.next(batch));
}
