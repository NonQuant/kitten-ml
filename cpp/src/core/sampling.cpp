#include <algorithm>
#include <cmath>
#include <kittenlearn/core/random.hpp>
#include <kittenlearn/core/sampling.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace kittenlearn {
namespace {
using Rows = std::vector<std::int64_t>;

struct Sizes {
  Eigen::Index test, val;
};
Sizes partition_sizes(Eigen::Index n, double test, double val) {
  if (!std::isfinite(test) || test <= 0 || test >= 1)
    throw std::invalid_argument("test must be a fraction between 0 and 1");
  if (!std::isfinite(val) || val < 0 || val >= 1)
    throw std::invalid_argument("val must be a fraction in [0, 1)");
  const auto rows = static_cast<double>(n);
  const Sizes sizes{static_cast<Eigen::Index>(std::ceil(test * rows)),
                    static_cast<Eigen::Index>(std::ceil(val * rows))};
  if (n - sizes.test - sizes.val < 1)
    throw std::invalid_argument("split of " + std::to_string(n) +
                                " rows leaves no training rows");
  return sizes;
}
Rows iota_rows(Eigen::Index n) {
  Rows rows(static_cast<std::size_t>(n));
  std::iota(rows.begin(), rows.end(), std::int64_t{0});
  return rows;
}
Indices to_indices(const Rows &rows) {
  return Eigen::Map<const Indices>(rows.data(),
                                   static_cast<Eigen::Index>(rows.size()));
}
// Largest-remainder apportionment of total over the classes, raised to
// minimum per class and taking rows only from classes that keep spare rows.
std::vector<Eigen::Index> apportion(const std::vector<Eigen::Index> &counts,
                                    const std::vector<Eigen::Index> &spare,
                                    Eigen::Index total, Eigen::Index n,
                                    Eigen::Index minimum) {
  const auto classes = counts.size();
  std::vector<Eigen::Index> shares(classes);
  std::vector<double> remainders(classes);
  Eigen::Index assigned = 0;
  for (std::size_t c = 0; c < classes; ++c) {
    const double exact =
        static_cast<double>(counts[c] * total) / static_cast<double>(n);
    shares[c] =
        std::min(spare[c], std::max(minimum, static_cast<Eigen::Index>(exact)));
    remainders[c] = exact - std::floor(exact);
    assigned += shares[c];
  }
  std::vector<std::size_t> order(classes);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return remainders[a] > remainders[b];
  });
  for (std::size_t i = 0; assigned < total && i < classes; ++i)
    if (shares[order[i]] < spare[order[i]]) {
      ++shares[order[i]];
      ++assigned;
    }
  for (std::size_t c = 0; assigned > total && c < classes; ++c)
    if (shares[order[classes - 1 - c]] > minimum) {
      --shares[order[classes - 1 - c]];
      --assigned;
    }
  return shares;
}
void shuffle(Rows &rows, Random &rng) {
  std::shuffle(rows.begin(), rows.end(), rng.engine());
}
} // namespace

Indices shuffled_indices(Eigen::Index n, std::uint32_t seed) {
  if (n < 0)
    throw std::invalid_argument("n must not be negative");
  Random rng(seed);
  auto rows = iota_rows(n);
  shuffle(rows, rng);
  return to_indices(rows);
}

SplitIndices split_indices(Eigen::Index n, double test, double val,
                           std::uint32_t seed) {
  const auto sizes = partition_sizes(n, test, val);
  const auto rows = shuffled_indices(n, seed);
  return {rows.tail(n - sizes.test - sizes.val),
          rows.segment(sizes.test, sizes.val), rows.head(sizes.test)};
}

SplitIndices stratified_split_indices(const Eigen::Ref<const Labels> &y,
                                      int n_classes, double test, double val,
                                      std::uint32_t seed) {
  const Eigen::Index n = y.size();
  detail::validate_labels(n, y, n_classes);
  const auto sizes = partition_sizes(n, test, val);
  const Eigen::Index needed = val > 0 ? 3 : 2;
  std::vector<Rows> members(static_cast<std::size_t>(n_classes));
  for (Eigen::Index i = 0; i < n; ++i)
    members[static_cast<std::size_t>(y(i))].push_back(i);
  std::vector<Eigen::Index> counts, spare;
  for (std::size_t c = 0; c < members.size(); ++c) {
    const auto count = static_cast<Eigen::Index>(members[c].size());
    if (count < needed)
      throw std::invalid_argument("class " + std::to_string(c) + " has " +
                                  std::to_string(count) + " rows but needs " +
                                  std::to_string(needed) +
                                  " to appear in every split");
    counts.push_back(count);
    spare.push_back(count - needed + 1);
  }
  const auto test_shares = apportion(counts, spare, sizes.test, n, 1);
  for (std::size_t c = 0; c < counts.size(); ++c)
    spare[c] = counts[c] - test_shares[c] - 1;
  const auto val_shares = sizes.val > 0
                              ? apportion(counts, spare, sizes.val, n, 1)
                              : std::vector<Eigen::Index>(counts.size(), 0);
  Random rng(seed);
  Rows train, validation, testing;
  for (std::size_t c = 0; c < members.size(); ++c) {
    auto &rows = members[c];
    shuffle(rows, rng);
    const auto test_end = rows.begin() + test_shares[c];
    const auto val_end = test_end + val_shares[c];
    testing.insert(testing.end(), rows.begin(), test_end);
    validation.insert(validation.end(), test_end, val_end);
    train.insert(train.end(), val_end, rows.end());
  }
  for (auto *rows : {&train, &validation, &testing})
    shuffle(*rows, rng);
  return {to_indices(train), to_indices(validation), to_indices(testing)};
}
} // namespace kittenlearn
