#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/ops.hpp>
#include <thread>
using namespace kittenlearn;

TEST_CASE(
    "Tensor handles share data with detached views and use row major float32",
    "[tensor]") {
  Tensor<> a(Shape{2, 3}, true);
  a.eigen() << 1, 2, 3, 4, 5, 6;
  auto alias = a, detached = a.detach();
  REQUIRE(a.dtype() == Dtype::Float32);
  REQUIRE(a.shape().strides() == std::vector<std::size_t>{3, 1});
  REQUIRE(a.eigen().data()[3] == 4);
  REQUIRE(alias.eigen().data() == a.eigen().data());
  REQUIRE(detached.eigen().data() == a.eigen().data());
  REQUIRE_FALSE(detached.requires_grad());
  REQUIRE_FALSE(a.has_grad());
  REQUIRE_THROWS_AS(a.grad(), std::logic_error);
  REQUIRE_THROWS_AS(a.item(), std::invalid_argument);
  Tensor<> scalar(Shape{}, false, 3);
  REQUIRE(scalar.item() == 3);
  REQUIRE_THROWS_AS(Tensor<>().eigen(), std::logic_error);
}
TEST_CASE("Grad mode is nested and thread local", "[autograd]") {
  Tensor<> a(Shape{2, 2}, true, 1), frozen(Shape{2, 2});
  REQUIRE_FALSE((frozen + frozen).requires_grad());
  {
    NoGradGuard guard;
    REQUIRE_FALSE((a + a).requires_grad());
    {
      NoGradGuard nested;
      REQUIRE_FALSE(grad_enabled);
    }
    REQUIRE_FALSE(grad_enabled);
    bool other = false;
    std::thread worker([&] { other = (a + a).requires_grad(); });
    worker.join();
    REQUIRE(other);
  }
  REQUIRE((a + a).requires_grad());
  sum(a + frozen).backward();
  REQUIRE(a.has_grad());
  REQUIRE_FALSE(frozen.has_grad());
  REQUIRE_THROWS_AS(frozen.grad_eigen(), std::logic_error);
}
TEST_CASE("Backward resets intermediates and accumulates leaves",
          "[autograd]") {
  Tensor<double> a(Shape{1, 1}, true, 2);
  auto b = a * a;
  auto c = b + b;
  auto loss = sum(c * c);
  loss.backward();
  REQUIRE(a.grad()(0, 0) == 128);
  loss.backward();
  REQUIRE(a.grad()(0, 0) == 256);
  a.zero_grad();
  REQUIRE_FALSE(a.has_grad());
  loss.backward();
  REQUIRE(a.grad()(0, 0) == 128);
  REQUIRE_THROWS_AS(loss.backward(Tensor<double>(Shape{2, 2})),
                    std::invalid_argument);
}
TEST_CASE("Forward snapshots survive input mutation", "[autograd]") {
  Tensor<double> a(Shape{1, 1}, true, 2);
  auto loss = sum(a * a);
  a.eigen()(0, 0) = 10;
  loss.backward();
  REQUIRE(a.grad()(0, 0) == 4);
}
TEST_CASE("A training loop releases all intermediate tensor implementations",
          "[autograd][memory]") {
  auto start = TensorImpl<double>::live_count.load();
  {
    Tensor<double> weight(Shape{3, 2}, true, 0.5), input(Shape{4, 3}, false, 1);
    const auto persistent = TensorImpl<double>::live_count.load();
    for (int step = 0; step < 500; ++step) {
      {
        auto output = matmul(input, weight);
        auto loss = mean(output * output);
        weight.zero_grad();
        loss.backward();
      }
      REQUIRE(TensorImpl<double>::live_count.load() == persistent);
    }
  }
  REQUIRE(TensorImpl<double>::live_count.load() == start);
}
TEST_CASE("ND storage reshapes to supported matrices", "[tensor]") {
  Tensor<double> nd(Shape{2, 3, 4}, true, 2);
  REQUIRE_THROWS_AS(relu(nd), std::invalid_argument);
  REQUIRE_THROWS_AS(sum(nd), std::invalid_argument);
  REQUIRE_THROWS_AS(nd.eigen(), std::invalid_argument);
  REQUIRE_THROWS_AS(reshape(nd, {2, 3}), std::invalid_argument);
  auto flat = reshape(nd, {6, 4});
  sum(flat).backward();
  REQUIRE(nd.has_grad());
  REQUIRE(reshape(nd.detach(), {6, 4}).eigen().sum() == 48);
}
TEST_CASE("Float32 kernel smoke test", "[tensor][float32]") {
  Tensor<> a(Shape{2, 3}, true, 0.5), b(Shape{3, 2}, true, 0.25);
  auto out = mean(log_softmax(tanh(matmul(a, b)), 1));
  out.backward();
  REQUIRE(out.all_finite());
  REQUIRE(a.grad().allFinite());
  REQUIRE(a.grad().isZero(1e-5f));
  REQUIRE_THROWS_AS(softmax(Tensor<>(Shape{0, 2})), std::invalid_argument);
  REQUIRE_THROWS_AS(mean(Tensor<>(Shape{0, 2})), std::invalid_argument);
  REQUIRE_THROWS_AS(sum(a, 2), std::invalid_argument);
  REQUIRE_THROWS_AS(matmul(a, a), std::invalid_argument);
}

TEST_CASE("Backward uses saved outputs and preserves vector input shapes",
          "[autograd]") {
  Tensor<double> a(Shape{2, 1}, true, 0);
  auto out = sigmoid(a);
  out.eigen().setOnes();
  sum(out).backward();
  REQUIRE(a.grad().isApprox(MatRM<double>::Constant(2, 1, 0.25)));
  Tensor<double> v(Shape{2}, true, 2), w(Shape{1, 3}, true, 3);
  sum(matmul(v, w)).backward();
  REQUIRE(v.grad().isApprox(MatRM<double>::Constant(2, 1, 9)));
}

TEST_CASE("Float32 powers accept integer and double exponents",
          "[tensor][float32]") {
  Tensor<> a(Shape{1, 1}, true, 2);
  auto squared = pow(a, 2);
  squared.backward();
  REQUIRE(squared.item() == 4);
  REQUIRE(a.grad()(0, 0) == 4);
  a.zero_grad();
  auto cubed = pow(a, 3.0);
  cubed.backward();
  REQUIRE(cubed.item() == 8);
  REQUIRE(a.grad()(0, 0) == 12);
}
