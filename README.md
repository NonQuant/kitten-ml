# kitten-learn

kitten-learn is a small, sklearn-flavored ML library for Python with a C++
engine and an autograd core.

The goal is one dataset for classical models and neural networks: load the data
once, split it once, fit preprocessing on the training rows only, and hand the
same object to either kind of model. Names follow scikit-learn, so
`LogisticRegression`, `KNeighborsClassifier` and `StandardScaler` mean what you
expect.

The Python package is not available yet. What exists today is the C++ engine,
and [docs/PLAN.md](docs/PLAN.md) describes the way from here to v0.1.

## Roadmap

| Milestone | Deliverable                                             | Status      |
| --------- | ------------------------------------------------------- | ----------- |
| M0        | C++ engine: autograd, classical estimators, optimizers  | Done        |
| M1        | Compiled library and Python bindings                    | Not started |
| M2        | `Dataset` with splitting and preprocessing              | Not started |
| M3        | Metrics and classical models                            | Not started |
| M4        | Neural networks on the same `Dataset`                   | Not started |
| M5        | Docs, examples and benchmarks                           | Not started |
| M6        | Wheels and PyPI release                                 | Not started |

## Developing the engine

### Public headers

All supported headers live below `cpp/include/kittenlearn` and mirror their C++
namespaces:

```text
cpp/include/kittenlearn/
├── core/            # aligned storage, shapes, dtype, device, seeded RNG
├── autograd/        # gradient recording guard
├── kernels/         # CPU numeric kernel interface
├── classical/       # classifiers, regression, clustering, and PCA
├── data/            # datasets, loaders, and generators
├── detail/          # internal validation and distance helpers
├── metrics/         # classification and regression metrics
├── nn/              # layers, losses, and optimizers
├── preprocessing/   # StandardScaler and future feature transforms
├── classical.hpp    # classical ML umbrella header
├── data.hpp         # data umbrella header
├── metrics.hpp      # metrics umbrella header
├── nn.hpp           # neural-network umbrella header
├── preprocessing.hpp # preprocessing umbrella header
└── kittenlearn.hpp     # complete public API
```

Prefer namespaced includes in new code:

```cpp
#include <kittenlearn/classical/knn.hpp>

kittenlearn::classical::KNNClassifier<> model(3);
model.fit(X_train, y_train, n_classes);
Eigen::VectorXi predictions = model.predict(X_test);
```

`Dataset`, `Batch`, and `DataLoader` live in `kittenlearn::data`.
Synthetic generators remain in `kittenlearn` until the Python API replaces them.

The engine uses `MatRM<T>` (row-major matrices) and `Eigen::Ref` inputs.
Numeric engines default to `float` and are instantiated for `float` and `double`.
Classifiers take `Labels` (int32 indices in `0..n_classes-1`) and an explicit
`n_classes` argument to `fit`. Encoding arbitrary labels belongs in the future
Python front end. `predict_proba` returns one column per class; `predict` chooses
the largest probability, resolving ties toward the lowest class index.

| Estimator | Training | Inference |
| --- | --- | --- |
| KNNClassifier, DecisionTreeClassifier, LogisticRegression | `fit(X, y, n_classes)` | `predict(X)`, `predict_proba(X)` |
| LinearRegression, KNNRegressor, DecisionTreeRegressor | `fit(X, y)` | `predict(X)` |
| KMeans | `fit(X)`, `fit_predict(X)` | `predict(X)` |
| PCA | `fit(X)`, `fit_transform(X)` | `transform(X)` |

Logistic regression uses multinomial softmax cross-entropy, including the binary
case. Regression targets can have multiple output columns. KMeans uses k-means++
and `n_init` seeded restarts, retaining the lowest inertia. PCA accumulates
covariance in double and exposes `explained_variance_ratio()`. Each algorithm
exposes plain fitted `State` data with validated `set_state` for restoration.

`Tensor<T>` is a shared handle with private storage, lazy gradients, and N-D
shapes; numerical ops currently support at most two dimensions. `.eigen()` and
`.grad()` provide CPU maps. Create tensors with `requires_grad=true` to record
operations. `NoGradGuard` suppresses recording within its scope. `backward()`
accumulates leaf gradients; `zero_grad()` releases them. `nn::SGD` and `nn::Adam`
update parameters without clearing gradients. Layers use seeded Kaiming normal
initialization. `mse_loss`, `cross_entropy`, and `bce_with_logits` use fused kernels.
The existing C++ data and preprocessing helpers remain until their Python ports.

### Loading, splitting, and scaling data

```cpp
#include <kittenlearn/kittenlearn.hpp>

// Numeric CSV with a header; column 2 is the target (zero-based).
auto dataset = kittenlearn::data::load_csv("samples.csv", 2, {',', true});
auto split = kittenlearn::data::train_test_split(dataset, 0.2, true, 42);

kittenlearn::preprocessing::StandardScaler scaler;
auto X_train = scaler.fit_transform(split.X_train);
auto X_test = scaler.transform(split.X_test); // Reuses training statistics.

kittenlearn::classical::LinearRegression<double> model;
auto predictions = model.fit(X_train, split.y_train).predict(X_test);
double mse = kittenlearn::metrics::mean_squared_error(split.y_test, predictions);
double r2 = kittenlearn::metrics::r2_score(split.y_test, predictions);
```

`data::read_csv(path, options)` returns an Eigen matrix without selecting a
target, and also accepts an input stream. Headers default to absent. Numeric
fields may be quoted; quoted headers may contain delimiters and escaped quotes.
Missing values, non-finite numbers, inconsistent row widths, malformed quoting,
and multiline quoted fields are rejected. Parse errors identify the line.
`load_csv()` requires an explicit target column and returns the existing
`kittenlearn::data::Dataset` type.

`train_test_split(X, y, test_size, shuffle, seed)` accepts matrix targets or
integer label vectors. It returns named `X_train`, `X_test`, `y_train`, and
`y_test` fields, preserving the target type. Test size is a fraction, rounded
up to a sample count. With shuffling disabled, the last samples form the test
partition; with shuffling enabled, the seed makes the split reproducible.
Neither partition may be empty. This is a random split without stratification.

`StandardScaler` uses per-feature population standard deviations. Constant
training columns use scale 1. `mean()` and `scale()` expose the learned
statistics; `transform()` never updates them.

### Evaluation metrics

Accuracy and confusion matrices accept integer label vectors:

```cpp
double accuracy = kittenlearn::metrics::accuracy(y_true, y_pred);
auto confusion = kittenlearn::metrics::confusion_matrix(y_true, y_pred);
// confusion.labels holds the sorted union of true and predicted labels.
// confusion.counts(i, j) counts true label i predicted as label j.
```

MSE averages squared errors over all samples and output columns. R² computes
a score for each output column and returns their uniform average; it requires
at least two samples. Constant targets score 1 for perfect predictions and 0
otherwise. Negative R² values are valid.

### Prerequisites

    brew install cmake

Eigen and Catch2 are downloaded by CMake on the first configure.

### Build & run

    mkdir build && cd build
    cmake .. -DKITTENLEARN_BUILD_TESTS=ON
    make
    ./demo
    ./knn_demo
    ./kmeans_demo
    ./pca_demo
    ./decision_tree_demo
    ./linear_regression_demo
    ./logistic_regression_demo
    ctest --output-on-failure

The original `demo` trains a small MLP on XOR. Each classical algorithm has its
own demo.
