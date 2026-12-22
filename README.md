# kitten-learn

kitten-learn is a small, sklearn-flavored ML library for Python with a C++
engine and an autograd core.

The goal is one dataset for classical models and neural networks: load the data
once, split it once, fit preprocessing on the training rows only, and hand the
same object to either kind of model. Names follow scikit-learn, so
`LogisticRegression`, `KNeighborsClassifier` and `StandardScaler` mean what you
expect.

The Python package is not on PyPI yet. What exists today is the C++ engine, its
bindings, the `Dataset`, metrics, the classical models and neural networks, and
[docs/PLAN.md](docs/PLAN.md) describes the way from here to v0.1:

```python
import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.neural_network import EarlyStopping, NeuralNet
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler
from kittenlearn.tree import DecisionTreeClassifier

ds = kl.Dataset.from_csv("heart.csv", target="disease")
ds = ds.split(test=0.2, val=0.1, seed=42).preprocess(
    SimpleImputer(strategy="median"), OneHotEncoder(), StandardScaler()
)
print(ds)

logreg = LogisticRegression().fit(ds)
tree = DecisionTreeClassifier(max_depth=5).fit(ds)
net = NeuralNet(nn.mlp(hidden=[64, 32]), lr=1e-3)
net.fit(ds, epochs=100, callbacks=[EarlyStopping(patience=10)])

print(kl.compare([logreg, tree, net], ds.val))
net.save("heart_mlp.kl")
```

Install it from a clone with `pip install -e .[dev]` and run the tests with
`pytest`.

## Roadmap

| Milestone | Deliverable                                             | Status      |
| --------- | ------------------------------------------------------- | ----------- |
| M0        | C++ engine: autograd, classical estimators, optimizers  | Done        |
| M1        | Compiled library and Python bindings                    | Done        |
| M2        | `Dataset` with splitting and preprocessing              | Done        |
| M3        | Metrics and classical models                            | Done        |
| M4        | Neural networks on the same `Dataset`                   | Done        |
| M5        | Docs, examples and benchmarks                           | Not started |
| M6        | Wheels and PyPI release                                 | Not started |

## Developing the engine

### Public headers

All supported headers live below `cpp/include/kittenlearn` and mirror their C++
namespaces:

```text
cpp/include/kittenlearn/
├── core/            # storage, shapes, dtype, device, RNG, split indices
├── autograd/        # gradient recording guard
├── kernels/         # CPU numeric kernel interface
├── classical/       # classifiers, regression, clustering, and PCA
├── datasets/        # synthetic data generators
├── detail/          # internal validation and distance helpers
├── metrics/         # classification and regression metrics
├── nn/              # layers, losses, and optimizers
├── preprocessing/   # NaN-aware column statistics
├── classical.hpp    # classical ML umbrella header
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
Datasets, splitting and preprocessing live in Python; the engine provides their
numeric kernels: seeded and stratified split indices, NaN-aware column
statistics, and the `make_blobs`, `make_moons`, `make_xor` and `make_regression`
generators in `kittenlearn::datasets`.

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
otherwise. Negative R² values are valid. `class_scores` gives per-class
precision, recall and F1, `roc_auc` and `roc_auc_ovr` count tied scores as one
half, and `mean_absolute_error` and `root_mean_squared_error` average over
outputs like scikit-learn.

### Prerequisites

    brew install cmake

Eigen and Catch2 are downloaded by CMake on the first configure.

### Build & run

    mkdir build && cd build
    cmake .. -DKITTENLEARN_BUILD_TESTS=ON
    make
    ctest --output-on-failure
