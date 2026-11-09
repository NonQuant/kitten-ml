# kitten-learn: Restructure Plan & Checklist

The plan for turning **kitten-ml** (a header-only C++ library) into **kitten-learn**, a
Python-first ML library with a compiled C++ engine, installable from PyPI.
It continues from the original checklist: Weeks 1–4 are done except the items noted
under "Carried over" below.

---

## 1. Decisions

| # | Topic | Decision |
|---|-------|----------|
| 1 | Audience | Portfolio project that is genuinely usable: `pip install kitten-learn` works and the API behaves like sklearn. Kept clean enough to promote later. |
| 2 | Compatibility | Breaking changes are allowed. Everything gets reshaped once, then `v0.1.0` is tagged. |
| 3 | Primary interface | **Python.** C++ is the engine and is not a public API for end users. |
| 4 | Build | **Compiled** library (static lib plus a Python extension module). |
| 5 | Labels | **Arbitrary** labels (ints, strings, anything `np.unique` handles). They are encoded to `0..K-1` in Python, and C++ only ever sees `int32` class indices. |
| 6 | Precision | **float32 by default.** C++ numeric code is templated on the scalar type and built for both `float` and `double`. Python exposes float32, and C++ gradient checks run in double. |
| 7 | GPU | Not in this phase. Eigen storage stays, but behind a storage/kernel seam so a CUDA backend can be added later without rewriting the engine (see §3). |
| 8 | Torch | **Accept** torch tensors anywhere data goes in (estimators, `Tensor` construction, `DataLoader`). There is no kitten-learn ↔ torch tensor conversion API. `import torch` is never required. |
| 9 | Layout | **Row-major** everywhere (matches NumPy's C order and torch). |
| 10 | Naming | PyPI distribution `kitten-learn`, import name `kittenlearn`, C++ namespace `kittenlearn`, extension module `kittenlearn._core`. GitHub repo renamed to `kitten-learn` (GitHub redirects the old URL). |
| 11 | Dependencies | Runtime needs `numpy` only. `scikit-learn` is an optional extra (`kitten-learn[sklearn]`), used for compatibility tests and interop. Torch is never a dependency. Eigen, nanobind and Catch2 are fetched at build time. |
| 12 | CI | GitHub Actions from the start: C++ tests, Python tests, an sklearn-compatibility job, and wheel builds plus PyPI publishing on tags. |

### Consequences of choosing Python-first

These remove work compared with the C++-first design in the first architecture discussion:

- **No C++ `Pipeline`, `ParamMap`, `clone()` or virtual `Estimator` hierarchy.** Parameters,
  cloning, pipelines and cross-validation are orchestration, and Python already handles them
  well. C++ classes stay plain and concrete.
- **No C++ `Table` type.** Mixed-type tabular data arrives as pandas or NumPy object arrays.
  Category bookkeeping happens in Python and the resulting numeric arrays go to C++.
- **`nn.Module` is written in Python**, like PyTorch: Python orchestration on top of a C++
  `Tensor` and C++ ops. Users subclass `Module` and write `forward` in Python.
- **The numeric C++ CSV loader is retired** from the public API, since NumPy and pandas cover
  it. The synthetic data generators are kept and exposed.

**The rule for what goes where:** numeric computation lives in C++, and the Python layer only
validates inputs, handles parameters, encodes labels and orchestrates. This keeps it a genuine
C++ ML library with a Python front end.

### Binding library: nanobind rather than pybind11

The earlier NumPy answer used pybind11. nanobind (from the same author) suits this project
better:

- `nb::ndarray<const float, nb::c_contig, nb::device::cpu>` accepts NumPy arrays **and PyTorch
  tensors** (via DLPack or the buffer protocol) **without copying** when dtype and layout match,
  and makes a temporary copy otherwise. That covers decision 8 almost for free.
- It produces smaller binaries, has lower call overhead, and supports Python's stable ABI on
  3.12+, so one wheel per platform covers every future Python version.
- It has first-class Eigen support (`nanobind/eigen/dense.h`) and works with
  `scikit-build-core`.

---

## 2. Header-only vs compiled

**Header-only** (what you have now): all code sits in `.hpp` files and every program that
includes it compiles the whole library itself.
- Pros: nothing to build or install, and the compiler can inline everything.
- Cons:
  - Compile time grows with the library and is paid again for every target.
  - Any change recompiles everything.
  - Implementation details are visible in the public headers.
  - There is no natural home for explicit template instantiation, or for code that must be
    compiled once (CUDA kernels, for example).

**Compiled**: headers declare the API, `.cpp` files implement it, and the result is built once
into a library.
- Pros:
  - Faster incremental builds.
  - Clean separation between interface and implementation.
  - Templates can be explicitly instantiated once (`template class Tensor<float>;`).
  - A future `.cu` file can be dropped in without consumers noticing.
- Cons: a bit more CMake work (targets, install rules).

For a Python package the extension module is compiled anyway, so a compiled core costs almost
nothing extra and keeps build times reasonable as ops and algorithms are added. Small inline
helpers and templates that callers instantiate can stay in headers.

---

## 3. Preparing for a GPU backend later

**Why it would be expensive today:** every op reads and writes `a->data` and `a->grad`
directly as `Eigen::MatrixXd`, using Eigen expressions. Storage, device and math are fused in
about 20 places (ops, losses, SGD, `gradient_descent.hpp`). A GPU backend would mean
rewriting every one of them, plus everything else that touches `->data`.

**What to do now so it isn't a rewrite later:** separate three things that are currently one.

```
Tensor (handle) ──> TensorImpl
                     ├─ Storage   : shared buffer + dtype + Device (only CPU for now)
                     ├─ shape, strides   (N-D shape; ops initially support ≤2-D)
                     ├─ grad      : Storage (lazily allocated)
                     ├─ requires_grad
                     └─ grad_fn   : Node* (autograd graph)

autograd/ops  ──calls──>  dispatch(op, device)  ──>  kernels/cpu/*.cpp
 (device-agnostic:                                    (Eigen::Map<RowMajor> over Storage)
  shapes, graph,                                     kernels/cuda/*.cu   ← later
  backward formulas)
```

- **Autograd and ops** know about shapes and the graph and contain no Eigen. A backward
  formula is written once in terms of other ops and kernels.
- **Kernels** are the only code that touches memory. CPU kernels wrap `Storage` in an
  `Eigen::Map` (still Eigen, still fast) and get the same treatment as everything else.
- **`data` and `grad` stop being public Eigen members.** Access goes through `tensor.eigen()`
  (a CPU-only map), `.numpy()` and similar.
- **Classical algorithms** (kNN, trees, PCA, ...) keep using Eigen on `Eigen::Map`s of the input
  buffer. They don't need a GPU path to ship, and can get one per algorithm later.
- **N-D shape now:** `Conv2D` and RNNs are in the backlog and need N-D tensors. Storing a shape
  vector costs nothing today and avoids a second Tensor redesign later.

**What the GPU backend will then involve:** CUDA kernels for each op (with cuBLAS for
matmul), a caching device allocator, host/device transfer (`.to("cuda")`), a `device` field on
the Python `Tensor`, and an optional CUDA build. Autograd, `nn`, losses, optimizers and the
Python API carry over unchanged.

The hardest part will be **packaging**, not code: CUDA wheels are large and tied to specific
CUDA versions, which is why PyTorch ships separate builds. Expect a separate
`kitten-learn-cuda` wheel or a source-build-only option.

**Cost now:** the seam is roughly 1–2 extra days inside Phase 1, because you are rewriting
`Tensor` there anyway.

---

## 4. Data boundary rules (Python side)

One function, `kittenlearn.utils.validation.check_array`, is the only place data enters the library:

| Input | What happens |
|-------|--------------|
| `np.ndarray` float32, C-contiguous | Passed to C++ **without a copy** |
| `np.ndarray` other dtype or layout (for example the float64 default) | Converted to float32 C-order, **one copy** |
| `torch.Tensor` (CPU) | `.detach()` if it requires grad (duck-typed, no `import torch`), then zero-copy via DLPack when float32 |
| `torch.Tensor` (CUDA) | Copied to CPU (documented) until the GPU backend exists |
| list, pandas DataFrame or Series | `np.asarray`, then as above. DataFrame column names are kept as `feature_names_in_` |
| 1-D `X` | Rejected with sklearn's error message ("reshape your data") |
| `y` (classifiers) | `classes_, y_enc = np.unique(y, return_inverse=True)`, then `int32` sent to C++. `predict` maps back through `classes_` |
| `y` (regressors) | Float32. 1-D stays 1-D in outputs, as in sklearn |

Because NumPy defaults to float64, most NumPy input will be copied once. That is an accepted
consequence of choosing float32. Inputs that are already float32, like torch's default, are
not copied.

---

## 5. Target repo layout

```
kitten-learn/
├── pyproject.toml              # scikit-build-core, project metadata, extras
├── CMakeLists.txt              # top level: options, FetchContent, subdirs
├── cpp/
│   ├── include/kittenlearn/
│   │   ├── core/               # Storage, Shape, Device, dtype, errors, random
│   │   ├── autograd/           # TensorImpl, Node, graph, no_grad guard
│   │   ├── ops/                # device-agnostic op declarations
│   │   ├── kernels/            # kernel interfaces (+ cpu/ impl headers if inline)
│   │   ├── nn/                 # fused losses, optimizer update kernels
│   │   ├── classical/          # linear, neighbors, tree, cluster, decomposition
│   │   ├── preprocessing/      # scaler / encoder math
│   │   └── metrics/
│   ├── src/                    # .cpp files mirroring include/
│   └── tests/                  # Catch2: gradchecks (double), kernels, algorithm internals
├── bindings/                   # nanobind sources → kittenlearn._core
├── src/kittenlearn/            # Python package (src layout)
│   ├── __init__.py  _config.py  base.py  exceptions.py
│   ├── utils/validation.py     # the single data gate (§4)
│   ├── nn/                     # module.py layers.py functional.py loss.py optim.py data.py
│   ├── linear_model/  neighbors/  tree/  cluster/  decomposition/
│   ├── neural_network/         # NeuralClassifier, NeuralRegressor (sklearn ↔ nn bridge)
│   ├── preprocessing/  compose/  pipeline.py  model_selection/
│   ├── metrics/  datasets/
├── tests/                      # pytest
├── benchmarks/                 # vs scikit-learn (and torch for nn)
├── examples/                   # Python scripts / notebooks
└── .github/workflows/          # ci.yml, wheels.yml
```

The Python submodule names deliberately follow sklearn's (`linear_model`, `neighbors`,
`tree`, ...), so users can guess where things are.

---

## 6. Checklist

Phases are ordered so that something builds and tests pass at the end of each one.

### Phase 0 — Rename and repo hygiene
- [ ] Rename the GitHub repo `kitten-ml` → `kitten-learn` (pending GitHub access; update `origin` after renaming)
- [x] Rename the C++ namespace `kittenml` → `kittenlearn` and the include dir `include/kittenml` → `cpp/include/kittenlearn`
- [x] Move `Dataset`, `Batch` and `DataLoader` out of the root namespace (they get replaced in Phase 5)
- [x] Remove `.vscode/` from the repo and add it to `.gitignore`
- [x] Add `LICENSE` (MIT or Apache-2.0)
- [x] Add `.clang-format`, and `ruff` config in `pyproject.toml`
- [x] Tag the current state `pre-restructure` so the old version stays reachable

### Phase 1 — Engine core redesign (C++)
**Tensor and storage**
- [x] `Device` enum (only `CPU` for now) and a `Dtype` enum or tag
- [x] `Storage<T>`: shared, aligned buffer plus device
- [x] `Shape`/strides (N-D shape stored; ops validate ≤2-D for now)
- [x] `TensorImpl<T>` + `Tensor<T>` handle (`shared_ptr<TensorImpl>`); make `data`/`grad` private
- [x] Row-major alias: `template<class T> using MatRM = Eigen::Matrix<T, Dynamic, Dynamic, RowMajor>`, and `eigen()` accessors return `Eigen::Map<MatRM<T>>`
- [x] Template on scalar type, with explicit instantiation for `float` and `double` in `src/`

**Autograd fixes**
- [x] **Fix the reference-cycle leak:** a backward node must not hold a `shared_ptr` to its own output. Pass the output in (`std::function<void(TensorImpl&)>`) or capture a `weak_ptr`
- [x] Delete `release_training_graph()` once the leak is fixed, and add a test that a training loop's memory use doesn't grow (count live `TensorImpl`s)
- [x] `requires_grad` flag; allocate `grad` lazily and only for tensors that require it
- [x] Don't record a graph when no input requires grad
- [x] Thread-local `NoGradGuard` (exposed later as `kl.no_grad()`)
- [x] `zero_grad`, `detach()`, `item()`
- [x] General broadcasting helper (row/column vectors and scalars) used by `+ - * /`, with gradient reduction back to the input shape

**Ops and kernels**
- [x] Kernel layer: `kernels/cpu/` implementations using `Eigen::Map`; ops call kernels, never Eigen directly
- [x] Port existing ops: `+ - * /`, `matmul`, `transpose`, `sum` (all / axis), `mean`, `relu`, `sigmoid`, `log`, `exp`, `softmax`
- [x] Add `log_softmax`, `tanh`, `pow`, `neg`, `reshape`
- [x] Fused losses as ops: `mse_loss`, `cross_entropy` (from class indices or probabilities), `bce_with_logits` (replaces the hand-written backward pass in `gradient_descent.hpp`)
- [x] Optimizer update kernels: `sgd_step` (+ momentum, weight decay), `adam_step`
- [x] Seeded RNG utility (`core/random`); replace `Eigen::Random` in initialisation
- [x] Port gradient-check tests (run in **double**); add float32 smoke tests with loose tolerances
- [x] Port the diamond-dependency and broadcasting gradient tests

**Classical algorithms (C++ side)**
- [ ] Change every algorithm's inputs to `Eigen::Ref<const MatRM<T>>` (works with zero-copy maps)
- [ ] Classifiers take `int32` labels `0..K-1` plus `n_classes`; remove the duplicate `MatrixXd` `fit` overloads
- [ ] `LogisticRegression`: binary → **multinomial** (softmax + cross-entropy); binary becomes the K=2 case
- [ ] `predict_proba` for `KNNClassifier` (vote fractions) and `DecisionTreeClassifier` (leaf class fractions)
- [ ] Add `DecisionTreeRegressor` (variance reduction) and `KNNRegressor`, since they're cheap given the existing code
- [ ] `KMeans`: k-means++ init, `n_init`, `inertia_`
- [ ] PCA: accumulate covariance in double even for float32 input; add `explained_variance_ratio_`
- [ ] Each algorithm exposes its fitted state as plain data (for pickling, in Phase 3)

### Phase 2 — Compiled library and build system
- [ ] Split headers into `cpp/include` (declarations) and `cpp/src` (implementations)
- [ ] `add_library(kittenlearn_core STATIC ...)` with `POSITION_INDEPENDENT_CODE ON` (needed to link into the Python module)
- [ ] Replace `CMAKE_SOURCE_DIR` with `PROJECT_SOURCE_DIR` and target-based includes
- [ ] Get Eigen via `FetchContent`, pinned to a release tag; drop the system-install requirement
- [ ] Fetch Catch2 only when `KITTENLEARN_BUILD_TESTS=ON` (default OFF in pip builds)
- [ ] Options: `KITTENLEARN_BUILD_TESTS`, `KITTENLEARN_BUILD_PYTHON`, `KITTENLEARN_ENABLE_OPENMP` (default OFF)
- [ ] Compiler warnings as errors in CI (`-Wall -Wextra -Wpedantic`, MSVC `/W4`)
- [ ] `ctest` runs all Catch2 tests
- [ ] Remove `src/main.cpp` and `examples/classical/*.cpp` (rewritten in Python in Phase 7)

### Phase 3 — Bindings and Python package skeleton
- [ ] `pyproject.toml`: `scikit-build-core` backend, `name = "kitten-learn"`, `requires-python = ">=3.11"`, `dependencies = ["numpy>=1.25"]`, extras `sklearn`, `dev`
- [ ] nanobind module `kittenlearn._core`; build with the stable ABI on 3.12+
- [ ] `pip install -e .` works with automatic rebuild on import (scikit-build-core editable mode)
- [ ] Bind `Tensor<float>`: construct from `nb::ndarray` (NumPy and torch, zero-copy), `.numpy()`, `.grad`, `.shape`, `.dtype`, `.requires_grad`, `.backward()`, `.detach()`, `.item()`, `__repr__`
- [ ] Bind operators: `+ - * / @`, unary `-`, and reflected forms with Python scalars
- [ ] Bind `no_grad` as a Python context manager
- [ ] Bind each classical algorithm as a private `_core` class (the Python wrappers are the public API)
- [ ] Release the GIL in `fit` and heavy `predict` calls (`nb::call_guard<nb::gil_scoped_release>`)
- [ ] Exception mapping: `std::invalid_argument` → `ValueError`, and a custom C++ `NotFittedError` → `kittenlearn.exceptions.NotFittedError`
- [ ] Pickle support (`__getstate__`/`__setstate__`) for every bound class with fitted state
- [ ] First pytest: import works, and the Tensor round trip `np → Tensor → np` is correct

### Phase 4 — Python estimator layer (sklearn-style)
- [ ] `base.BaseEstimator`: `get_params`/`set_params` from the `__init__` signature (nested `step__param`), sklearn-style `__repr__`, `n_features_in_`, `feature_names_in_`
- [ ] `ClassifierMixin` (`score` = accuracy, label encoding via `classes_`), `RegressorMixin` (`score` = R²), `TransformerMixin` (`fit_transform`), `ClusterMixin` (`fit_predict`)
- [ ] `__sklearn_tags__` that lazily imports sklearn (only when sklearn calls it), so sklearn is never needed just to use kitten-learn
- [ ] `exceptions.NotFittedError` (subclasses `ValueError` and `AttributeError`, like sklearn) and `check_is_fitted`
- [ ] `utils.validation.check_array` / `check_X_y` implementing every rule in §4, including torch duck-typing
- [ ] Wrappers, each a thin layer over `_core`:
  - [ ] `linear_model.LinearRegression`, `linear_model.LogisticRegression`
  - [ ] `neighbors.KNeighborsClassifier`, `neighbors.KNeighborsRegressor`
  - [ ] `tree.DecisionTreeClassifier`, `tree.DecisionTreeRegressor`
  - [ ] `cluster.KMeans`
  - [ ] `decomposition.PCA`
- [ ] Fitted attributes use sklearn names: `coef_`, `intercept_`, `classes_`, `cluster_centers_`, `labels_`, `inertia_`, `components_`, `explained_variance_ratio_`
- [ ] Tests: string labels round-trip, float64/int/list/DataFrame/torch inputs all accepted, 1-D `X` rejected, `predict` before `fit` raises `NotFittedError`, pickle round trip

### Phase 5 — `nn` in Python (torch-style)
- [ ] `nn.Module`: automatic registration of `Parameter`s and submodules via `__setattr__`, recursive `parameters()` / `named_parameters()`, `train()`/`eval()`, `zero_grad()`, `state_dict()`/`load_state_dict()`, `__call__` → `forward`
- [ ] `nn.Parameter` (a Tensor with `requires_grad=True`)
- [ ] Layers: `Linear` (seeded Kaiming/Xavier init), `Sequential`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`
- [ ] `nn.functional`: thin aliases over the `_core` ops
- [ ] Losses: `MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss` (wrapping the fused C++ ops)
- [ ] `optim.SGD` (momentum, weight decay) and `optim.Adam`, calling the C++ update kernels
- [ ] `nn.data.TensorDataset` + `DataLoader` (batch size, shuffle, seed, last partial batch, `drop_last`), accepting NumPy arrays **or torch tensors**
- [ ] `neural_network.NeuralClassifier` / `NeuralRegressor`: sklearn-style estimators taking a module factory, loss, optimizer, `epochs`, `batch_size`, `lr`, `random_state`; record `history_`; `predict_proba` runs under `no_grad`
- [ ] Port the XOR demo to Python as an example and a test (loss must decrease)
- [ ] Port the DataLoader tests (shapes, every sample exactly once per epoch, same seed gives same order)
- [ ] Test: a model trained on torch tensors and the same model trained on NumPy arrays give identical results

### Phase 6 — Preprocessing, pipelines, model selection
- [ ] `preprocessing`: `StandardScaler`, `MinMaxScaler`, `SimpleImputer` (mean/median/most_frequent), `OneHotEncoder` (arbitrary categories, `handle_unknown`), `OrdinalEncoder`, `LabelEncoder`, `PolynomialFeatures`
- [ ] Math in C++ (`_core`), category bookkeeping in Python
- [ ] `pipeline.Pipeline` and `make_pipeline` (nested params like `model__lr`)
- [ ] `compose.ColumnTransformer` (select by column name for DataFrames or by index for arrays)
- [ ] `model_selection`: `train_test_split` (+ `stratify`), `KFold`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV` (simple serial version)
- [ ] `metrics`: `accuracy_score`, `precision/recall/f1`, `confusion_matrix`, `mean_squared_error`, `mean_absolute_error`, `r2_score`
- [ ] `datasets`: `make_blobs`, `make_regression`, `make_classification`, `make_xor` (backed by C++ generators, seeded)
- [ ] Test: a full pipeline with imputation, one-hot encoding, scaling and a model runs on a pandas DataFrame with string categories

### Phase 7 — Compatibility, benchmarks, docs
- [ ] `sklearn.utils.estimator_checks.parametrize_with_checks` over every estimator, in a CI job with the `[sklearn]` extra; fix failures or mark documented exceptions
- [ ] Interop tests: kitten-learn estimators inside sklearn's `Pipeline`, `GridSearchCV` and `cross_val_score`
- [ ] Accuracy tests vs sklearn on the same seeded data (within float32 tolerances)
- [ ] `benchmarks/`: fit/predict time and accuracy for LinearRegression, LogisticRegression, KMeans, kNN, DecisionTree and PCA vs sklearn, with the numbers recorded in the README
- [ ] Rewrite the README for Python users: install, quickstart (sklearn-style and torch-style), architecture diagram, why tape-based autograd, why Eigen, benchmark table
- [ ] Rewrite examples as Python scripts or notebooks, one per algorithm plus the nn examples
- [ ] Docstrings on every public class (NumPy docstring style)

### Phase 8 — CI, wheels and PyPI
- [ ] `ci.yml`, on every push and PR:
  - [ ] C++ build + `ctest` on Linux, macOS and Windows
  - [ ] `pip install .[dev]` + `pytest` on Linux, macOS and Windows, oldest and newest supported Python
  - [ ] sklearn-compatibility job
  - [ ] `ruff` + `clang-format --dry-run`
- [ ] `wheels.yml`, on tags `v*`:
  - [ ] `cibuildwheel` builds Linux (manylinux x86_64 + aarch64), macOS (x86_64 + arm64) and Windows (AMD64)
  - [ ] sdist build
  - [ ] Each wheel runs a quick test (`import kittenlearn` plus a small fit/predict)
- [ ] Publish with **PyPI Trusted Publishing** (OIDC, no API tokens)
- [ ] Reserve the `kitten-learn` name by publishing to **TestPyPI** first, then install from TestPyPI in a fresh virtualenv to check
- [ ] Version from git tags (for example `setuptools-scm` via scikit-build-core's metadata provider) and a `CHANGELOG.md`
- [ ] Tag `v0.1.0` and publish to PyPI

---

## 7. Carried over from the original checklist

| Old item | Where it went |
|----------|---------------|
| Benchmark LinReg + K-Means vs sklearn | Phase 7 (expanded to all estimators) |
| Write the README | Phase 7 |
| (Stretch) pybind11 bindings | Phases 3–4 (now core, using nanobind) |
| Final commit + tag `v0.1` | Phase 8 (`v0.1.0` on PyPI) |
| CI (GitHub Actions) | Phase 8 (set up early, see the note below) |
| Publish Python bindings as a package | Phase 8 |
| Adam optimizer + LR schedules | Adam in Phases 1 and 5; LR schedules stay in the backlog |
| CSV loader | Retired from the public API (NumPy and pandas cover it) |

**CI note:** set up a minimal `ci.yml` (C++ build + tests on Linux) at the start of Phase 1
and extend it every phase, so the refactor is checked from day one. Phase 8 completes it.

## 8. Backlog (after v0.1.0)

- [ ] CUDA backend (kernels + allocator + `.to(device)`); the seam already exists from Phase 1
- [ ] Accept CUDA torch tensors without copying them to CPU once the GPU backend exists
- [ ] N-D ops: `Conv2D`, pooling, `BatchNorm`, `Dropout` (needs `train`/`eval`, which exists by then)
- [ ] RNN/LSTM cell
- [ ] LR schedulers; `AdamW`
- [ ] Higher-order gradients; in-place ops with version counters
- [ ] Graphviz computation-graph dump
- [ ] OpenMP parallelism in kNN, KMeans and tree building
- [ ] Random forest / gradient boosting on top of the decision tree
- [ ] Docs site (mkdocs-material + mkdocstrings)
- [ ] Real-dataset benchmarks; a small Kaggle entry using only kitten-learn
- [ ] Write-ups: the reference-cycle leak in autograd is a good "hardest bug" story