# kitten-learn v0.1 implementation plan

2026-12-19 · Marat

This plan replaces the earlier release plan and turns it into tasks small enough to be one commit each. Read sections 1 to 5 once, then work through the milestone tables in order. Where a task says “spec”, the behaviour is defined in sections 3 and 4; do not invent alternatives.

## 1. Locked decisions

| # | Topic | Decision |
|---|---|---|
| 1 | Naming | sklearn-style modules and class names, so experienced users transfer without learning new names: `linear_model`, `neighbors`, `tree`, `cluster`, `decomposition`, `preprocessing`, `metrics`, `neural_network`; classes `LogisticRegression`, `KNeighborsClassifier`, `StandardScaler`, and so on |
| 2 | `fit(dataset)` | Trains on `train`; neural nets also use `val` for monitoring and early stopping |
| 3 | Default split | `split()` gives test 0.2 and val 0.1; `val=0` turns validation off |
| 4 | Missing values | Rejected at `fit` with an error pointing to `SimpleImputer`. A `Dataset(..., allow_nan=True)` passes them through to models that support them (spec in section 4); other models raise an error |
| 5 | Test split | Allowed to evaluate, with a warning on the second evaluation of the same model on the same test split |
| 6 | Duplicate rows across train and test | Warning with the count |
| 7 | Plain `(X, y)` input | Accepted; wrapped in an unsplit `Dataset`, so there is nothing held out until the user supplies it |
| 8 | float64 input | Converted to float32 silently; non-numeric data raises an error |
| 9 | Saved models | Zip of `.npz` arrays plus a JSON file with a format version; loading never executes code |
| 10 | Metrics | accuracy, precision, recall, F1, ROC AUC, confusion matrix, MSE, RMSE, MAE, R²; numeric work in C++ |
| 11 | Classical scope | The existing six algorithm families plus L2 regularization: `Ridge` and the `C` parameter of `LogisticRegression` |
| 12 | Neural-net defaults | `epochs` required, `batch_size=32`, loss and metrics chosen from the task, Adam recommended in the docs |
| 13 | Packaging | PyPI `kitten-learn`, import `kittenlearn`, `kl` alias in docs, MIT licence, repository renamed at release |
| 14 | Delivery | One branch per milestone, merged by pull request after Marat reviews it |

Fixed earlier and unchanged: Python 3.11 or newer; wheels for macOS and Linux first, Windows after v0.1; `numpy` is the only runtime dependency, with extras `pandas`, `sklearn` and `dev`; torch tensors accepted by duck typing and never imported; float32 and row-major everywhere; all numeric math in C++.

## 2. Working rules

### Commits: one task, one commit

- Each task row in the milestone tables is exactly one commit. Use the commit subject from the table unchanged.
- Each bug found later is exactly one commit: `fix(scope): ...`, with its regression test in the same commit.
- A commit contains the code, the tests and any needed build change for that task, and nothing else. If a task needs a preparatory change, the plan says so in a separate task.
- A commit must build and pass the whole test suite on its own. Never commit a red state to fix it in the next commit.
- Commit messages follow the existing log: conventional prefix, lowercase, no full stop, imperative. No names, no watermarks, no task IDs. `AGENTS.md` stays untracked.
- Ticking boxes in this plan is done once per milestone, in the plan document, not in the repository commits.

### Branches and review

- Branch per milestone: `m0-close-engine`, `m1-build-bindings`, `m2-dataset`, `m3-models`, `m4-neural-net`, `m5-compare-docs`, `m6-release`. Branch from the latest `main`.
- When a milestone’s tasks are done, open one pull request into `main` and wait for Marat’s review. Do not start the next milestone’s branch from unmerged work.
- Review fixes are further commits on the same branch, one per fix; do not rewrite history after the pull request is opened.

### Code style

- **Match the existing code.** Before writing in a folder, read two neighbouring files and copy their naming, layout and idioms. C++ follows `.clang-format` and the current style (`Tensor<T>`, `MatRM<T>`, plain `State` structs, `detail::validate_*` helpers). Python follows `ruff` with the existing config, type hints on every public signature, and sklearn names wherever an equivalent exists.
- **The code explains itself.** Names say what a thing is or does. Split a function instead of describing a block inside it. Prefer a small named helper to a comment.
- **Comments only for what code cannot say:** a non-obvious reason, a numerical trick, an external constraint, a deliberate difference from sklearn or PyTorch. No comment that restates the next line, no commented-out code, no banners, no `TODO` without an issue.
- **No generated-looking noise.** No docstring that repeats the signature, no step-by-step narration, no defensive code for situations that cannot occur. Public classes and functions get a short NumPy-style docstring (summary line, parameters, returns, raises where non-obvious); private code gets none.
- **Short and flat.** Early returns over nesting, one level of abstraction per function, roughly 40 lines at most.
- **Errors are part of the design.** Every message names the argument, what was received and what was expected, and where useful the fix. Exception types live in `exceptions.py`.

### Tests

- Every task ships its tests in the same commit, including at least one failure-path test.
- C++ gradient checks run in double. Python tests use `pytest`, one behaviour per test, with names that read as sentences (`test_scaler_never_sees_test_rows`).
- Tests that prove a guard carry `@pytest.mark.guard("G1")` with the guard’s ID; a test in M5 fails if any guard has no test.
- Reference numbers come from scikit-learn or PyTorch on the same seeded data, with the tolerance written in the test. Those libraries are test-only dependencies.
- Prefer properties (same seed gives the same result, a saved and reloaded model predicts identically) over copied constants.

### Definition of done for a task

- The behaviour matches the spec sections and is covered by tests.
- `ruff check`, `clang-format --dry-run -Werror` and both full test suites pass.
- The diff has no debug leftovers, unused names or stray comments.
- The commit subject matches the plan.

## 3. Public API specification

### Package layout

```
src/kittenlearn/
├── __init__.py            # Dataset, Tensor, no_grad, manual_seed, compare, load, __version__
├── _core                  # nanobind extension (private)
├── exceptions.py
├── base.py                # BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, ClusterMixin
├── utils/validation.py    # check_array, check_X_y, check_is_fitted
├── datasets/              # Dataset, Split, make_blobs, make_moons, make_xor, make_regression
├── preprocessing/         # StandardScaler, MinMaxScaler, SimpleImputer, OneHotEncoder
├── linear_model/          # LinearRegression, Ridge, LogisticRegression
├── neighbors/             # KNeighborsClassifier, KNeighborsRegressor
├── tree/                  # DecisionTreeClassifier, DecisionTreeRegressor
├── cluster/               # KMeans
├── decomposition/         # PCA
├── neural_network/        # NeuralNet, History, EarlyStopping, Callback
├── nn/                    # Module, Parameter, Linear, Sequential, ReLU, Sigmoid, Tanh, losses, functional, mlp
├── optim/                 # SGD, Adam
└── metrics/               # metric functions, Report
```

### Dataset

```python
Dataset(X, y=None, *, task=None, feature_names=None, allow_nan=False)
Dataset.from_pandas(df, target, *, task=None, allow_nan=False)
Dataset.from_csv(path, target, *, task=None, allow_nan=False, **pandas_read_csv_options)
```

- `X`: 2-D array-like, list, pandas DataFrame or torch tensor. Copied on construction, so later edits to the caller’s array never reach the dataset. Stored read-only. Numeric data becomes float32; mixed or string columns stay as an object array until `OneHotEncoder` has run.
- `y`: 1-D labels or a numeric target; `None` for unsupervised use (task `"unsupervised"`). Targets with 2-D shape are rejected in v0.1.
- `task`: `"binary"`, `"multiclass"`, `"regression"` or `"unsupervised"`. Inferred when omitted: strings, booleans, or integers with at most 20 distinct values mean classification (2 values: binary); floats mean regression. Ambiguous cases (float target with at most 10 distinct values, integer target with more than 20) raise an error asking for `task=`.
- Attributes: `task`, `classes_` (sorted original labels, classification only), `feature_names`, `n_samples`, `n_features`, `n_outputs` (class count, or 1 for regression), `allow_nan`, `train`, `val`, `test`, `is_split`, `preprocessing` (the fitted steps, empty before `preprocess`).
- `ds.decode(indices)` maps class indices back to original labels.
- `ds.split(test=0.2, val=0.1, stratify=None, seed=0)` returns a new dataset. `stratify=None` means stratified for classification and plain for regression. Fractions are of all rows, test rounded up, val rounded up, both non-empty unless `val=0`. Calling `split` on a dataset that is already split raises `SplitError`.
- `ds.preprocess(*steps)` returns a new dataset. Requires a split. Fits every step in order on `train` only, then transforms `train`, `val` and `test` with the fitted steps. Steps are stored on `ds.preprocessing`.
- `ds.train`, `ds.val`, `ds.test` are `Split` objects. On an unsplit dataset only `ds.train` exists and holds all rows; `val` and `test` raise `SplitError`.

### Split

A read-only view of one partition with attributes `X`, `y` (original labels or numeric target), `y_encoded` (int32 class indices for classification, the same as `y` for regression), `feature_names`, `name` (`"train"`, `"val"` or `"test"`), and a content fingerprint used by the guards. Supports `len()` and row slicing (`ds.test[:3]` returns a `Split` of the first three rows). `batches(size, shuffle=True, seed=0, drop_last=False)` yields `(Tensor, numpy array)` pairs: float32 features, and targets as `y_encoded` (int32 for classification, float32 shaped `(n, 1)` for regression). Every row appears exactly once per pass; the same seed gives the same order.

### Estimator contract

All models inherit `BaseEstimator` (`get_params`, `set_params`, `__repr__`, `clone()` via `get_params`) and follow sklearn’s conventions: constructor arguments are stored unchanged, fitted attributes end with an underscore, `fit` returns `self`.

| Method | Accepts | Behaviour |
|---|---|---|
| `fit(X, y=None)` | `Dataset`, or array-likes `(X, y)` | With a `Dataset`: trains on `train`, and `val` where the model uses it. With `(X, y)`: wraps them in an unsplit `Dataset` first. Raises on NaN unless the dataset has `allow_nan=True` and the model supports it |
| `predict(X)` | raw array-like, or a `Split` | Raw arrays are passed through the preprocessing the model was fitted with; a `Split` is already preprocessed and is not transformed again. Passing a whole `Dataset` raises an error asking for a split |
| `predict_proba(X)` | same | Classifiers only; one column per class in `classes_` order |
| `evaluate(split)` | a `Split` | Returns a `Report` with the task’s default metrics |
| `score(X, y)` | raw array-likes | Accuracy for classifiers, R² for regressors; for sklearn interop |
| `save(path)` and `kl.load(path)` | path | See section 4 |

Transformers add `transform` and `fit_transform`; `KMeans` adds `fit_predict`; `PCA` adds `transform` and `inverse_transform`. Classifier and regressor classes check the dataset task and raise `TaskMismatchError` if a regressor receives a classification dataset or the reverse.

### Classical models and parameters

Parameter names and defaults follow sklearn. Where our solver differs, the parameter is named for what it does and the difference is stated in the docstring.

| Class | Parameters | Notes |
|---|---|---|
| `LinearRegression` | `learning_rate=0.1`, `max_iter=1000` | Gradient descent; features should be standardised |
| `Ridge` | `alpha=1.0`, `learning_rate=0.1`, `max_iter=1000` | Objective: mean squared error plus (alpha / n_samples) times the squared weight norm, which has the same minimiser as sklearn’s |
| `LogisticRegression` | `C=1.0`, `learning_rate=0.1`, `max_iter=1000` | Multinomial; penalty weight 1 / (C * n_samples) on mean cross-entropy, matching sklearn’s minimiser; intercept not penalised |
| `KNeighborsClassifier` and `KNeighborsRegressor` | `n_neighbors=5` | Euclidean distance; ties resolve toward the lowest class index |
| `DecisionTreeClassifier` and `DecisionTreeRegressor` | `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `random_state=0` | Gini for classification, variance reduction for regression |
| `KMeans` | `n_clusters=8`, `n_init=10`, `max_iter=300`, `random_state=0` | k-means++ initialisation; `inertia_`, `labels_`, `cluster_centers_` |
| `PCA` | `n_components=None` | `components_`, `explained_variance_ratio_` |

### Preprocessing

| Class | Parameters | Behaviour |
|---|---|---|
| `StandardScaler` | none | Population standard deviation; constant columns get scale 1; statistics ignore NaN and keep NaN in place |
| `MinMaxScaler` | `feature_range=(0, 1)` | Same NaN handling; constant columns map to the range minimum |
| `SimpleImputer` | `strategy="mean"` (also `median`, `most_frequent`, `constant`), `fill_value=None` | Fitted on `train`; columns that are entirely NaN in `train` raise an error |
| `OneHotEncoder` | `columns=None`, `handle_unknown="error"` | `columns=None` encodes all string and object columns; categories are fixed at `fit`; an unseen category at transform time raises, or becomes all zeros with `handle_unknown="ignore"` |

All steps support `fit`, `transform`, `fit_transform`, `get_params`, `get_feature_names_out()`.

### Neural networks

```python
NeuralNet(module, *, optimizer="adam", lr=1e-3, loss=None, weight_decay=0.0, seed=0)
NeuralNet.fit(X, y=None, *, epochs, batch_size=32, shuffle=True, callbacks=(), verbose=1)
```

- `module`: an `nn.Module` instance, or the lazy builder `nn.mlp(hidden=[64, 32], activation="relu")`, which receives its input and output sizes from the dataset at `fit`.
- `loss=None` picks `CrossEntropyLoss` for classification (always one output per class, binary included) and `MSELoss` for regression. Other values: a loss instance.
- `optimizer`: `"adam"`, `"sgd"` or an `optim` instance already holding the module’s parameters; `lr` and `weight_decay` apply to the string forms.
- `fit` checks the module’s first layer width against `n_features` and its last layer width against `n_outputs` before training, and raises `ShapeError` naming both numbers.
- `fit` records `history_` (a `History` with `loss`, `val_loss` and the validation metrics per epoch) and the best weights when `EarlyStopping` is used.
- `nn.Module` API: parameter and submodule registration by attribute assignment, `parameters()`, `named_parameters()`, `train()`, `eval()`, `zero_grad()`, `state_dict()`, `load_state_dict()` (checks names and shapes), `__call__` running `forward` and accepting arrays or `Tensor`s.
- Layers: `Linear(in_features, out_features, seed=None)`, `Sequential(*layers)`, `ReLU`, `Sigmoid`, `Tanh`. Losses: `MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss`, each called as `loss(output_tensor, target_array)`.
- Optimisers: `optim.SGD(params, lr, momentum=0.0, weight_decay=0.0)` and `optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`.
- `EarlyStopping(patience=10, min_delta=0.0, monitor="val_loss")` restores the best weights. It requires a validation split and raises an error otherwise.

## 4. Behaviour rules

### Missing values

A `Dataset` may hold NaN at construction so that `SimpleImputer` can fill it. The check happens at `fit`:

- `allow_nan=False` (default): `fit` raises `NaNError` naming the column and pointing to `SimpleImputer`.
- `allow_nan=True`: the model must declare `supports_nan`. Models that do not support it raise `NaNNotSupportedError` naming the model and the fix.

| Model | NaN support | How it handles NaN |
|---|---|---|
| `DecisionTreeClassifier`, `DecisionTreeRegressor` | yes | Missing values are ignored when scoring a split, then sent to the child that received more training rows; the rule is stored per node and reused at predict time |
| `KNeighborsClassifier`, `KNeighborsRegressor` | yes | NaN-aware Euclidean distance: squared differences over the coordinates present in both rows, scaled by `n_features / n_present`; a pair with no shared coordinate gets infinite distance |
| `LinearRegression`, `Ridge`, `LogisticRegression`, `KMeans`, `PCA`, `NeuralNet` | no | Raise `NaNNotSupportedError` |

NaN in the target always raises an error. NaN at predict time follows the same rule as at fit time: allowed only for a model that supports it and was fitted with `allow_nan=True`.

### Evaluation

- `evaluate(split)` returns a `Report`. Metrics by task: binary uses accuracy, precision, recall, F1 and ROC AUC with `classes_[1]` as the positive class; multiclass uses accuracy and macro-averaged precision, recall, F1 and one-vs-rest ROC AUC; regression uses MSE, RMSE, MAE and R². Passing `metrics=[...]` selects others by name.
- **Training data guard:** a fitted model remembers the fingerprint of the rows it trained on. `evaluate` on a split with the same fingerprint raises `DataLeakageError`; `evaluate(split, allow_train_data=True)` overrides it.
- **Repeated test evaluation:** the model counts evaluations per test fingerprint. The second and later calls on the same test split emit `RepeatedTestEvaluationWarning` stating the count.
- `compare(models, split, metrics=None)` evaluates every model on one split and returns a `Report` with one row per model plus `fit_seconds`. It goes through the same guards.
- Columns at predict time: the model stores `n_features_in_` and `feature_names_in_` at fit. A predict input with a different column count raises `ShapeError`; a DataFrame or `Split` with the same names in a different order raises `FeatureMismatchError`.

### Persistence

`model.save("model.kl")` writes a zip containing `meta.json` and `arrays.npz`. `meta.json` holds `format_version`, class name, constructor parameters, library version, `classes_`, feature names, fingerprints and, for neural nets, the architecture. `arrays.npz` holds fitted arrays and the fitted preprocessing statistics. `kl.load(path)` validates the format version, rebuilds the model and never uses pickle (`allow_pickle=False`). Neural nets built from built-in layers store their architecture; a network with a custom `Module` subclass loads through `kl.load(path, module=MyModule(...))`, which checks that parameter names and shapes match. A loaded model predicts bit-identically to the model that was saved.

### Seeds and determinism

Every random operation takes a seed with a fixed default of 0: `split`, `batches`, k-means, trees, neural nets, generators. `kl.manual_seed(n)` seeds the sequence that gives each `Linear` layer its own initialisation seed (0, 1, 2, ... by creation order) when the layer has none. The same script on the same machine produces identical numbers. Fitted objects store their seeds.

### Errors

All live in `kittenlearn.exceptions` and derive from `KittenLearnError`:

| Exception | Also derives from | Raised when |
|---|---|---|
| `DataError` | `ValueError` | Input is malformed: wrong rank, ragged, non-numeric, mismatched lengths, empty |
| `ShapeError` | `DataError` | Counts of rows or columns disagree between objects |
| `NaNError`, `NaNNotSupportedError` | `DataError` | See the NaN policy |
| `SplitError` | `ValueError` | Splitting twice, preprocessing before splitting, missing split, empty or class-less partition |
| `DataLeakageError` | `ValueError` | Evaluating on training data, fitting a step on non-training rows |
| `FeatureMismatchError` | `DataError` | Column names or order differ from fit time |
| `TaskMismatchError` | `ValueError` | Model type does not fit the dataset task, or an ambiguous task needs `task=` |
| `NotFittedError` | `ValueError`, `AttributeError` | Using a model or step before `fit` |
| `DivergenceError` | `RuntimeError` | A loss or weight becomes NaN or infinite; the message names the epoch and batch |
| `FormatVersionError` | `ValueError` | A saved file has an unsupported format version |

Warnings: `RepeatedTestEvaluationWarning`, `DuplicateRowsWarning`, both deriving from `KittenLearnWarning`.

### Input conversion

One function, `check_array`, is the only way data enters C++. It rejects non-numeric data, wrong rank, empty arrays and infinities; converts to float32 C-contiguous with at most one copy; passes float32 C-contiguous arrays without copying; detaches torch tensors by duck typing; and never returns an array that aliases the caller’s memory when the result is stored on an object. `Tensor.numpy()` returns a copy.

## 5. Guards

Each guard is a promise with a test marked `@pytest.mark.guard("Gn")`. A guard is not done until its test exists. Section 4 holds the details.

| ID | Promise | Proving test (summary) | Built in |
|---|---|---|---|
| G1 | Preprocessing is fitted on `train` only | Changing `val` or `test` rows never changes any fitted statistic | M2 |
| G2 | A dataset is split once, and preprocessing needs a split | Second `split` and `preprocess` before `split` both raise `SplitError` | M2 |
| G3 | `fit` never reads `test` | Corrupting `test` rows after splitting leaves the fitted model identical | M3 |
| G4 | Duplicate rows across train and test are reported | A dataset with copied rows warns with the right count | M2 |
| G5 | Classification splits are stratified and keep every class | A rare class that cannot appear in every split raises `SplitError` | M2 |
| G6 | Labels are encoded in one place | String and integer labels round trip through `fit` and `predict` | M2 |
| G7 | Inputs are validated at one gate | Each malformed input in `check_array` raises the documented error | M1 |
| G8 | Models refuse mismatched columns | Different count raises `ShapeError`; reordered names raise `FeatureMismatchError` | M3 |
| G9 | Unfitted use fails loudly | Every model and step raises `NotFittedError` before `fit` | M3 |
| G10 | Nothing is mutated behind the user’s back | Editing the caller’s array after construction changes nothing; split views are read-only | M2 |
| G11 | Results are reproducible | Same seed gives identical weights, splits and batch order | M2, M4 |
| G12 | Divergence is an error | A learning rate that explodes raises `DivergenceError` naming the epoch | M4 |
| G13 | Task type is never guessed in ambiguous cases | Ambiguous targets raise `TaskMismatchError` asking for `task=` | M2 |
| G14 | Saved models are complete and safe | Save, load, predict is bit-identical; loading uses no pickle; a wrong version raises | M3 |
| G15 | Evaluating on training rows is refused | `evaluate` on the training split raises `DataLeakageError`; the repeated test evaluation warning fires | M3 |
| G16 | NaN is explicit | Default rejects NaN; `allow_nan=True` works only for models that support it | M3 |
| G17 | Preprocessing travels with the model | `predict` on raw rows equals `predict` on the preprocessed split | M3 |

Also keep `docs/GUARDS.md` in the repository, listing the same table with the real test file and name for each guard (created in M5).

## 6. The showcase in the final API

This script must run unchanged at the end of M5 and is the acceptance test for the whole release. Printed numbers are illustrative.

```python
import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.linear_model import LogisticRegression
from kittenlearn.neural_network import EarlyStopping, NeuralNet
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler
from kittenlearn.tree import DecisionTreeClassifier

ds = kl.Dataset.from_csv("heart.csv", target="disease")
ds = ds.split(test=0.2, val=0.1, seed=42).preprocess(
    SimpleImputer(strategy="median"),
    OneHotEncoder(),
    StandardScaler(),
)
print(ds)

logreg = LogisticRegression().fit(ds)
tree = DecisionTreeClassifier(max_depth=5).fit(ds)
print(tree.evaluate(ds.val))


class MLP(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, n_out),
        )

    def forward(self, x):
        return self.layers(x)


net = NeuralNet(MLP(ds.n_features, ds.n_outputs), lr=1e-3)
net.fit(ds, epochs=100, callbacks=[EarlyStopping(patience=10)])

print(kl.compare([logreg, tree, net], ds.val))
print(kl.compare([logreg, tree, net], ds.test))
net.save("heart_mlp.kl")
```

The manual-loop variant uses the same dataset and batches:

```python
model = MLP(ds.n_features, ds.n_outputs)
opt = kl.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    model.train()
    for xb, yb in ds.train.batches(32, seed=epoch):
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()

    model.eval()
    with kl.no_grad():
        predicted = model(ds.val.X).numpy().argmax(axis=1)
    print(epoch, (predicted == ds.val.y_encoded).mean())
```

The equivalence test in M4 compares `LogisticRegression(C=...)` with `NeuralNet(nn.Linear(...), optimizer="sgd")` on the same data.

## 7. Milestones

Strict order. A milestone is finished only when its “done when” check passes and Marat has merged its pull request. Every row is one commit with exactly the subject shown.

### M0. Close out the engine (branch `m0-close-engine`)

| ID | Commit subject | Work and tests |
|---|---|---|
| M0.1 | (no commit) | Check that `chore/phase-0` is contained in `feat/phase-1` with `git branch --merged`; if not, stop and ask. Run the full C++ suite on `feat/phase-1` and note the test count as the baseline |
| M0.2 | (no commit) | Open the pull request `feat/phase-1` into `main`; Marat reviews and merges. Create `m0-close-engine` from the updated `main` |
| M0.3 | `docs: replace plan with v0.1 implementation plan` | Move `PLAN.md` to `docs/PLAN.md` and replace its content with the export of this plan, keeping the section numbers |
| M0.4 | `docs: update readme for python-first direction` | Rewrite the README intro and roadmap table to the new direction (one dataset for classical and neural models); keep the C++ build notes under a “Developing the engine” heading |
| M0.5 | (no commit) | Update the plan path in the local, untracked `AGENTS.md` to `docs/PLAN.md` and add the commit-per-task rule |

**Done when:** `main` contains the engine and the new plan, and CI is green.

### M1. Build system and bindings (branch `m1-build-bindings`)

| ID | Commit subject | Work and tests |
|---|---|---|
| M1.1 | `build: fetch eigen with fetchcontent` | Pin Eigen 3.4.0 through `FetchContent`; drop `find_package(Eigen3)`; keep all tests green |
| M1.2 | `build: fetch catch2 for tests only` | `FetchContent` Catch2 v3.8.1 behind `KITTENLEARN_BUILD_TESTS` (default OFF); remove `find_package(Catch2)` |
| M1.3 | `build: use project source dir and target includes` | Replace `CMAKE_SOURCE_DIR` with `PROJECT_SOURCE_DIR`; link include paths through targets only |
| M1.4 | `refactor(core): compile tensor and kernels into a static library` | New `kittenlearn_core` static target with position-independent code; the interface library links it; no behaviour change |
| M1.5 | `refactor(classical): move knn implementation to source file` | Declarations stay in the header, definitions move to `cpp/src/classical/knn.cpp` with explicit `float` and `double` instantiation; existing tests unchanged |
| M1.6 | `refactor(classical): move decision tree implementation to source file` | Same pattern |
| M1.7 | `refactor(classical): move linear models implementation to source file` | `LinearRegression` and `LogisticRegression` in one source file |
| M1.8 | `refactor(classical): move kmeans and pca implementation to source file` | Same pattern; delete the now-empty `supervised.cpp` and `unsupervised.cpp` stubs |
| M1.9 | `build: enable strict warnings as errors` | `-Wall -Wextra -Wpedantic -Werror` on library and test targets, plus `/W4 /WX` for MSVC; fix every warning inside this same commit |
| M1.10 | `ci: build with fetched dependencies on linux and macos` | Update `ci.yml`: drop apt and Catch2 clone steps, add a macOS job |
| M1.11 | `build(python): add scikit-build-core packaging` | `pyproject.toml`: backend, name `kitten-learn`, `requires-python >=3.11`, dependency `numpy>=1.25`, extras `pandas`, `sklearn`, `dev` (pytest, ruff, pandas, scikit-learn, torch is not listed); option `KITTENLEARN_BUILD_PYTHON`; keep the ruff block |
| M1.12 | `feat(bindings): add nanobind module skeleton` | Fetch nanobind; build `kittenlearn._core` exposing `__version__`; `src/kittenlearn/__init__.py`; test `import kittenlearn` and the version string |
| M1.13 | `test: add guard marker and pytest configuration` | Register `guard` marker in `conftest.py`; `pytest.ini` options with strict markers; a test that the marker accepts only `G1` to `G17` |
| M1.14 | `feat(bindings): expose tensor construction and conversion` | Bind `Tensor<float>` constructed from an ndarray (copy), `shape`, `dtype`, `numpy()` (copy), `item()`, `__repr__`; test round trips and that editing the source array afterwards does not change the tensor |
| M1.15 | `feat(bindings): expose tensor operators and ops` | `+ - * / @`, unary minus, reflected scalar forms, `transpose`, `sum`, `mean`, `relu`, `sigmoid`, `tanh`, `exp`, `log`, `pow`, `softmax`, `log_softmax`, `reshape`; test each against NumPy |
| M1.16 | `feat(bindings): expose autograd` | `requires_grad`, `grad` (copy or `None`), `backward`, `zero_grad`, `detach`, `no_grad` context manager; test gradients against hand-computed values and that `no_grad` records nothing |
| M1.17 | `feat(bindings): expose supervised classical algorithms` | kNN, decision tree, linear regression, logistic regression as private `_core` classes taking float32 arrays and int32 labels, with `get_state` and `set_state` returning dicts of arrays; GIL released in `fit` and `predict`; test fit and predict on small arrays |
| M1.18 | `feat(bindings): expose unsupervised classical algorithms` | KMeans and PCA, same pattern |
| M1.19 | `feat: add exception hierarchy` | `exceptions.py` with every class and warning from section 4; map C++ `std::invalid_argument` to `ValueError` and C++ logic errors to `KittenLearnError` in the bindings; test the inheritance table |
| M1.20 | `feat(utils): add check_array` | Implements the rules in section 4 (input conversion); torch duck typing; tests for every rejected input and for the no-copy fast path (G7) |
| M1.21 | `feat(utils): add check_X_y and check_is_fitted` | Length checks, 2-D `X` requirement with sklearn-style reshape advice, `check_is_fitted` raising `NotFittedError` |
| M1.22 | `ci: add python test job` | Matrix of Linux and macOS with Python 3.11 and 3.13: `pip install -e .[dev]`, `pytest`, `ruff check` |

**Done when:** a fresh clone runs `pip install -e .[dev] && pytest` on macOS and Linux; Python backpropagates through a `Tensor` and fits the C++ kNN on a NumPy array; every G7 input case raises its documented error.

### M2. Dataset and preprocessing (branch `m2-dataset`)

The heart of the library. Numeric work (index generation, statistics, generators) is C++; validation and bookkeeping are Python.

| ID | Commit subject | Work and tests |
|---|---|---|
| M2.1 | `feat(core): add seeded index shuffling and stratified split kernels` | C++ `split_indices(n, test, val, seed)` and the stratified version over int32 labels, plus `shuffled_indices(n, seed)`; Catch2 tests: partitions are disjoint and cover every row, same seed gives the same result, every class appears in every split when counts allow |
| M2.2 | `feat(preprocessing): add nan-aware column statistics kernels` | C++ per-column mean, population std, min, max, median, most frequent value, all ignoring NaN; tests with NaN-containing columns and all-NaN columns |
| M2.3 | `feat(bindings): expose split and statistics kernels` | Bind M2.1 and M2.2; test against NumPy (`nanmean`, `nanstd`, `nanmedian`) |
| M2.4 | `feat(base): add BaseEstimator and mixins` | `get_params`, `set_params` with nested `step__param`, `clone`, sklearn-style `__repr__`, `ClassifierMixin`, `RegressorMixin`, `TransformerMixin`, `ClusterMixin`; tests on a dummy estimator, including that `__init__` stores arguments unchanged |
| M2.5 | `feat(datasets): add read-only Split view` | `Split` with `X`, `y`, `y_encoded`, `feature_names`, `name`, `len`, slicing, fingerprint (hash of the feature bytes); arrays are non-writable; test that writing raises (G10) |
| M2.6 | `feat(datasets): add Dataset construction from arrays` | Constructor per section 3: copies input, float32 conversion, object arrays for mixed data, `feature_names` default `x0, x1, ...`, `allow_nan`; unsplit dataset exposes only `train`; tests for shape errors and for caller edits not leaking in (G10) |
| M2.7 | `feat(datasets): infer task and encode labels` | Task inference rules, `task=` override, `classes_`, `y_encoded`, `decode`; unsupervised when `y` is `None`; tests for string, bool, integer and float targets and the ambiguous cases (G6, G13) |
| M2.8 | `feat(datasets): add pandas and csv constructors` | `from_pandas` keeps column names; `from_csv` forwards options to `pandas.read_csv`; clear `ImportError` text pointing to the `pandas` extra; tests skip when pandas is missing |
| M2.9 | `feat(datasets): accept torch tensors by duck typing` | Detach, move to CPU, convert; test with a stand-in object exposing `detach`, `cpu`, `numpy` so torch is not needed to run the test, plus a real-torch test marked optional |
| M2.10 | `feat(datasets): add seeded train, validation and test split` | `Dataset.split` with defaults 0.2 and 0.1, new dataset returned, `SplitError` if already split or a partition would be empty, `val=0` support; tests for sizes, determinism, and that the original dataset is untouched (G2, G11) |
| M2.11 | `feat(datasets): stratify classification splits` | Default stratification for classification; error when a class has too few rows to appear in train, val and test; tests including a rare class (G5) |
| M2.12 | `feat(datasets): warn about duplicate rows across splits` | `DuplicateRowsWarning` with the count, using row hashes; a test with copied rows and a test with none (G4) |
| M2.13 | `feat(datasets): add batches to Split` | Per-pass shuffling from the seed, `drop_last`, yields `(Tensor, ndarray)` as specified; tests: every row once per pass, same seed same order, different seeds differ, last partial batch size (G11) |
| M2.14 | `feat(preprocessing): add StandardScaler` | Python wrapper over the statistics kernels; NaN kept in place; `get_feature_names_out`; tests against sklearn within float32 tolerance, constant column, not-fitted error (G9) |
| M2.15 | `feat(preprocessing): add MinMaxScaler` | Same pattern; `feature_range`; constant columns map to the range minimum |
| M2.16 | `feat(preprocessing): add SimpleImputer` | Strategies `mean`, `median`, `most_frequent`, `constant`; fills from `train` statistics only; all-NaN training column raises; tests against sklearn |
| M2.17 | `feat(preprocessing): add OneHotEncoder` | Object columns only unless `columns` given; categories fixed at `fit`; `handle_unknown`; output column names `column=value`; tests with unseen categories |
| M2.18 | `feat(datasets): add Dataset.preprocess` | Requires a split; fits steps in order on `train`, transforms all splits, stores fitted steps; result must be float32 or raises asking for `OneHotEncoder`; tests that statistics equal training-only statistics and are unchanged when `test` rows are altered (G1, G2) |
| M2.19 | `feat(datasets): add readable dataset repr` | Prints task, rows, features before and after preprocessing, classes, split sizes, preprocessing chain; snapshot test of the text |
| M2.20 | `feat(datasets): add synthetic data generators` | `make_blobs`, `make_xor`, `make_regression` over the existing C++ generators, new `make_moons` in C++; each returns a `Dataset` and takes `seed`; tests for shapes, determinism and class balance |
| M2.21 | `test(datasets): add leakage regression suite` | One file collecting a scenario per guard G1, G2, G4, G5, G6, G10, G13 written as a user would hit them (preprocess then split, scale on all rows, tweak test rows) |
| M2.22 | `refactor(data): remove superseded c++ dataset, loader and csv code` | Delete the old `Dataset`, `Batch`, `DataLoader`, CSV loader and `train_test_split` with their tests, the C++ demo executables and `src/main.cpp`; CMake and README updated; everything still builds |

**Done when:** the dataset part of the showcase runs (load, split, preprocess, print); every test marked G1, G2, G4, G5, G6, G10, G11 (split and batches) and G13 passes.

### M3. Metrics and classical models (branch `m3-models`)

Sklearn parity tests use seeded `make_*` data, standardised features, float32 tolerances, and compare predictions or fitted attributes as stated per row.

| ID | Commit subject | Work and tests |
|---|---|---|
| M3.1 | `feat(classical): add l2 penalty to linear and logistic regression` | C++ `l2` weight in the gradient-descent step (intercept excluded); the penalty formulas of section 3; Catch2 tests that a larger penalty shrinks the weight norm and that zero penalty reproduces the old results |
| M3.2 | `feat(classical): handle nan in decision trees` | Missing values skipped when scoring splits, routed to the child with more training rows, stored per node; Catch2 tests with NaN columns and a no-NaN regression check |
| M3.3 | `feat(classical): handle nan in knn distances` | NaN-aware Euclidean distance as specified; tests including a pair with no shared coordinate |
| M3.4 | `feat(metrics): add precision, recall, f1, roc auc, mae and rmse kernels` | C++ metrics next to the existing ones, macro averaging and one-vs-rest ROC AUC with tie handling; Catch2 tests with hand-computed cases |
| M3.5 | `feat(bindings): expose metrics and model options` | Bind the metrics, the `l2` option and a `supports_nan` flag per model; tests against sklearn metrics |
| M3.6 | `feat(metrics): add metric functions` | `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix`, `mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error`, `r2_score` with sklearn signatures for the supported arguments; arbitrary labels accepted; tests compare with sklearn |
| M3.7 | `feat(metrics): add Report` | `Report` holding named values, text table `__repr__`, `__getitem__`, `to_dict`; tests on formatting and lookups |
| M3.8 | `feat(base): resolve fit input for models` | Shared helper turning a `Dataset` or `(X, y)` into training arrays, preprocessing steps, feature names, classes, fingerprint; enforces NaN policy (G16) and `TaskMismatchError`; `fit` on a dataset never touches `val` or `test` unless the model asks for `val`; tests for each branch (G3) |
| M3.9 | `feat(base): resolve predict input for models` | Raw arrays go through stored preprocessing, a `Split` does not, a `Dataset` is refused; column count and name checks; tests that raw rows equal the preprocessed split (G8, G17) |
| M3.10 | `feat(base): add evaluate, score and evaluation guards` | `evaluate` with default metrics by task, `metrics=` override, training-data guard and repeated-test warning, `score` for sklearn interop; tests for both guards (G15) |
| M3.11 | `feat(base): add model persistence` | `save` and `kl.load` per section 4 for classical models and preprocessing steps; version check; test bit-identical predictions after reload, no pickle used, wrong version raises (G14) |
| M3.12 | `feat(linear_model): add LinearRegression` | Wrapper over the C++ class; `coef_`, `intercept_`; parity: predictions within 1e-2 relative of sklearn on standardised data |
| M3.13 | `feat(linear_model): add Ridge` | `alpha` parameter; `coef_` within 1e-2 of sklearn’s for several alphas |
| M3.14 | `feat(linear_model): add LogisticRegression` | Binary and multiclass, `C`, `predict_proba`; string labels; parity: at least 98 percent identical predictions to sklearn and probabilities within 2e-2 |
| M3.15 | `feat(neighbors): add KNeighborsClassifier` | `n_neighbors`; `predict_proba` as vote fractions; identical predictions to sklearn on seeded data without ties; NaN support via `allow_nan` |
| M3.16 | `feat(neighbors): add KNeighborsRegressor` | Same pattern; predictions equal sklearn’s |
| M3.17 | `feat(tree): add DecisionTreeClassifier` | Depth and leaf parameters, `predict_proba` from leaf fractions; identical predictions to sklearn at full depth on seeded data; NaN support |
| M3.18 | `feat(tree): add DecisionTreeRegressor` | Same pattern; predictions equal sklearn’s |
| M3.19 | `feat(cluster): add KMeans` | `fit`, `predict`, `fit_predict`, `inertia_`, `labels_`, `cluster_centers_`; clustering on well-separated blobs matches sklearn up to label permutation; seeded determinism |
| M3.20 | `feat(decomposition): add PCA` | `transform`, `inverse_transform`, `components_`, `explained_variance_ratio_`; components equal sklearn’s up to sign |
| M3.21 | `feat(metrics): add compare` | `kl.compare(models, split, metrics=None)` returning a `Report` with one row per model and `fit_seconds`; goes through the evaluation guards; tests with three models |
| M3.22 | `test(guards): add model guard regression suite` | One scenario per guard G3, G8, G9, G14, G15, G16, G17 and the NaN support table, written from the user’s side |
| M3.23 | `refactor(preprocessing): remove superseded c++ standard scaler` | The Python scaler uses the statistics kernels, so delete the old header and its test if nothing else uses them |

**Done when:** the classical part of the showcase runs; every model matches sklearn within the stated tolerances; the tests for G3, G8, G9, G14, G15, G16 and G17 pass.

### M4. Neural networks (branch `m4-neural-net`)

PyTorch-style building blocks in Python over C++ tensors, kernels and update steps, trained by `NeuralNet` on the same `Dataset`.

| ID | Commit subject | Work and tests |
|---|---|---|
| M4.1 | `feat(bindings): expose losses and optimizer kernels` | Bind `mse_loss`, `cross_entropy` (int32 targets), `bce_with_logits`, `sgd_step` and `adam_step` operating on parameter tensors and state arrays; tests against hand-computed updates and NumPy |
| M4.2 | `feat(nn): add Parameter and Module registration` | `Parameter` (a tensor requiring gradients), `Module` registering parameters and submodules on attribute assignment, `parameters`, `named_parameters`, `__call__` accepting arrays or tensors; tests for nested modules and ordering |
| M4.3 | `feat(nn): add train, eval, zero_grad and state dict` | Mode flags propagate to submodules; `state_dict` and `load_state_dict` check names and shapes and raise `ShapeError`; tests including a round trip |
| M4.4 | `feat(nn): add manual_seed and Linear` | Global seed sequence per section 4; `Linear` with Kaiming normal init over the C++ initialiser; tests: same seed gives same weights, successive layers differ |
| M4.5 | `feat(nn): add Sequential and activations` | `Sequential`, `ReLU`, `Sigmoid`, `Tanh`, and `nn.functional` aliases; forward and gradient tests against hand-computed values |
| M4.6 | `feat(nn): add loss modules` | `MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss` taking `(output tensor, target array)`; tests against sklearn log loss and mean squared error |
| M4.7 | `feat(optim): add SGD` | Momentum and weight decay through the C++ kernel; test that a quadratic converges and that momentum matches a reference loop |
| M4.8 | `feat(optim): add Adam` | Betas, eps, weight decay; test against a NumPy reference implementation of 20 steps |
| M4.9 | `feat(nn): add mlp builder` | `nn.mlp(hidden, activation)` returning a lazy builder resolved with input and output sizes at `fit`; tests for sizes and invalid activations |
| M4.10 | `feat(neural_network): add History and Callback protocol` | `Callback` with `on_train_begin`, `on_epoch_end`, `on_train_end`; `History` recording per-epoch values; tests with a recording callback |
| M4.11 | `feat(neural_network): add EarlyStopping` | `patience`, `min_delta`, `monitor`; restores best weights; raises if there is no validation split; tests on a plateauing loss |
| M4.12 | `feat(neural_network): add NeuralNet configuration and size checks` | Constructor and `get_params`; resolution of loss and optimiser from strings; `fit`-time checks of input and output widths against the dataset with `ShapeError` messages naming both numbers; NaN policy (`supports_nan` false); tests for each error |
| M4.13 | `feat(neural_network): add training loop` | Epoch loop with shuffled batches seeded by `seed + epoch`, train and eval modes, validation under `no_grad`, `History` filled, progress line per epoch with `verbose`; test that loss falls on XOR |
| M4.14 | `feat(neural_network): stop on divergence` | Check loss and parameters each batch; raise `DivergenceError` with epoch and batch; test with an absurd learning rate (G12) |
| M4.15 | `feat(neural_network): add predict, predict_proba and evaluate` | Eval mode under `no_grad`, class decoding through the dataset, preprocessing of raw arrays, shared guards from the base class; tests for labels and for raw versus split equality |
| M4.16 | `feat(neural_network): add neural net persistence` | Architecture JSON for built-in layers, weights in the archive, `kl.load(path, module=...)` for custom modules with name and shape check; test bit-identical predictions after reload (G14) |
| M4.17 | `test(neural_network): add reproducibility and input parity tests` | Same seed gives identical weights and history; NumPy and torch-like inputs give identical results (G11) |
| M4.18 | `test(neural_network): add logistic regression equivalence test` | `NeuralNet(nn.Linear(...), optimizer="sgd")` and `LogisticRegression` reach predictions that agree on at least 98 percent of rows on the same data and penalty |
| M4.19 | `test(neural_network): add manual loop and xor tests` | The manual training loop of section 6 as a test; XOR reaches at least 99 percent accuracy with a small `nn.mlp` |

**Done when:** the full showcase and the manual loop run; the tests for G11 and G12, the equivalence test and the persistence test pass.

### M5. Docs, examples and benchmarks (branch `m5-compare-docs`)

| ID | Commit subject | Work and tests |
|---|---|---|
| M5.1 | `test: require a test for every guard` | A test that collects `@pytest.mark.guard` markers and fails if any of G1 to G17 has none |
| M5.2 | `docs: add guards reference` | `docs/GUARDS.md` generated by hand from section 5, naming the real test for each guard |
| M5.3 | `test: run the showcase script as a test` | `examples/showcase.py` using a bundled small CSV in `examples/data/`; a test runs it and checks that it finishes and that the neural net beats chance |
| M5.4 | `docs(examples): add one example per model family` | Scripts for regression, classification, kNN, trees, clustering, PCA, and the manual neural loop; each under 60 lines and run by a test |
| M5.5 | `docs: add quickstart readme` | README built around the showcase: install, a 20-line quickstart, the dataset-first idea, the guards, a sklearn-to-kitten-learn cheat sheet, supported-platform note |
| M5.6 | `test: add scikit-learn interop smoke tests` | A kitten-learn classifier inside sklearn’s `Pipeline`, `cross_val_score` and `GridSearchCV` with `(X, y)` input; skipped when sklearn is absent |
| M5.7 | `build: add benchmark scripts` | `benchmarks/` comparing fit time and accuracy with sklearn (and PyTorch for the network) on three seeded datasets; prints a markdown table |
| M5.8 | `docs: record benchmark results in readme` | Paste the table produced by M5.7 with the machine description |
| M5.9 | `docs: review public docstrings` | One pass over every public class and function against the comment rules: summary, parameters, no restating; remove anything that fails the rules |
| M5.10 | `refactor: define public api with __all__` | Explicit `__all__` per package, nothing private exported; a test that `from kittenlearn import *` yields exactly the documented names |

**Done when:** the showcase test passes, the README quickstart runs as written, and the guard-coverage test is green.

### M6. Packaging and release (branch `m6-release`)

| ID | Commit subject | Work and tests |
|---|---|---|
| M6.1 | `build: derive version from git tags` | scikit-build-core metadata provider; `kittenlearn.__version__` matches the tag; test the version format |
| M6.2 | `build: add cibuildwheel configuration` | Linux (x86_64, aarch64) and macOS (arm64, x86_64) wheels, abi3 on Python 3.12 and later, plus an sdist; each wheel runs an import and a small fit and predict |
| M6.3 | `ci: add wheels workflow` | Build wheels on version tags and on manual dispatch; upload artifacts |
| M6.4 | `ci: publish with trusted publishing` | Trusted-publishing job to TestPyPI first, PyPI on tags; no tokens in the repository |
| M6.5 | `docs: add changelog and release notes` | `CHANGELOG.md` for 0.1.0 listing the guards and the public API |
| M6.6 | (no commit) | Publish a release candidate to TestPyPI, install it in a clean virtual environment, run the showcase |
| M6.7 | (no commit) | Marat tags `v0.1.0`; the workflow publishes to PyPI; verify `pip install kitten-learn` in a fresh environment and run the showcase |
| M6.8 | (no commit) | Rename the GitHub repository to `kitten-learn` and update `origin` locally |

**Done when:** `pip install kitten-learn` in a fresh virtual environment runs the showcase unchanged.

## 8. Release checklist and scope control

### Before tagging v0.1.0

- Every guard G1 to G17 has a marked test and `docs/GUARDS.md` is accurate.
- The showcase runs from a clean wheel install on macOS and Linux.
- One read-through of `src/kittenlearn` as a stranger: no dead code, no stray comments, no inconsistent names, nothing that needs a comment to be understood.
- `ruff`, `clang-format` and the `-Werror` builds are clean; CI is green on `main`.
- README numbers were produced by the committed scripts.

### Scope control

- Milestone order is fixed. Do not branch for the next milestone until the previous pull request is merged.
- Anything not in a task row is out of scope. New ideas go to the list below and wait for Marat.
- If a task turns out to need more than one commit, stop and ask: the plan is edited first, then the work continues.
- If the spec in sections 3 and 4 is unclear or contradicts a task row, stop and ask instead of choosing.
- A guard beats convenience. Relaxing one means editing this plan first.

### Later (after v0.1)

- Random forest and gradient boosting on the existing tree
- Cross-validation that cannot leak (`kl.cross_validate`)
- `Dropout`, `BatchNorm`, learning-rate schedules, convolutions
- Multi-output regression targets
- Windows wheels
- GPU backend through the existing kernel seam
