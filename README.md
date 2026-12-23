# ga-neural-network

# Genetic Algorithm Neural Network (GA-NN)

**A neural network trained by evolution instead of backpropagation, written from scratch in NumPy.**

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![NumPy 2.2.6](https://img.shields.io/badge/NumPy-2.2.6-013243?logo=numpy&logoColor=white)
![scikit-learn 1.7.2](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)

Neural networks are usually trained with gradients. This project asks how well a small network can learn without them. A Genetic Algorithm (GA) evolves the network's weights and biases, and the result is tested on one classification and one regression dataset.

The project covers the full experiment: implementation, sanity checks, baselines, repeated runs and hyperparameter sensitivity. It is meant for students and engineers who want a readable example of neuroevolution.

**Main finding:** the GA-NN learns both tasks well, but it does not clearly beat a simple linear model on either.

## Contents

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Genetic Algorithm design](#genetic-algorithm-design)
- [Datasets and preprocessing](#datasets-and-preprocessing)
- [Experiments and results](#experiments-and-results)
- [Hyperparameter sensitivity](#hyperparameter-sensitivity)
- [Project structure](#project-structure)
- [Installation and setup](#installation-and-setup)
- [How to use](#how-to-use)
- [Challenges and solutions](#challenges-and-solutions)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Author and credits](#author-and-credits)
- [License and dataset attribution](#license-and-dataset-attribution)

## Results at a glance

Test-set results. GA-NN values are the mean ± standard deviation over 10 GA seeds on one fixed train/test split.

| Task | Dataset | Metric | GA-NN | Linear baseline | Trivial baseline |
|---|---|---|---:|---:|---:|
| Classification | Breast Cancer | Accuracy | 0.964 ± 0.012 | **0.982** | 0.632 |
| Classification | Breast Cancer | F1 | 0.971 ± 0.010 | **0.986** | 0.774 |
| Regression | Diabetes | RMSE | **53.08 ± 1.22** | 53.85 | 73.22 |
| Regression | Diabetes | R² | **0.468 ± 0.025** | 0.453 | −0.012 |

The linear baselines are Logistic Regression and Linear Regression. The trivial baselines predict the majority class and the training mean.

## How it works

The network has one hidden layer of 8 `tanh` neurons and a single output. The output is a sigmoid probability for classification and a linear value for regression.

All weights and biases are flattened into one vector, the **genome**. Each individual in the population is therefore one complete neural network.

```mermaid
flowchart TB
    DATA["Scaled training data"] --> EVAL
    INIT["Random population<br/>120 genomes"] --> EVAL["Evaluate fitness<br/>genome to network to negative loss"]
    EVAL --> STOP{"All generations done<br/>or callback stops?"}
    STOP -->|"No"| SEL["Selection<br/>tournament, roulette or rank"]
    SEL --> CROSS["Uniform crossover"]
    CROSS --> MUT["Gaussian mutation"]
    MUT --> ELITE["Elitism<br/>keep the 2 best unchanged"]
    ELITE --> EVAL
    STOP -->|"Yes"| BEST["Best genome = trained network"]
    BEST --> PRED["Predict on test data"]
```

| Genes | Breast Cancer (30 inputs) | Diabetes (10 inputs) |
|---|---:|---:|
| Input → hidden weights | 240 | 80 |
| Hidden biases | 8 | 8 |
| Hidden → output weights | 8 | 8 |
| Output bias | 1 | 1 |
| **Genome length** | **257** | **97** |

## Genetic Algorithm design

| Step | Implementation | Why |
|---|---|---|
| **Initialisation** | Genes drawn from N(0, 0.5) | Starts with small, varied weights |
| **Fitness** | Negative cross-entropy (classification) or negative MSE (regression) | The GA maximises, so the loss is negated |
| **Selection** | Tournament of 3, roulette wheel or linear ranking | Fitter networks become parents more often |
| **Crossover** | Uniform: each gene swaps with probability 0.5 | Mixes the weights of two parents |
| **Mutation** | Gaussian noise with standard deviation 0.3, applied per gene | Explores new weight values |
| **Elitism** | The 2 best genomes are copied unchanged | The best fitness can never decrease |

Default settings used in the experiments:

| Hidden size | Population | Generations | Crossover rate | Mutation rate | Selection |
|---:|---:|---:|---:|---:|---|
| 8 | 120 | 200 | 0.8 | 0.1 | Tournament |

One training run evaluates about 24,000 candidate networks.

## Datasets and preprocessing

Both datasets ship with scikit-learn, so there is nothing to download.

| Dataset | Task | Samples | Features | Target | Train / Test |
|---|---|---:|---:|---|---:|
| [Breast Cancer Wisconsin](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset) | Classification | 569 | 30 | 0 = malignant, 1 = benign | 455 / 114 |
| [Diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) | Regression | 442 | 10 | Disease progression, 25–346 | 353 / 89 |

- **Split.** One fixed 80/20 split is used for every model, stratified by class for classification.
- **Scaling.** `StandardScaler` is fitted on the training data only, which prevents data leakage. It matters here because the raw Breast Cancer features differ in scale by orders of magnitude.
- **Regression target.** The target is standardised during training, and predictions are converted back to the original units.

## Experiments and results

### Classification: Breast Cancer

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| GA-NN, single run (seed 42) | 0.982 | 0.986 | 0.986 | 0.986 |
| GA-NN, 10 seeds (0–9) | 0.964 ± 0.012 | 0.983 ± 0.006 | 0.960 ± 0.017 | 0.971 ± 0.010 |
| Logistic Regression | 0.982 | 0.986 | 0.986 | 0.986 |
| Majority class | 0.632 | 0.632 | 1.000 | 0.774 |

The single run scores the same as Logistic Regression, but the 10-seed average is lower. **Seed 42 was a favourable run**, so the average is the fairer number.

Precision, recall and F1 treat **benign** as the positive class, following scikit-learn's label encoding. For malignant tumours, where a missed case costs the most, the seed-42 run found 41 of 42 (recall 0.976).

![Fitness curve, confusion matrix, ROC curve and predicted probabilities for the Breast Cancer run](figures/ga_nn_classification.png)

### Regression: Diabetes

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| GA-NN, single run (seed 42) | 42.70 | 52.89 | 0.472 |
| GA-NN, 10 seeds (0–9) | 42.18 ± 0.92 | 53.08 ± 1.22 | 0.468 ± 0.025 |
| Linear Regression | 42.79 | 53.85 | 0.453 |
| Predict training mean | 64.01 | 73.22 | −0.012 |

The GA-NN average is slightly better than Linear Regression, but the gap is smaller than the variation between seeds. The two should be considered equivalent on this split.

![Fitness curve, predicted against actual values, and residual plots for the Diabetes run](figures/ga_nn_regression.png)

### Variation between seeds

A GA is stochastic, so one run can mislead. Every seed uses the same split, so the spread below comes only from the algorithm.

![Metric spread and fitness curves over 10 seeds for Breast Cancer](figures/seeds_classification.png)

## Hyperparameter sensitivity

Each setting was varied alone, with three seeds per value. Scores come from a **validation split taken from the training data**, so the test set was not used.

![Validation scores for selection method, mutation rate, crossover rate and population size](figures/sensitivity.png)

- **Tournament selection fits the training data best**, reaching the highest training fitness on both datasets.
- **Better training fitness did not always generalise.** On Breast Cancer, tournament had the lowest validation F1 of the three methods (0.969, against 0.981 for roulette and 0.979 for rank), which suggests some overfitting.
- **On Diabetes, the default settings had the lowest mean RMSE in every sweep** (52.7). Smaller populations did worse, at about 55.4.
- **Most differences are small.** With three seeds, many fall within the variation between runs, so treat them as trends.

![Training fitness curves for the three selection methods](figures/selection_curves.png)

## Project structure

```text
.
├── GA_NN.ipynb          # Implementation, experiments and plots
├── requirements.txt     # Pinned dependencies
├── figures/             # Plots saved by the notebook
├── results/             # Metrics saved by the notebook (CSV)
└── README.md
```

| Notebook section | Content |
|---|---|
| 1–2 | Configuration, data loading, scaling and exploratory analysis |
| 3 | `GANeuralNetwork` class, genome layout and sanity checks |
| 4 | Metrics, plots and experiment runners |
| 5–6 | Classification and regression experiments |
| 7–8 | Ten-seed robustness test and hyperparameter sensitivity |
| 9 | Summary and export of results |

## Installation and setup

You need Python 3.10 to 3.13. The results were produced with 3.10.

```bash
git clone https://github.com/toqamohamed72/genetic-algorithm-neural-network.git
cd genetic-algorithm-neural-network
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # Linux or macOS
```

Install the dependencies and open the notebook:

```bash
pip install -r requirements.txt
jupyter lab GA_NN.ipynb
```

Choose **Run → Run All Cells**. A full run takes a few minutes on a CPU, and no GPU is needed. The seeds are fixed, so the same package versions should reproduce the reported numbers.

## How to use

After running sections 1–4 of the notebook, you can train a network on your own settings:

```python
X_train, X_test, y_train, y_test = load_data("classification")

model = GANeuralNetwork(
    task="classification",     # or "regression"
    hidden_size=8,
    pop_size=120,
    generations=200,
    selection="tournament",    # or "roulette", "rank"
    random_state=42,
).fit(X_train, y_train)

predictions = model.predict(X_test)
print(compute_metrics("classification", y_test, predictions))
```

`fit()` also accepts a callback, which runs after each generation is evaluated. It can report progress, and returning `True` stops training early:

```python
def progress(generation, best_fitness, average_fitness):
    print(generation, best_fitness)
    return best_fitness > -0.05    # stop once the training loss is low enough

model.fit(X_train, y_train, callback=progress)
```

The callback was designed to connect the model to a graphical interface with live curves and a stop button. That interface is not part of this repository.

## Challenges and solutions

| Challenge | Solution |
|---|---|
| **Good solutions can be lost** through crossover and mutation | Elitism keeps the two best genomes; a check confirms that the best fitness never decreases |
| **Results change between runs** | Ten seeds, reported as mean ± standard deviation |
| **Features have very different scales** | Standardisation, fitted on training data only |
| **Fitness values are negative**, but roulette selection needs positive probabilities | Fitness is shifted above zero; rank selection avoids the issue |
| **Numerical overflow** in the sigmoid and logarithm | Outputs are clipped and a small constant is added inside the logarithm |
| **A good score can hide a weak model** | Every experiment is compared with a trivial and a linear baseline |

## Limitations

- **One train/test split.** The standard deviations cover GA randomness, not the choice of split. With 114 and 89 test samples, small differences are not reliable.
- **No backpropagation baseline.** The project does not compare the GA with gradient training on the same network.
- **Small networks only.** Both genomes have fewer than 300 genes. The results say nothing about larger models, where evolving every weight becomes much harder.
- **Not for medical use.** The datasets serve as learning benchmarks.

## Future improvements

These are **proposals, not implemented features**:

- Train the same network with backpropagation and compare accuracy and training time.
- Use repeated cross-validation to measure the effect of the data split.
- Add early stopping on validation fitness, or weight decay, to reduce overfitting.
- Decrease the mutation size over time, to explore early and refine later.
- Evaluate the whole population in one vectorised operation to speed up training.
- Evolve the network structure as well as its weights.

## Author and credits

**Author:** Toqa Mohamed Fathy, AI Engineering student, New Ismailia National University, Egypt. GitHub: [@toqamohamed72](https://github.com/toqamohamed72)

This notebook is the Neural Network and Genetic Algorithm part of a team course project on AI-based programming.

Built with [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/) and [Matplotlib](https://matplotlib.org/).

## License and dataset attribution

**Code.** No license file has been added yet, so no permission to reuse the code is granted by default.

**Datasets.** The datasets are not part of this project's own work and are not stored in this repository. They are loaded through scikit-learn, whose documentation gives their full descriptions and references.

- **Breast Cancer Wisconsin (Diagnostic):** W. Wolberg, O. Mangasarian, N. Street, W. Street. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- **Diabetes:** B. Efron, T. Hastie, I. Johnstone, R. Tibshirani. "Least Angle Regression." *Annals of Statistics*, 2004.
