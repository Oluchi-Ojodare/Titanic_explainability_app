# Titanic Survival Predictor

**[Try the live app](https://titanic-survival-explainability.streamlit.app/)**

An interactive Streamlit app that compares three machine-learning models on the same question: would this Titanic passenger have survived?

Enter a passenger's details and the app shows each model's prediction and estimated survival probability side by side. Seeing the models together makes the differences between them visible. The same passenger can get quite different probabilities from a decision tree, a random forest and a logistic regression.

<p align="center"><img src="https://raw.githubusercontent.com/Oluchi-Ojodare/Oluchi-Ojodare/main/assets/titanic_app.png" alt="The app showing survival predictions from three models for one passenger" width="75%"></p>

## What it does

- **Inputs:** passenger class, sex, age, siblings or spouses aboard, parents or children aboard, port of embarkation and ticket fare.
- **Outputs:** for each model, a survived or did-not-survive prediction and a survival probability, plus a comparison table.
- **Models:** decision tree, random forest and logistic regression. All three receive identical inputs, so any disagreement comes from the algorithm and not the data.

The probabilities are model estimates, not guarantees. This is an educational demonstration built for a machine-learning course.

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run streamlit run streamlit_app.py
```

The trained models (`decision_tree.joblib`, `random_forest.joblib`, `logistic_regression.joblib`) are in the repo root. They were saved with scikit-learn 1.6.1, which `pyproject.toml` pins so they load correctly.

## Repository contents

| File | Purpose |
|---|---|
| `streamlit_app.py` | The app: input form, predictions and comparison table |
| `*.joblib` | The three trained models |
| `pyproject.toml`, `uv.lock` | Pinned dependencies |

## Related work

For a larger project that pairs predictive models with a study of how stable their explanations are, see [survival-analysis-explainability](https://github.com/Oluchi-Ojodare/survival-analysis-explainability).

## License

Apache-2.0. See `LICENSE`.
