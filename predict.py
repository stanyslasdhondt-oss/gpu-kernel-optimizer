import pickle
import pandas as pd

#load model
with open('model.bin', 'rb') as f_in:
    model = pickle.load(f_in)
print(type(model))
print(model.feature_names_in_)


def predict_runtime(df):
    """Return the model prediction's'"""
    return model.predict(df[model.feature_names_in_])


def get_budget(n):
    """Return the recommended benchmark budget based on the number of configurations."""
    if n <= 0:
        raise ValueError("Number of configurations must be positive")
    elif n <= 5:
        return n
    elif n <= 5000:
        return 5
    elif n <= 10000:
        return 10
    elif n <= 20000:
        return 20
    elif n <= 40000:
        return 50
    else:
        raise ValueError("Please specify a budget for more than 40,000 configurations(over 50)")

def optimize(df, budget=None):
    """Return the most promising configurations to benchmark."""

    df = df.copy()

    df["predicted_runtime"] = predict_runtime(df)

    if budget is None:
        budget = get_budget(len(df))

    return df.nsmallest(budget,"predicted_runtime")




