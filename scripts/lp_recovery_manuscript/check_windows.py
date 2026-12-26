"""Inspect strict screening on the cached training and validation intervals."""
import pandas as pd

from refit_audit import BANK, fit, released, rmse


def main():
    for model in BANK.itertuples():
        train = pd.concat([released(model, day) for day in model.training_date.split(",")])
        validation = released(model, model.validation_date)
        selected = train[train.strict & train.original]
        refit = fit(model, selected)
        retained = validation[validation.strict & validation.original]
        print(model.cohort, model.range, "t", model.n_windows,
              (train.window_valid & train.original).sum(), len(selected), train.strict.sum(),
              "v", model.n_validation, (validation.window_valid & validation.original).sum(),
              len(retained), validation.strict.sum(), "rmse", round(rmse(refit, retained), 3),
              round(rmse(refit, validation[validation.strict]), 3))


if __name__ == "__main__":
    main()
