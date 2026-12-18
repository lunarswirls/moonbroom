"""Day role (training / holdout / independent) per (YYYYMMDD, range), from the accepted calibration bank."""
import pandas as pd
from paths import BANK
bank = pd.read_csv(BANK)
bank = bank[bank.fit_valid & bank.validation_pass.astype(bool)]
ROLE = {}
for _, r in bank.iterrows():
    for d in str(r.training_date).split(","):
        ROLE[(d.replace("-", ""), int(r.range))] = "training"
    for col in ("validation_date", "secondary_validation_date"):
        if isinstance(r[col], str):
            ROLE.setdefault((r[col].replace("-", ""), int(r.range)), "holdout")
FIT_DATES = {d for (d, _), v in ROLE.items() if v == "training"}
def role_of(day, rng):
    return ROLE.get((day, rng), "training_other_range" if day in FIT_DATES else "independent")
