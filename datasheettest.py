import pandas as pd

data = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nMessage distribution:")
print(data["label"].value_counts())
