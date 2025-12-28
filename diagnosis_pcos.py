import pandas as pd

# Load dataset
data = pd.read_csv("PCOS_data.csv")

# Tampilkan 5 data teratas
print(data.head())

# Info dataset
print(data.info())
