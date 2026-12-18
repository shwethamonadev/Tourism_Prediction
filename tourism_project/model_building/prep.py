import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")

# Drop the index and CustomerID columns
DROP_COLS = ["Unnamed: 0", "CustomerID"]
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

# Strip whitespace in text columns
for col in df.select_dtypes(exclude="number").columns:
    df[col] = df[col].astype(str).str.strip()

# fix inconsistent labels
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

print(f"After cleaning: {df.shape}")
print("Gender:", sorted(df["Gender"].unique()))
print("MaritalStatus:", sorted(df["MaritalStatus"].unique()))

# Now that the data is cleaned proceed collect the dependent 
# and independent variables.
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) ProdTaken ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
