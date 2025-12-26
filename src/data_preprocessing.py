import pandas as pd
from sklearn.model_selection import train_test_split

print("Loading dataset...")

df = pd.read_csv("data/raw/telco_churn.csv")

print("Dataset loaded")
print("Shape:", df.shape)

# Check target distribution
print("\nChurn value counts:")
print(df["churn"].value_counts())

# Features and target
X = df.drop("churn", axis=1)
y = df["churn"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nPreprocessing completed")
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
