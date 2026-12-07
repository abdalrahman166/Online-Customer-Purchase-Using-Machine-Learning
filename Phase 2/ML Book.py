import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# 1. Data Cleaning

print("\n1. Data Cleaning")

inputDf = pd.read_csv(r"C:\Users\abdal\OneDrive\Desktop\online+shoppers+purchasing+intention+dataset\online_shoppers_intention.csv")

print("Dataset shape:", inputDf.shape)

print("\nMissing values:")
print(inputDf.isnull().sum())

print("\nDuplicates:", inputDf.duplicated().sum())

inputDf = inputDf.drop_duplicates()

print("Shape after cleaning:", inputDf.shape)

inputDf = inputDf[["ProductRelated",
                   "ProductRelated_Duration",
                   "VisitorType",
                   "Weekend",
                   "Revenue"]]

# 2. Exploratory Plots

print("\n2. Exploratory Plots")

inputDf.Revenue.value_counts().plot(kind='bar')
plt.title("Customer Purchases")
plt.show()

plt.hist(inputDf.ProductRelated)
plt.title("Product Pages Visited")
plt.show()

plt.scatter(inputDf.ProductRelated,
            inputDf.ProductRelated_Duration)
plt.title("Product Pages and Time Spent")
plt.xlabel("Product Pages")
plt.ylabel("Time Spent")
plt.show()

# 3. Train/Test Split

print("\n3. Train/Test Split")

inputDf = pd.get_dummies(inputDf, columns=["VisitorType"])

x = inputDf.drop("Revenue", axis=1)
y = inputDf.Revenue

xTrain, xTest, yTrain, yTest = train_test_split(
    x, y, test_size=0.2, random_state=42
)

print("Training rows:", len(xTrain))
print("Testing rows:", len(xTest))

# 4. Baseline Model

print("\n4. Baseline Model (Logistic Regression)")

model = LogisticRegression(max_iter=1000)
model.fit(xTrain, yTrain)

print("Accuracy:", model.score(xTest, yTest))

print("\nFinished")