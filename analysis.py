
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("StudentsPerformance.csv")

# 1. Dataset shape
print("Dataset Shape:", df.shape)

# 2. First 5 records
print("\nFirst 5 Records:")
print(df.head())

# 3. Dataset information
print("\nDataset Information:")
df.info()

# 4. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# 6. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 7. Save cleaned dataset
df.drop_duplicates(inplace=True)
df.to_csv("Cleaned_StudentsPerformance.csv", index=False)

print("\nDataset inspection completed!")

# STEP 4: DATA CLEANING

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check unique values
print("\nGender Categories:")
print(df["gender"].unique())

print("\nLunch Categories:")
print(df["lunch"].unique())

print("\nTest Preparation Categories:")
print(df["test preparation course"].unique())

# Check score ranges
print("\nScore Summary:")
print(df[["math score", "reading score", "writing score"]].describe())

# Remove duplicate records if any
df = df.drop_duplicates()

# Save cleaned dataset
df.to_csv("Cleaned_StudentsPerformance.csv", index=False)

print("\nCleaned dataset saved successfully!")


# STEP 5: EXPLORATORY DATA ANALYSIS (EDA)

# Average marks
print("\nAverage Marks:")

print("Math Average:", df["math score"].mean())
print("Reading Average:", df["reading score"].mean())
print("Writing Average:", df["writing score"].mean())

# Overall average
df["average_score"] = df[
    ["math score", "reading score", "writing score"]
].mean(axis=1)

print("\nOverall Average Score:", df["average_score"].mean())

# Highest and lowest scores
print("\nHighest Math Score:", df["math score"].max())
print("Lowest Math Score:", df["math score"].min())

# Gender-wise performance
print("\nGender-wise Average Performance:")
print(df.groupby("gender")[
    ["math score", "reading score", "writing score"]
].mean().round(2))


print("\nGender-wise Average Performance:")

gender_analysis = df.groupby("gender")[
    ["math score", "reading score", "writing score"]
].mean().round(2)

print(gender_analysis)



gender_analysis.plot(
    kind="bar",
    figsize=(9, 5),
    width=0.7
)

plt.title("Gender-wise Student Performance")
plt.xlabel("Gender")
plt.ylabel("Average Marks")
plt.xticks(rotation=0)
plt.legend(title="Subjects")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("gender_performance.png")
plt.show()

print("\nTest Preparation Analysis:")

prep_analysis = df.groupby("test preparation course")[
    ["math score", "reading score", "writing score"]
].mean().round(2)

print(prep_analysis)

prep_analysis.plot(
    kind="bar",
    figsize=(9, 5),
    width=0.7
)

plt.title("Test Preparation vs Student Performance")
plt.xlabel("Test Preparation Course")
plt.ylabel("Average Marks")
plt.xticks(rotation=0)
plt.legend(title="Subjects")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("test_preparation_analysis.png")
plt.show()

print("\nParental Education Analysis:")

parent_analysis = df.groupby("parental level of education")[
    ["math score", "reading score", "writing score"]
].mean().round(2)

print(parent_analysis)

parent_analysis.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.7
)

plt.title("Parental Education vs Student Performance")
plt.xlabel("Parental Education Level")
plt.ylabel("Average Marks")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Subjects")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("parental_education_analysis.png")
plt.show()

print("\nLunch Type Analysis:")

lunch_analysis = df.groupby("lunch")[
    ["math score", "reading score", "writing score"]
].mean().round(2)

print(lunch_analysis)

lunch_analysis.plot(
    kind="bar",
    figsize=(9, 5),
    width=0.7
)

plt.title("Lunch Type vs Student Performance")
plt.xlabel("Lunch Type")
plt.ylabel("Average Marks")
plt.xticks(rotation=0)
plt.legend(title="Subjects")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("lunch_analysis.png")
plt.show()

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.hist(df["math score"], bins=10, edgecolor="black")
plt.title("Math Score Distribution")
plt.xlabel("Math Marks")
plt.ylabel("Number of Students")

plt.subplot(1, 3, 2)
plt.hist(df["reading score"], bins=10, edgecolor="black")
plt.title("Reading Score Distribution")
plt.xlabel("Reading Marks")
plt.ylabel("Number of Students")

plt.subplot(1, 3, 3)
plt.hist(df["writing score"], bins=10, edgecolor="black")
plt.title("Writing Score Distribution")
plt.xlabel("Writing Marks")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.savefig("score_distribution.png")
plt.show()

print("\nCorrelation Analysis:")

correlation = df[
    ["math score", "reading score", "writing score"]
].corr()

print(correlation.round(2))



plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Student Score Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()