import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error

# Create necessary directories
os.makedirs("models", exist_ok=True)
os.makedirs("static/images/eda", exist_ok=True)

# 1. Load Dataset
data_path = "datasets/hdi_raw.csv"
print(f"Loading raw data from {data_path}...")
df = pd.read_csv(data_path, encoding="latin-1")

# 2. Data Preprocessing & Melting
print("Melting wide dataset into longitudinal format...")
rows = []
years = list(range(1990, 2023))

for idx, row in df.iterrows():
    country = row['country']
    region = row['region']
    hdicode = row['hdicode']
    iso3 = row['iso3']
    for yr in years:
        hdi_val = row.get(f'hdi_{yr}', np.nan)
        le_val = row.get(f'le_{yr}', np.nan)
        eys_val = row.get(f'eys_{yr}', np.nan)
        mys_val = row.get(f'mys_{yr}', np.nan)
        gni_val = row.get(f'gnipc_{yr}', np.nan)
        
        # Skip if all key metrics are null for this country-year
        if pd.isna(hdi_val) and pd.isna(le_val) and pd.isna(eys_val) and pd.isna(mys_val) and pd.isna(gni_val):
            continue
            
        rows.append({
            'country': country,
            'region': region if not pd.isna(region) else 'Other',
            'iso3': iso3,
            'hdicode': hdicode if not pd.isna(hdicode) else 'Unknown',
            'year': yr,
            'hdi': float(hdi_val) if not pd.isna(hdi_val) else np.nan,
            'le': float(le_val) if not pd.isna(le_val) else np.nan,
            'eys': float(eys_val) if not pd.isna(eys_val) else np.nan,
            'mys': float(mys_val) if not pd.isna(mys_val) else np.nan,
            'gni': float(gni_val) if not pd.isna(gni_val) else np.nan,
        })

melted_df = pd.DataFrame(rows)
print(f"Melted dataset shape: {melted_df.shape}")

# Save melted/cleaned CSV for database seeding and backup
melted_df.to_csv("datasets/hdi_clean.csv", index=False)
print("Saved clean melted dataset to datasets/hdi_clean.csv")

# 3. Handle Missing Values (Mean Imputation)
print("Performing mean imputation on features...")
# We train our model on complete target labels (hdi), so we drop rows where target 'hdi' is NaN
train_df = melted_df.dropna(subset=['hdi']).copy()

# Fill feature NaNs with column means
imputation_values = {
    'le': train_df['le'].mean(),
    'eys': train_df['eys'].mean(),
    'mys': train_df['mys'].mean(),
    'gni': train_df['gni'].mean()
}
print(f"Imputation values: {imputation_values}")

for col, val in imputation_values.items():
    train_df[col] = train_df[col].fillna(val)

# 4. Label Encoding
print("Executing label encoding on categorical variables...")
le_region = LabelEncoder()
train_df['region_encoded'] = le_region.fit_transform(train_df['region'])

le_hdicode = LabelEncoder()
train_df['hdicode_encoded'] = le_hdicode.fit_transform(train_df['hdicode'])

# Save label encoders for later use in predictions / web app
with open("models/region_encoder.pkl", "wb") as f:
    pickle.dump(le_region, f)
with open("models/hdicode_encoder.pkl", "wb") as f:
    pickle.dump(le_hdicode, f)
with open("models/imputation_values.pkl", "wb") as f:
    pickle.dump(imputation_values, f)

# 5. Exploratory Data Analysis (EDA)
print("Generating EDA charts...")
sns.set_theme(style="darkgrid")

# Plot 1: Correlation Heatmap
plt.figure(figsize=(8, 6))
corr_matrix = train_df[['hdi', 'le', 'eys', 'mys', 'gni', 'region_encoded']].corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5)
plt.title("Correlation Matrix of HDI Components")
plt.tight_layout()
plt.savefig("static/images/eda/correlation_heatmap.png")
plt.close()

# Plot 2: Distribution of HDI Score
plt.figure(figsize=(8, 5))
sns.histplot(train_df['hdi'], kde=True, color="#4F46E5", bins=30)
plt.axvline(train_df['hdi'].mean(), color="red", linestyle="--", label=f"Mean: {train_df['hdi'].mean():.3f}")
plt.title("Distribution of Human Development Index (HDI) Scores")
plt.xlabel("HDI Score")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("static/images/eda/hdi_distribution.png")
plt.close()

# Plot 3: Strip Plot of HDI across Regions
plt.figure(figsize=(10, 6))
sns.stripplot(x="region", y="hdi", data=train_df, hue="region", palette="Set2", alpha=0.6, jitter=0.2, legend=False)
plt.title("Human Development Index (HDI) distribution by Region")
plt.xlabel("Region")
plt.ylabel("HDI Score")
plt.tight_layout()
plt.savefig("static/images/eda/hdi_strip_plot.png")
plt.close()

print("EDA charts saved to static/images/eda/")

# 6. Train-Test Split
print("Splitting independent and dependent variables...")
# Dependent variable (y) and Independent variables (X)
X = train_df[['le', 'eys', 'mys', 'gni']]
y = train_df['hdi']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
print(f"Training set shape: {X_train.shape}, Testing set shape: {X_test.shape}")

# 7. Model Building & Training
print("Fitting Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)

# 8. Model Evaluation
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

print(f"Model Training R-Squared Score: {train_acc:.5f}")
print(f"Model Testing R-Squared Score (R2): {r2:.5f}")
print(f"Mean Squared Error (MSE): {mse:.7f}")
print("Coefficients:", {col: coef for col, coef in zip(X.columns, model.coef_)})
print("Intercept:", model.intercept_)

# Save metrics for registration in database later
model_metrics = {
    'r2_score': float(r2),
    'accuracy_score': float(test_acc), # we use test score as accuracy representation
    'algorithm': 'Linear Regression',
    'total_rows': len(melted_df),
    'total_cols': len(melted_df.columns)
}
with open("models/model_metrics.pkl", "wb") as f:
    pickle.dump(model_metrics, f)

# Plot 4: Actual vs Predicted Scatter Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color="#10B981", edgecolors='w', s=30)
# Diagonal reference line
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title(f"Linear Regression: Actual vs Predicted HDI\n(R² = {r2:.4f})")
plt.xlabel("Actual HDI")
plt.ylabel("Predicted HDI")
plt.tight_layout()
plt.savefig("static/images/eda/actual_vs_predicted.png")
plt.close()

# 9. Model Serialization
model_file_path = "models/HDI.pkl"
print(f"Serializing trained model to {model_file_path}...")
with open(model_file_path, "wb") as f:
    pickle.dump(model, f)

print("ML pipeline complete!")
