import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Load Data
df = pd.read_csv('salary_data_advanced.csv')

# 2. Preprocess Categorical Columns
encoders = {}
categorical_cols = ['Education', 'JobRole', 'Location']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le  

# 3. Preprocess Multi-Select Skills Column
master_skills = ['Python', 'SQL', 'Machine Learning', 'Java', 'Management', 'JavaScript']

for skill in master_skills:
    df[skill] = df['Skills'].apply(lambda x: 1 if skill in str(x) else 0)

df = df.drop(columns=['Skills'])

# 4. Define Features (X) and Target (y)
X = df.drop(columns=['Salary'])
y = df['Salary']
model_features = list(X.columns)

# 5. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Save Model and Metadata
payload = {
    'model': model,
    'encoders': encoders,
    'master_skills': master_skills,
    'model_features': model_features
}
joblib.dump(payload, 'advanced_salary_artifacts.pkl')
print("\n--- Success! Model trained and 'advanced_salary_artifacts.pkl' generated! ---")