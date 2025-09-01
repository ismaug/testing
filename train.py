#model_pipeline/train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocess import full_preprocess, preprocessor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# Full preprocessing pipeline
df = full_preprocess(r"C:\Users\rafae\OneDrive\Documents\Assement\Food_Delivery_Times.csv", drop_outliers=True)

# Split features and target
X = df.drop(columns=['Delivery_Time_min'])
y = df['Delivery_Time_min']
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Pipeline up
preprocessor = preprocessor()
model = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

# Train the model
model.fit(X_train, y_train)

# Evaluate the model
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print("Train R^2:", model.score(X_train, y_train))
print("Test R^2:", model.score(X_test, y_test))