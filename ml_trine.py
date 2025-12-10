# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from tpot import TPOTClassifier
from xgboost import XGBClassifier
import pickle

# Load the data
data = pd.read_csv("HepatitisCdata.csv")  # Ensure this CSV file is in your working directory

# Drop any unnamed columns that might have been added as index columns
data = data.loc[:, ~data.columns.str.contains('^Unnamed')]

# Convert categorical variables to numerical values if needed
# Encoding 'Category' and 'Sex' columns as an example
label_encoder = LabelEncoder()
data['Category'] = label_encoder.fit_transform(data['Category'])
data['Sex'] = label_encoder.fit_transform(data['Sex'])

# Split features and target
X = data.drop(columns=['Category'])  # Category is assumed to be the target
y = data['Category']

# Split the dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 1: AutoML Baseline Model with TPOT
print("Training AutoML baseline model with TPOT...")
tpot = TPOTClassifier(generations=5, population_size=50, verbosity=2, random_state=42)
tpot.fit(X_train, y_train)

# Evaluate the AutoML model
tpot_score = tpot.score(X_test, y_test)
print("AutoML Score:", tpot_score)

# Export the TPOT model as Python code for reference
tpot.export('tpot_pipeline.py')  # Saves the generated pipeline code to a file

# Step 2: Train XGBoost Model
print("Training XGBoost model...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
xgb_model.fit(X_train, y_train)

# Make predictions and evaluate XGBoost
y_pred = xgb_model.predict(X_test)
xgb_accuracy = accuracy_score(y_test, y_pred)
print("XGBoost Accuracy:", xgb_accuracy)
print("Classification Report:\n", classification_report(y_test, y_pred))

# Save the trained XGBoost model to a file
with open("model.pkl", "wb") as model_file:
    pickle.dump(xgb_model, model_file)

print("XGBoost model saved as model.pkl")