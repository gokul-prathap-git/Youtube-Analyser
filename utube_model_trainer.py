import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

def train_and_save_model(data_path='youtube_data.csv', save_path='youtube_popularity_model.pkl'):
    """
    Loads data, preprocesses, trains the Gradient Boosting model, performs
    hyperparameter tuning, and saves the best model AND the scaler together
    in a dictionary to a pickle file.
    """
    print("--- Starting Model Training ---")

    try:
        # 1. Load and Prepare Data
        df = pd.read_csv(data_path)
        print(f"Dataset '{data_path}' loaded successfully.")
    except FileNotFoundError:
        print(f"FATAL ERROR: The data file '{data_path}' was not found. Please ensure it's in the correct directory.")
        return

    df_processed = df.drop(columns=['channel_id', 'channel_name', 'retrieved_at'])
    X = df_processed.drop('subscribers', axis=1)
    y = df_processed['subscribers']

    # Log transform the target variable 'y' to handle skewness
    y_log = np.log1p(y)

    # 2. Split and Scale Data
    X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Data has been split and features have been scaled.")

    # 3. Model Training and Hyperparameter Tuning
    gbr = GradientBoostingRegressor(random_state=42)
    
    # Define a focused parameter grid for efficient tuning
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 4, 5]
    }

    print("\nPerforming GridSearchCV for Gradient Boosting Regressor...")
    grid_search = GridSearchCV(estimator=gbr, param_grid=param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=1)
    grid_search.fit(X_train_scaled, y_train)

    print(f"\nBest parameters found: {grid_search.best_params_}")
    best_model = grid_search.best_estimator_

    # 4. Evaluate the Best Model on the test set
    y_pred_log = best_model.predict(X_test_scaled)
    y_test_original = np.expm1(y_test)
    y_pred_original = np.expm1(y_pred_log)
    
    final_r2 = r2_score(y_test_original, y_pred_original)
    print(f"\nBest Tuned Model R2 Score on Test Set: {final_r2:.4f}")

    # 5. *** THE CRITICAL FIX ***
    # Save both the model and the scaler together in a single dictionary object.
    artifacts = {
        'model': best_model,
        'scaler': scaler
    }
    with open(save_path, 'wb') as file:
        pickle.dump(artifacts, file)

    print(f"\n---  Model and scaler saved successfully to '{save_path}' ---")

if __name__ == '__main__':
    # This block runs when you execute 'python utube_model_trainer.py'
    train_and_save_model()