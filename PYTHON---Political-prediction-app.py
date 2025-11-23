import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np
import sys
import os

# --- SIMULATED HISTORICAL DATA ---
# This data is used to train the model. It simulates the relationship between
# public opinion/economics and election outcomes.
# Features: [Approval Rating (%), GDP Change (%)]
# Target: [Incumbent Wins (1) or Loses (0)]
# Higher approval and positive GDP change generally correlates with an incumbent win.
SIMULATED_DATA = {
    'Approval': [0.55, 0.42, 0.60, 0.38, 0.51, 0.65, 0.45, 0.32, 0.58, 0.49],
    'GDP_Change': [0.03, -0.01, 0.04, -0.02, 0.01, 0.05, 0.00, -0.03, 0.02, 0.01],
    'Incumbent_Win': [1, 0, 1, 0, 1, 1, 0, 0, 1, 0]
}
df = pd.DataFrame(SIMULATED_DATA)

def train_prediction_model(dataframe):
    """
    Trains a Logistic Regression model on the simulated data.
    Logistic Regression is used here to predict the probability of a win (1).
    """
    print("--------------------------------------------------")
    print("        Political Prediction Model Trainer        ")
    print("--------------------------------------------------")
    print(f"Training on {len(dataframe)} historical data points...")

    # Define features (X) and target (y)
    X = dataframe[['Approval', 'GDP_Change']]
    y = dataframe['Incumbent_Win']

    try:
        # Initialize and train the Logistic Regression model
        model = LogisticRegression(random_state=42)
        model.fit(X, y)
        print("✅ Model trained successfully using Logistic Regression.")
        print(f"   Features influencing prediction: {list(X.columns)}")
        return model
    except Exception as e:
        print(f"❌ An error occurred during model training: {e}")
        # A quick check for common installation issues in a self-contained script
        if 'sklearn' not in sys.modules:
             print("Please ensure 'scikit-learn' and 'pandas' are installed: pip install pandas scikit-learn")
        sys.exit(1)

def get_user_input():
    """Prompts the user for current political metrics."""
    print("\n--------------------------------------------------")
    print("    Enter Current Metrics for Prediction Input    ")
    print("--------------------------------------------------")
    
    # 1. Get Approval Rating
    while True:
        try:
            approval_str = input("Enter Incumbent Approval Rating (40% as 0.40): ")
            approval = float(approval_str)
            if 0.0 <= approval <= 1.0:
                break
            else:
                print("⚠️ Approval rating must be between 0.0 and 1.0. Try again.")
        except ValueError:
            print("❌ Invalid input. Please enter a numerical decimal value (e.g., 0.52).")

    # 2. Get GDP Change
    while True:
        try:
            gdp_str = input("Enter Recent Quarterly GDP Change (2.5% growth as 0.025, or -1.0% decline as -0.01): ")
            gdp_change = float(gdp_str)
            break
        except ValueError:
            print("❌ Invalid input. Please enter a numerical decimal value.")

    # Return the input as a pandas DataFrame row for prediction
    return pd.DataFrame({'Approval': [approval], 'GDP_Change': [gdp_change]})

def predict_outcome(model, new_data):
    """Uses the trained model to predict the outcome and prints the results."""

    # Predict the probability of the incumbent winning (class 1)
    # predict_proba returns [[prob_loss, prob_win]]
    probabilities = model.predict_proba(new_data)
    win_probability = probabilities[0][1] # Probability of class 1 (Incumbent Win)

    print("\n--------------------------------------------------")
    print("             📊 Prediction Results 📊             ")
    print("--------------------------------------------------")
    print(f"Input Metrics:")
    print(f"  - Approval Rating: {new_data['Approval'].iloc[0] * 100:.1f}%")
    print(f"  - GDP Change: {new_data['GDP_Change'].iloc[0] * 100:.2f}%")
    print("--------------------------------------------------")

    print(f"Calculated Win Probability (Incumbent): {win_probability * 100:.2f}%")

    # Determine the final prediction based on a 50% threshold
    if win_probability >= 0.5:
        outcome = "WIN"
        message = "✅ Model Prediction: The Incumbent Party is highly favored to WIN the next election."
    else:
        outcome = "LOSE"
        message = "🔻 Model Prediction: The Incumbent Party is favored to LOSE the next election."

    print(f"\nFinal Prediction: {outcome}")
    print(message)
    print("--------------------------------------------------")


def main():
    """Main function to run the political prediction app."""
    # Clear console (for better terminal output presentation)
    os.system('cls' if os.name == 'nt' else 'clear') 

    # 1. Train the model
    predictor_model = train_prediction_model(df)

    # 2. Get new data from user
    new_metrics = get_user_input()

    # 3. Predict the outcome
    predict_outcome(predictor_model, new_metrics)
    
if __name__ == "__main__":
    # Check for required libraries before starting the main process
    try:
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        main()
    except ImportError:
        print("\n❌ ERROR: This application requires the 'pandas' and 'scikit-learn' libraries.")
        print("Please install them using: pip install pandas scikit-learn")
        sys.exit(1)
