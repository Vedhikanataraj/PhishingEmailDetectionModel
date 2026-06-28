import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Suppress harmless Scikit-Learn warnings for cleaner terminal output
warnings.filterwarnings('ignore')

def load_data(filepath=None):
    """Safely attempts to load a CSV, falling back to mock data if it fails."""
    if filepath:
        try:
            print(f"[*] Attempting to load dataset from {filepath}...")
            df = pd.read_csv(filepath)
            
            # Input validation: Ensure required columns exist
            if not {'email_text', 'label'}.issubset(df.columns):
                raise ValueError("CSV must contain exactly 'email_text' and 'label' columns.")
            return df
        except Exception as e:
            print(f"[!] File error ({e}). Falling back to internal mock dataset.")

    # Upgraded Mock Dataset with intentional edge cases
    data = {
        'email_text': [
            "Hey team, don't forget the meeting at 3 PM today.",
            "URGENT: Your account has been compromised. Click http://secure-login-update.com",
            "Can you review the attached quarterly report?",
            "You have won a $1000 Walmart gift card! Claim here: http://free-money-now.net",
            "Lunch is in the breakroom, grab it while it's hot!",
            "Verify your banking details immediately to avoid account suspension.",
            "Let's sync up on the new project timeline tomorrow.",
            "Your invoice #4928 is attached. Please pay within 24 hours.",
            "Happy birthday! Hope you have a great day.",
            "Security Alert: Unauthorized login attempt. Verify identity at http://update-secure.org",
            "",                           # Edge Case 1: Empty string
            "http://malicious-link.com",  # Edge Case 2: Only a URL, no text
            "Just checking in on the project status.",
            pd.NA                         # Edge Case 3: Missing null data
        ],
        'label': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0] 
    }
    return pd.DataFrame(data)

def clean_text(text):
    """Sanitizes inputs to prevent pipeline crashes from NaN or empty strings."""
    if pd.isna(text) or str(text).strip() == "":
        return "empty_email_placeholder"
    return str(text)

def main():
    # Pass a filename here when you get one, e.g., load_data("emails.csv")
    df = load_data() 
    
    print("[*] Cleaning and preprocessing data...")
    # Apply our defensive sanitization
    df['email_text'] = df['email_text'].apply(clean_text)
    df['label'] = df['label'].astype(int)

    # Step 1: Stratified Split ensures a fair mix of 0s and 1s in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        df['email_text'], 
        df['label'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['label'] 
    )

    print("[*] Building Machine Learning Pipeline...")
    # Step 2: The Pipeline dictates strict execution order
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            stop_words='english', 
            max_features=5000, # Prevents memory overflow on massive datasets
            # Custom Regex: Captures normal words OR full URLs as distinct features
            token_pattern=r'(?u)\b\w+\b|https?://\S+' 
        )),
        # Alpha=1.0 applies Laplace smoothing to handle words never seen in training
        ('classifier', MultinomialNB(alpha=1.0)) 
    ])

    print("[*] Training the model...")
    pipeline.fit(X_train, y_train)

    print("[*] Evaluating model...\n")
    predictions = pipeline.predict(X_test)
    
    # Step 3: Generating clean, readable metrics
    accuracy = accuracy_score(y_test, predictions)
    conf_matrix = confusion_matrix(y_test, predictions)
    
    print("==========================================")
    print("      MODEL EVALUATION RESULTS            ")
    print("==========================================")
    print(f"Accuracy: {accuracy * 100:.2f}%\n")
    
    print("Confusion Matrix:")
    # Using Pandas to format the matrix nicely in the terminal
    matrix_df = pd.DataFrame(
        conf_matrix, 
        index=['Actual Safe (0)', 'Actual Phishing (1)'], 
        columns=['Predicted Safe (0)', 'Predicted Phishing (1)']
    )
    print(matrix_df)
    
    print("\nClassification Report:")
    # zero_division=0 prevents annoying warnings if the test set is too small
    print(classification_report(y_test, predictions, target_names=["Safe", "Phishing"], zero_division=0))

    # --- Step 4: Live Edge Case Testing ---
    print("\n==========================================")
    print("        LIVE EDGE CASE TESTING            ")
    print("==========================================")
    
    test_cases = [
        "Please review the document attached.",                   # Standard safe
        "http://click-me-for-free-money.com",                     # URL only
        "",                                                       # Empty string
        "URGENT PASSWORD RESET REQUIRES IMMEDIATE ACTION"         # Keywords only, no URL
    ]
    
    edge_predictions = pipeline.predict(test_cases)
    
    for text, pred in zip(test_cases, edge_predictions):
        label = "PHISHING" if pred == 1 else "SAFE"
        # Truncate long strings for cleaner printing
        display_text = text if len(text) < 45 else text[:42] + "..."
        display_text = display_text if display_text else "[EMPTY STRING]"
        print(f"[{label:<8}] : {display_text}")

if __name__ == "__main__":
    main()