import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import xgboost as xgb

# Paths
SMS_CSV = 'data/raw/sms/sms_phishing.csv'      # original SMS dataset
FEEDBACK_CSV = 'feedback_log.csv'              # collected feedback
MODEL_OUT = 'models/sms_xgb_updated.pkl'
VECTORIZER_OUT = 'models/tfidf_vectorizer_updated.pkl'

# 1. Load original SMS data
df_sms = pd.read_csv(SMS_CSV, sep='\t', header=None, names=['label', 'text'])
df_sms['label'] = df_sms['label'].map({'ham': 0, 'spam': 1})
print(f"Original SMS samples: {len(df_sms)}")

# 2. Load feedback data (if exists)
try:
    df_fb = pd.read_csv(FEEDBACK_CSV)
    # We need to map feedback_label to label (0/1)
    # Also need the original content – but feedback only stores request_id, not content.
    # For simplicity, we assume feedback is stored with 'content'? Actually our current feedback only stores request_id, label, timestamp.
    # So we cannot directly use feedback to retrain without content.
    # Alternative: modify feedback endpoint to also store content (suggested improvement).
    print("Feedback file found, but currently only contains request_id, not content. Skipping feedback for now.")
    # For a full retraining, you would need to log content as well. Let's extend the endpoint.
except:
    print("No feedback file yet, skipping feedback merge.")

# 3. Train initial model (or update existing)
vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
X = vectorizer.fit_transform(df_sms['text'])
y = df_sms['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, 
                          use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"New model accuracy on test set: {acc:.4f}")

joblib.dump(model, MODEL_OUT)
joblib.dump(vectorizer, VECTORIZER_OUT)
print(f"Model saved to {MODEL_OUT}")