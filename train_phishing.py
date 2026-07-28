import os
import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.nlp_detector import PhishingScamDetector

def main():
    print("="*60)
    print("   AI PHISHING & SMS/EMAIL SCAM DETECTOR - TRAINING PIPELINE")
    print("="*60)

    raw_dir = os.path.join("data", "raw")
    text_csvs = [f for f in os.listdir(raw_dir) if f.endswith(".csv") and ("sms" in f.lower() or "phish" in f.lower() or "spam" in f.lower() or "text" in f.lower())]

    if text_csvs:
        csv_path = os.path.join(raw_dir, text_csvs[0])
        print(f"[Main] Loading custom text dataset from: {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Auto-detect text and label columns
        text_col = [c for c in df.columns if "text" in c.lower() or "sms" in c.lower() or "message" in c.lower() or "email" in c.lower()][0]
        label_col = [c for c in df.columns if "label" in c.lower() or "target" in c.lower() or "spam" in c.lower() or "phish" in c.lower() or "class" in c.lower()][0]

        print(f"[Main] Detected Text Column: '{text_col}' | Label Column: '{label_col}'")
        texts = df[text_col].astype(str).tolist()
        
        # Map labels to 0 and 1
        raw_labels = df[label_col].tolist()
        labels = [1 if str(l).lower() in ["1", "spam", "phishing", "scam", "smish", "bad"] else 0 for l in raw_labels]

    else:
        print("[Main] No raw text CSV found in data/raw/. Using built-in Phishing & SMS Scam benchmark dataset...")
        texts, labels = PhishingScamDetector.get_benchmark_dataset()

    print(f"[Main] Dataset Loaded | Total Samples: {len(texts)} (Phishing/Scam: {sum(labels)} | Legit: {len(labels) - sum(labels)})")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)

    # Train Detector
    detector = PhishingScamDetector()
    t0 = time.time()
    detector.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"[Main] NLP Training complete in {train_time:.4f} seconds.")

    # Evaluation
    print("\n[Main] Evaluating on Test Set...")
    test_preds = []
    test_probs = []
    for text in X_test:
        res = detector.predict(text)
        test_preds.append(int(res["is_phishing"]))
        test_probs.append(res["scam_probability"])

    acc = accuracy_score(y_test, test_preds)
    prec = precision_score(y_test, test_preds, zero_division=0)
    rec = recall_score(y_test, test_preds, zero_division=0)
    f1 = f1_score(y_test, test_preds, zero_division=0)
    roc_auc = roc_auc_score(y_test, test_probs)

    print("\n" + "="*50)
    print("      PHISHING DETECTOR PERFORMANCE METRICS       ")
    print("="*50)
    print(f" Accuracy          : {acc * 100:.2f}%")
    print(f" Precision         : {prec * 100:.2f}%")
    print(f" Recall (Catch Rate): {rec * 100:.2f}%")
    print(f" F1 Score          : {f1:.4f}")
    print(f" ROC-AUC           : {roc_auc:.4f}")
    print("="*50 + "\n")

    # Export Artifact
    os.makedirs("models", exist_ok=True)
    export_path = os.path.join("models", "phishing_model.joblib")
    joblib.dump(detector, export_path)
    print(f"\n[Main] Serialized Phishing Model Artifact to: {export_path}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
