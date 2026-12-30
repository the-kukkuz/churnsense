import { useState } from "react";
import { ChevronDown } from "lucide-react";

const FAQ_ITEMS = [
  {
    question: "How does ChurnSense predict customer churn?",
    answer:
      "You enter raw customer attributes (demographics, tenure, subscribed services, contract type, and charges) in the Predict tab. FastAPI passes the record through a persisted Scikit-learn Pipeline containing a ColumnTransformer (median/mode imputation, StandardScaler, and OneHotEncoder) followed by the selected GradientBoostingClassifier.",
  },
  {
    question: "Which models were evaluated and why was Gradient Boosting chosen?",
    answer:
      "Three Scikit-learn algorithms were tuned with 5-fold Stratified Cross-Validation (GridSearchCV): Logistic Regression, Random Forest, and Gradient Boosting. Gradient Boosting achieved the highest Validation ROC-AUC (0.8522) and was confirmed on the untouched held-out test split (ROC-AUC 0.8444, Accuracy 0.7991).",
  },
  {
    question: "How are the Low, Medium, and High risk categories assigned?",
    answer:
      "The predicted churn probability is mapped to configurable thresholds in FastAPI: Low (< 0.33), Medium (0.33 to < 0.66), and High (>= 0.66). These thresholds can be adjusted via environment variables (RISK_LOW_THRESHOLD and RISK_HIGH_THRESHOLD) without retraining the model.",
  },
  {
    question: "How does the SHAP explanation work?",
    answer:
      "POST /explain uses shap.TreeExplainer on the trained GradientBoostingClassifier and aligns each contribution with the exact transformed feature names from the ColumnTransformer. Positive SHAP values push the prediction toward Churn; negative values push toward No Churn.",
  },
  {
    question: "How are experiments, model versions, and feature drift handled?",
    answer:
      "Training runs are tracked in MLflow (experiment ChurnSense-Churn-Prediction) and the selected pipeline is registered as ChurnSense-Churn-Classifier (alias @candidate). Feature drift is monitored offline against the 4,507-row training split using quantile Population Stability Index (PSI) for numeric features and PSI/TVD for categorical features.",
  },
];

export default function Faq() {
  const [openIndex, setOpenIndex] = useState(0);

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
        <h1 className="text-base font-semibold text-white">
          How It Works — Frequently Asked Questions
        </h1>
        <p className="mt-1 text-xs text-white/65">
          Architecture, preprocessing, model selection, SHAP explainability, and monitoring overview.
        </p>
      </div>

      <div className="space-y-3">
        {FAQ_ITEMS.map((item, idx) => {
          const isOpen = openIndex === idx;
          return (
            <div
              key={item.question}
              className="rounded-lg border border-white/15 bg-[#0d213f]/80"
            >
              <button
                type="button"
                onClick={() => setOpenIndex(isOpen ? -1 : idx)}
                className="flex w-full items-center justify-between px-5 py-4 text-left"
              >
                <span className="text-sm font-semibold text-white">
                  {item.question}
                </span>
                <ChevronDown
                  className={`h-4 w-4 shrink-0 text-white transition-transform ${
                    isOpen ? "rotate-180" : ""
                  }`}
                />
              </button>
              {isOpen && (
                <div className="border-t border-white/10 px-5 py-3.5 text-sm leading-relaxed text-white/80">
                  {item.answer}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
