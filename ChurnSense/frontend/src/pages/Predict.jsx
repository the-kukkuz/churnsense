import { useState } from "react";
import { AlertCircle, CheckCircle2 } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import CustomerForm from "../components/CustomerForm";
import { explainChurn, extractApiError, predictChurn } from "../services/api";

const RISK_BADGE_STYLES = {
  Low: "border-emerald-400/40 bg-emerald-500/20 text-white",
  Medium: "border-amber-400/40 bg-amber-500/20 text-white",
  High: "border-rose-400/40 bg-rose-500/20 text-white",
};

const FEATURE_PLAIN_LABELS = {
  "Contract_Month-to-month": "Month-to-month plan",
  "Contract_One year": "One-year plan",
  "Contract_Two year": "Two-year plan",
  tenure: "Time as a customer",
  MonthlyCharges: "Monthly bill",
  TotalCharges: "Total amount paid",
  "InternetService_Fiber optic": "Fiber internet",
  InternetService_DSL: "DSL internet",
  InternetService_No: "No internet service",
  OnlineSecurity_No: "No online security",
  OnlineSecurity_Yes: "Has online security",
  OnlineBackup_No: "No online backup",
  OnlineBackup_Yes: "Has online backup",
  DeviceProtection_No: "No device protection",
  DeviceProtection_Yes: "Has device protection",
  TechSupport_No: "No tech support",
  TechSupport_Yes: "Has tech support",
  StreamingTV_Yes: "Uses streaming TV",
  StreamingTV_No: "No streaming TV",
  StreamingMovies_Yes: "Uses streaming movies",
  StreamingMovies_No: "No streaming movies",
  "PaymentMethod_Electronic check": "Pays by e-check",
  "PaymentMethod_Mailed check": "Pays by mail check",
  "PaymentMethod_Bank transfer (automatic)": "Auto bank pay",
  "PaymentMethod_Credit card (automatic)": "Auto card pay",
  PaperlessBilling_Yes: "Uses paperless bills",
  PaperlessBilling_No: "Uses paper bills",
  Partner_Yes: "Has a partner",
  Partner_No: "No partner",
  Dependents_Yes: "Has family at home",
  Dependents_No: "No family at home",
  MultipleLines_No: "Only one phone line",
  MultipleLines_Yes: "More than one phone line",
  PhoneService_No: "No phone service",
  PhoneService_Yes: "Has phone service",
  SeniorCitizen: "Senior citizen",
};

function cleanFeatureLabel(name) {
  const raw = name.replace(/^(cat__|num__)/, "");
  return FEATURE_PLAIN_LABELS[raw] || raw.replace(/_/g, ": ");
}

export default function Predict({ onPredictionSuccess }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [explanation, setExplanation] = useState(null);

  const handleSubmit = async (payload) => {
    if (loading) return;
    setLoading(true);
    setError("");

    try {
      const [predData, explainData] = await Promise.all([
        predictChurn(payload),
        explainChurn(payload),
      ]);
      setPrediction(predData);
      setExplanation(explainData);
      if (onPredictionSuccess) {
        onPredictionSuccess(predData);
      }
    } catch (err) {
      setPrediction(null);
      setExplanation(null);
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const positive = explanation?.positive_contributions || [];
  const negative = explanation?.negative_contributions || [];

  const chartData = [
    ...positive.map((item) => ({
      feature: cleanFeatureLabel(item.feature),
      shap_value: Number(item.shap_value.toFixed(4)),
    })),
    ...negative.map((item) => ({
      feature: cleanFeatureLabel(item.feature),
      shap_value: Number(item.shap_value.toFixed(4)),
    })),
  ].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-white/15 p-5">
        <div className="mb-4">
          <h1 className="text-base font-semibold text-white">
            Predict &amp; Explain Customer Churn
          </h1>
          <p className="text-xs text-white/65">
            Submits raw customer attributes to{" "}
            <code className="rounded bg-white/10 px-1 py-0.5 text-white">
              POST /predict
            </code>{" "}
            and{" "}
            <code className="rounded bg-white/10 px-1 py-0.5 text-white">
              POST /explain
            </code>
            .
          </p>
        </div>

        <CustomerForm
          onSubmit={handleSubmit}
          loading={loading}
          submitLabel="Predict & Explain"
        />
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-lg border border-rose-400/40 bg-rose-500/15 p-4 text-sm text-white">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-white" />
          <span>{error}</span>
        </div>
      )}

      {prediction && (
        <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <CheckCircle2 className="h-4 w-4 text-white" />
            <span>Prediction Result</span>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">Predicted Class</p>
              <p className="mt-1 text-lg font-semibold text-white">
                {prediction.predicted_churn === 1 ? "Churn (1)" : "No Churn (0)"}
              </p>
            </div>

            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">Churn Probability</p>
              <p className="mt-1 text-lg font-semibold text-white">
                {(prediction.churn_probability * 100).toFixed(2)}%
              </p>
            </div>

            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">Risk Category</p>
              <span
                className={`mt-1 inline-block rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                  RISK_BADGE_STYLES[prediction.risk_category] ||
                  "border-white/20 bg-white/10 text-white"
                }`}
              >
                {prediction.risk_category}
              </span>
            </div>

            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">Model Version</p>
              <p className="mt-1 text-lg font-semibold text-white">
                v{prediction.model_version}
              </p>
            </div>
          </div>
        </div>
      )}

      {explanation && (
        <div className="space-y-6">
          <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
            <h2 className="text-sm font-semibold text-white">
              Why did we get this result?
            </h2>
            <p className="mt-1 text-xs text-white/75">
              Red bars push the chance of leaving up. Green bars pull it down.
            </p>

            {chartData.length > 0 ? (
              <div className="mt-4 h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={chartData}
                    layout="vertical"
                    margin={{ top: 5, right: 20, left: 40, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.12)" />
                    <XAxis type="number" tick={{ fontSize: 12, fill: "#ffffff" }} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      width={170}
                      tick={{ fontSize: 11, fill: "#ffffff" }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f3b7dff",
                        borderColor: "rgba(255,255,255,0.2)",
                        color: "#ffffff",
                        borderRadius: "8px",
                      }}
                    />
                    <ReferenceLine x={0} stroke="rgba(255,255,255,0.5)" />
                    <Bar dataKey="shap_value" radius={[2, 2, 2, 2]}>
                      {chartData.map((entry) => (
                        <Cell
                          key={entry.feature}
                          fill={entry.shap_value >= 0 ? "#fb7185" : "#34d399"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="mt-3 text-sm text-white/65">
                No SHAP contribution values returned.
              </p>
            )}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
              <h3 className="text-sm font-semibold text-white">
                Reasons they may leave
              </h3>
              {positive.length > 0 ? (
                <ul className="mt-3 space-y-2 text-sm">
                  {positive.map((item) => (
                    <li
                      key={item.feature}
                      className="flex items-center justify-between rounded border border-rose-400/25 bg-rose-500/15 px-3 py-2 text-white"
                    >
                      <span className="font-medium">
                        {cleanFeatureLabel(item.feature)}
                      </span>
                      <span className="font-mono text-xs font-semibold">
                        +{item.shap_value.toFixed(2)}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-3 text-sm text-white/65">
                  Nothing is pushing this customer to leave.
                </p>
              )}
            </div>

            <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
              <h3 className="text-sm font-semibold text-white">
                Reasons they may stay
              </h3>
              {negative.length > 0 ? (
                <ul className="mt-3 space-y-2 text-sm">
                  {negative.map((item) => (
                    <li
                      key={item.feature}
                      className="flex items-center justify-between rounded border border-emerald-400/25 bg-emerald-500/15 px-3 py-2 text-white"
                    >
                      <span className="font-medium">
                        {cleanFeatureLabel(item.feature)}
                      </span>
                      <span className="font-mono text-xs font-semibold">
                        {item.shap_value.toFixed(2)}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-3 text-sm text-white/65">
                  No strong reasons to stay were found.
                </p>
              )}
            </div>
          </div>

          <div className="rounded-lg border border-white/15 bg-white/10 p-4 text-sm leading-relaxed text-white">
            <strong>In short:</strong> This customer has a{" "}
            <strong>{Math.round(explanation.churn_probability * 100)}%</strong>{" "}
            chance of leaving, so they will{" "}
            <strong>
              {explanation.predicted_churn === 1 ? "likely leave" : "likely stay"}
            </strong>
            .{" "}
            {positive[0] &&
              `The biggest reason to leave is: ${cleanFeatureLabel(positive[0].feature)}. `}
            {negative[0] &&
              `The biggest reason to stay is: ${cleanFeatureLabel(negative[0].feature)}.`}
          </div>
        </div>
      )}
    </div>
  );
}
