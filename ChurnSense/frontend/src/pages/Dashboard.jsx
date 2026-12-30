import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Database,
  Users,
} from "lucide-react";
import {
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";

const PIE_COLORS = ["#60a5fa", "#fb7185"];

export default function Dashboard({
  modelInfo,
  modelInfoError,
  healthStatus,
  sessionPredictions,
}) {
  const totalAnalysed = sessionPredictions.length;
  const predictedChurnCount = sessionPredictions.filter(
    (p) => p.predicted_churn === 1
  ).length;
  const highRiskCount = sessionPredictions.filter(
    (p) => p.risk_category === "High"
  ).length;

  const churnDistribution =
    totalAnalysed > 0
      ? [
          { name: "No Churn (0)", value: totalAnalysed - predictedChurnCount },
          { name: "Churn (1)", value: predictedChurnCount },
        ]
      : [];

  return (
    <div className="space-y-6 py-2">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-4">
          <div className="flex items-center justify-between text-xs font-medium text-white/70">
            <span>Customers Analysed (Session)</span>
            <Users className="h-4 w-4 text-white" />
          </div>
          <p className="mt-2 text-2xl font-semibold text-white">
            {totalAnalysed}
          </p>
          <p className="mt-1 text-xs text-white/60">
            Backend historical store not exposed
          </p>
        </div>

        <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-4">
          <div className="flex items-center justify-between text-xs font-medium text-white/70">
            <span>Predicted Churn Count</span>
            <AlertTriangle className="h-4 w-4 text-white" />
          </div>
          <p className="mt-2 text-2xl font-semibold text-white">
            {predictedChurnCount}
          </p>
          <p className="mt-1 text-xs text-white/60">
            {totalAnalysed > 0
              ? `${((predictedChurnCount / totalAnalysed) * 100).toFixed(1)}% of session predictions`
              : "No predictions submitted yet"}
          </p>
        </div>

        <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-4">
          <div className="flex items-center justify-between text-xs font-medium text-white/70">
            <span>High-Risk Customers</span>
            <AlertTriangle className="h-4 w-4 text-white" />
          </div>
          <p className="mt-2 text-2xl font-semibold text-white">
            {highRiskCount}
          </p>
          <p className="mt-1 text-xs text-white/60">Risk category = High</p>
        </div>

        <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-4">
          <div className="flex items-center justify-between text-xs font-medium text-white/70">
            <span>Active Model</span>
            <CheckCircle2 className="h-4 w-4 text-white" />
          </div>
          <p className="mt-2 truncate text-lg font-semibold text-white">
            {modelInfo?.selected_model ||
              (healthStatus === "disconnected" ? "Unavailable" : "Loading...")}
          </p>
          <p className="mt-1 text-xs text-white/60">
            {modelInfo?.registered_model?.version
              ? `Version ${modelInfo.registered_model.version} (${modelInfo.registered_model.alias || "registered"})`
              : modelInfoError || "Waiting for /model-info"}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
          <h2 className="text-sm font-semibold text-white">
            Churn Distribution (Current Session)
          </h2>
          {totalAnalysed > 0 ? (
            <div className="mt-4 h-60">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={churnDistribution}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={80}
                    paddingAngle={2}
                  >
                    {churnDistribution.map((entry, idx) => (
                      <Cell
                        key={entry.name}
                        fill={PIE_COLORS[idx % PIE_COLORS.length]}
                      />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#061224",
                      borderColor: "rgba(255,255,255,0.2)",
                      color: "#ffffff",
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="mt-4 flex h-52 flex-col items-center justify-center rounded-md border border-dashed border-white/20 bg-[#061224]/50 p-4 text-center">
              <Database className="h-6 w-6 text-white" />
              <p className="mt-2 text-sm font-medium text-white">
                No session predictions yet
              </p>
              <p className="mt-1 text-xs text-white/65">
                The backend does not persist historical predictions. Run a prediction to populate session charts.
              </p>
              <Link
                to="/predict"
                className="mt-3 inline-flex items-center gap-1.5 rounded-md border border-white/25 bg-[#1d4ed8] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#2563eb]"
              >
                <span>Predict Customer</span>
                <ArrowRight className="h-3.5 w-3.5 text-white" />
              </Link>
            </div>
          )}
        </div>

        <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">
              Model Performance Summary
            </h2>
            <BarChart3 className="h-4 w-4 text-white" />
          </div>

          <div className="mt-4 space-y-3 text-sm">
            <div className="flex justify-between border-b border-white/10 pb-2">
              <span className="text-white/70">Algorithm</span>
              <span className="font-medium text-white">
                {modelInfo?.estimator_type || "Unavailable"}
              </span>
            </div>
            <div className="flex justify-between border-b border-white/10 pb-2">
              <span className="text-white/70">Selection Metric</span>
              <span className="font-medium text-white">
                {modelInfo?.scoring_metric || "Unavailable"}
              </span>
            </div>
            <div className="rounded-md border border-white/15 bg-white/10 p-3 text-xs text-white/90">
              Detailed evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix) are not exposed by the FastAPI backend. See{" "}
              <Link to="/models" className="font-semibold text-white underline">
                Models
              </Link>{" "}
              for model comparison &amp; ROC-AUC details.
            </div>
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
        <h2 className="text-sm font-semibold text-white">
          Recent Prediction Activity (Current Session)
        </h2>
        {sessionPredictions.length > 0 ? (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm text-white">
              <thead className="border-b border-white/15 text-xs uppercase text-white/65">
                <tr>
                  <th className="py-2 pr-4">Time</th>
                  <th className="py-2 pr-4">Customer ID</th>
                  <th className="py-2 pr-4">Prediction</th>
                  <th className="py-2 pr-4">Probability</th>
                  <th className="py-2 pr-4">Risk</th>
                  <th className="py-2">Model Version</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/10">
                {sessionPredictions.slice(0, 10).map((item, idx) => (
                  <tr key={`${item.timestamp}-${idx}`}>
                    <td className="py-2 pr-4 text-xs text-white/65">
                      {item.timestamp}
                    </td>
                    <td className="py-2 pr-4 font-medium text-white">
                      {item.customer_id || "—"}
                    </td>
                    <td className="py-2 pr-4">
                      {item.predicted_churn === 1 ? "Churn (1)" : "No Churn (0)"}
                    </td>
                    <td className="py-2 pr-4">
                      {(item.churn_probability * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 pr-4">{item.risk_category}</td>
                    <td className="py-2">v{item.model_version}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="mt-3 text-sm text-white/65">
            No prediction activity recorded in this session yet. Backend historical activity is unavailable.
          </p>
        )}
      </div>
    </div>
  );
}
