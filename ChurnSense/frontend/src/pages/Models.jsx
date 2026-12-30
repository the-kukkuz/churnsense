import { AlertCircle, CheckCircle2, RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const CANDIDATE_MODELS = [
  {
    name: "Gradient Boosting",
    key: "gradient_boosting",
    cvRocAuc: 0.8438,
    valRocAuc: 0.8522,
    valF1: 0.585,
    testRocAuc: 0.8444,
    hyperparameters: "learning_rate=0.05, max_depth=3, n_estimators=100",
    selected: true,
  },
  {
    name: "Logistic Regression",
    key: "logistic_regression",
    cvRocAuc: 0.8437,
    valRocAuc: 0.8484,
    valF1: 0.6229,
    testRocAuc: null,
    hyperparameters: "C=10.0, class_weight=None",
    selected: false,
  },
  {
    name: "Random Forest",
    key: "random_forest",
    cvRocAuc: 0.8438,
    valRocAuc: 0.8477,
    valF1: 0.4935,
    testRocAuc: null,
    hyperparameters: "n_estimators=200, max_depth=5, min_samples_split=2",
    selected: false,
  },
];

export default function Models({
  modelInfo,
  modelInfoLoading,
  modelInfoError,
  onReload,
}) {
  const reg = modelInfo?.registered_model || {};

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
        <div className="flex items-center justify-between">
          <h1 className="text-base font-semibold text-white">
            Active Registered Model (<code className="text-xs">GET /model-info</code>)
          </h1>
          <button
            type="button"
            onClick={onReload}
            className="inline-flex items-center gap-1.5 rounded-md border border-white/20 bg-white/10 px-2.5 py-1 text-xs font-medium text-white hover:bg-white/20"
          >
            <RefreshCw className="h-3.5 w-3.5 text-white" />
            <span>Refresh</span>
          </button>
        </div>

        {modelInfoLoading ? (
          <p className="mt-3 text-sm text-white/65">Loading /model-info...</p>
        ) : modelInfoError ? (
          <div className="mt-3 flex items-start gap-2 rounded-md border border-rose-400/40 bg-rose-500/15 p-3 text-sm text-white">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-white" />
            <span>{modelInfoError}</span>
          </div>
        ) : (
          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">Selected Model</p>
              <p className="mt-1 text-sm font-semibold text-white">
                {modelInfo?.selected_model || "Unavailable"}
              </p>
            </div>
            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">Algorithm</p>
              <p className="mt-1 text-sm font-semibold text-white">
                {modelInfo?.estimator_type || "Unavailable"}
              </p>
            </div>
            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">Registry Version &amp; Alias</p>
              <p className="mt-1 text-sm font-semibold text-white">
                {reg.version ? `v${reg.version} (${reg.alias})` : "Unavailable"}
              </p>
            </div>
            <div className="rounded-md border border-white/15 bg-[#061224]/70 p-3">
              <p className="text-xs text-white/65">MLflow Run ID</p>
              <p className="mt-1 truncate font-mono text-xs text-white/90">
                {reg.run_id || "Unavailable"}
              </p>
            </div>
          </div>
        )}
      </div>

      <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
        <h2 className="text-sm font-semibold text-white">
          ROC-AUC Comparison Across Considered Models
        </h2>
        <p className="mt-1 text-xs text-white/65">
          5-Fold Stratified CV ROC-AUC and Validation ROC-AUC from Phase 4/5 evaluation (<code className="rounded bg-white/10 px-1 py-0.5 text-white">reports/model_comparison.md</code>). Held-out Test ROC-AUC for the selected Gradient Boosting pipeline is <code className="rounded bg-white/10 px-1 py-0.5 text-white">0.8444</code>.
        </p>

        <div className="mt-4 h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={CANDIDATE_MODELS}
              margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.12)" />
              <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#ffffff" }} />
              <YAxis domain={[0.8, 0.87]} tick={{ fontSize: 12, fill: "#ffffff" }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#061224",
                  borderColor: "rgba(255,255,255,0.2)",
                  color: "#ffffff",
                }}
              />
              <Legend wrapperStyle={{ color: "#ffffff" }} />
              <Bar dataKey="cvRocAuc" name="5-Fold CV ROC-AUC" fill="#93c5fd" radius={[3, 3, 0, 0]} />
              <Bar dataKey="valRocAuc" name="Validation ROC-AUC" fill="#ffffff" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-lg border border-white/15 bg-[#0d213f]/80 p-5">
        <h2 className="text-sm font-semibold text-white">Models Considered</h2>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-sm text-white">
            <thead className="border-b border-white/15 text-xs uppercase text-white/65">
              <tr>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">CV ROC-AUC</th>
                <th className="py-2 pr-4">Val ROC-AUC</th>
                <th className="py-2 pr-4">Val F1</th>
                <th className="py-2 pr-4">Test ROC-AUC</th>
                <th className="py-2">Selected Hyperparameters</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10">
              {CANDIDATE_MODELS.map((m) => (
                <tr key={m.key} className={m.selected ? "bg-white/5" : ""}>
                  <td className="py-2.5 pr-4 font-medium text-white">
                    <span className="inline-flex items-center gap-1.5">
                      {m.name}
                      {m.selected && (
                        <CheckCircle2 className="h-3.5 w-3.5 text-white" />
                      )}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-xs">{m.cvRocAuc.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 font-mono text-xs font-semibold">{m.valRocAuc.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 font-mono text-xs">{m.valF1.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 font-mono text-xs">
                    {m.testRocAuc ? m.testRocAuc.toFixed(4) : "Not evaluated"}
                  </td>
                  <td className="py-2.5 font-mono text-xs text-white/75">
                    {m.hyperparameters}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
