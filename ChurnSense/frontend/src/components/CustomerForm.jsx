import { useState } from "react";

export const DEFAULT_CUSTOMER_FORM = {
  customerID: "",
  gender: "Female",
  SeniorCitizen: 0,
  Partner: "No",
  Dependents: "No",
  tenure: 1,
  PhoneService: "Yes",
  MultipleLines: "No",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  OnlineBackup: "No",
  DeviceProtection: "No",
  TechSupport: "No",
  StreamingTV: "Yes",
  StreamingMovies: "Yes",
  Contract: "Month-to-month",
  PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
  MonthlyCharges: 95.5,
  TotalCharges: 95.5,
};

const INTERNET_FIELDS = [
  "OnlineSecurity",
  "OnlineBackup",
  "DeviceProtection",
  "TechSupport",
  "StreamingTV",
  "StreamingMovies",
];

const INPUT_CLASS =
  "w-full rounded-md border border-white/15 bg-[#061224]/80 px-3 py-2 text-sm text-white placeholder-white/40 focus:border-white/50 focus:outline-none disabled:bg-[#061224]/40 disabled:text-white/40";

function SelectField({ label, name, value, options, onChange, disabled = false }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-white/80">
        {label}
      </span>
      <select
        name={name}
        value={value}
        onChange={onChange}
        disabled={disabled}
        className={INPUT_CLASS}
      >
        {options.map((opt) => (
          <option
            key={opt.value ?? opt}
            value={opt.value ?? opt}
            className="bg-[#0a192f] text-white"
          >
            {opt.label ?? opt}
          </option>
        ))}
      </select>
    </label>
  );
}

export default function CustomerForm({
  onSubmit,
  loading,
  submitLabel = "Submit",
  initialValues = DEFAULT_CUSTOMER_FORM,
}) {
  const [form, setForm] = useState(initialValues);
  const [validationError, setValidationError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;
    setValidationError("");

    setForm((prev) => {
      const next = { ...prev, [name]: value };
      if (name === "PhoneService") {
        next.MultipleLines = value === "No" ? "No phone service" : "No";
      }
      if (name === "InternetService") {
        const defaultVal = value === "No" ? "No internet service" : "No";
        INTERNET_FIELDS.forEach((field) => {
          next[field] = defaultVal;
        });
      }
      return next;
    });
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (loading) return;

    const tenureNum = Number(form.tenure);
    const monthlyNum = Number(form.MonthlyCharges);
    const totalNum =
      form.TotalCharges === "" || form.TotalCharges === null
        ? null
        : Number(form.TotalCharges);

    if (Number.isNaN(tenureNum) || tenureNum < 0) {
      setValidationError("Tenure must be a non-negative number.");
      return;
    }
    if (Number.isNaN(monthlyNum) || monthlyNum < 0) {
      setValidationError("MonthlyCharges must be a non-negative number.");
      return;
    }
    if (totalNum !== null && (Number.isNaN(totalNum) || totalNum < 0)) {
      setValidationError("TotalCharges must be empty or a non-negative number.");
      return;
    }

    onSubmit({
      ...form,
      customerID: form.customerID.trim() ? form.customerID.trim() : null,
      SeniorCitizen: Number(form.SeniorCitizen),
      tenure: tenureNum,
      MonthlyCharges: monthlyNum,
      TotalCharges: totalNum,
    });
  };

  const hasPhone = form.PhoneService === "Yes";
  const hasInternet = form.InternetService !== "No";

  return (
    <form onSubmit={handleSubmit} className="space-y-5">
      {validationError && (
        <div className="rounded-md border border-rose-400/40 bg-rose-500/15 px-3 py-2 text-sm text-white">
          {validationError}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-white/80">
            Customer ID (Optional)
          </span>
          <input
            type="text"
            name="customerID"
            value={form.customerID}
            onChange={handleChange}
            placeholder="e.g. 7590-VHVEG"
            className={INPUT_CLASS}
          />
        </label>

        <SelectField
          label="Gender"
          name="gender"
          value={form.gender}
          options={["Female", "Male"]}
          onChange={handleChange}
        />

        <SelectField
          label="Senior Citizen"
          name="SeniorCitizen"
          value={form.SeniorCitizen}
          options={[
            { value: 0, label: "No (0)" },
            { value: 1, label: "Yes (1)" },
          ]}
          onChange={handleChange}
        />

        <SelectField
          label="Partner"
          name="Partner"
          value={form.Partner}
          options={["Yes", "No"]}
          onChange={handleChange}
        />

        <SelectField
          label="Dependents"
          name="Dependents"
          value={form.Dependents}
          options={["Yes", "No"]}
          onChange={handleChange}
        />

        <label className="block">
          <span className="mb-1 block text-xs font-medium text-white/80">
            Tenure (Months)
          </span>
          <input
            type="number"
            name="tenure"
            min="0"
            step="1"
            required
            value={form.tenure}
            onChange={handleChange}
            className={INPUT_CLASS}
          />
        </label>

        <SelectField
          label="Phone Service"
          name="PhoneService"
          value={form.PhoneService}
          options={["Yes", "No"]}
          onChange={handleChange}
        />

        <SelectField
          label="Multiple Lines"
          name="MultipleLines"
          value={form.MultipleLines}
          options={hasPhone ? ["Yes", "No"] : ["No phone service"]}
          onChange={handleChange}
          disabled={!hasPhone}
        />

        <SelectField
          label="Internet Service"
          name="InternetService"
          value={form.InternetService}
          options={["DSL", "Fiber optic", "No"]}
          onChange={handleChange}
        />

        {INTERNET_FIELDS.map((field) => (
          <SelectField
            key={field}
            label={field}
            name={field}
            value={form[field]}
            options={hasInternet ? ["Yes", "No"] : ["No internet service"]}
            onChange={handleChange}
            disabled={!hasInternet}
          />
        ))}

        <SelectField
          label="Contract"
          name="Contract"
          value={form.Contract}
          options={["Month-to-month", "One year", "Two year"]}
          onChange={handleChange}
        />

        <SelectField
          label="Paperless Billing"
          name="PaperlessBilling"
          value={form.PaperlessBilling}
          options={["Yes", "No"]}
          onChange={handleChange}
        />

        <SelectField
          label="Payment Method"
          name="PaymentMethod"
          value={form.PaymentMethod}
          options={[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
          ]}
          onChange={handleChange}
        />

        <label className="block">
          <span className="mb-1 block text-xs font-medium text-white/80">
            Monthly Charges ($)
          </span>
          <input
            type="number"
            name="MonthlyCharges"
            min="0"
            step="0.01"
            required
            value={form.MonthlyCharges}
            onChange={handleChange}
            className={INPUT_CLASS}
          />
        </label>

        <label className="block">
          <span className="mb-1 block text-xs font-medium text-white/80">
            Total Charges ($ — optional)
          </span>
          <input
            type="number"
            name="TotalCharges"
            min="0"
            step="0.01"
            value={form.TotalCharges ?? ""}
            onChange={handleChange}
            placeholder="Leave blank if new customer"
            className={INPUT_CLASS}
          />
        </label>
      </div>

      <div className="flex items-center justify-end gap-3 border-t border-white/10 pt-4">
        <button
          type="button"
          onClick={() => {
            setForm(DEFAULT_CUSTOMER_FORM);
            setValidationError("");
          }}
          disabled={loading}
          className="rounded-md border border-white/20 bg-white/10 px-4 py-2 text-sm font-medium text-white hover:bg-white/20 disabled:opacity-50"
        >
          Reset
        </button>
        <button
          type="submit"
          disabled={loading}
          className="rounded-md border border-white/25 bg-[#1d4ed8] px-4 py-2 text-sm font-medium text-white hover:bg-[#2563eb] disabled:cursor-not-allowed disabled:opacity-60"
        >
          {loading ? "Processing..." : submitLabel}
        </button>
      </div>
    </form>
  );
}
