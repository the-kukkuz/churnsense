import axios from "axios";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    "Content-Type": "application/json",
  },
});

/**
 * Normalize Axios errors into readable messages for UI error states.
 */
export function extractApiError(error) {
  if (!error) return "An unexpected error occurred.";
  if (error.response) {
    const { status, data } = error.response;
    if (Array.isArray(data?.detail)) {
      const details = data.detail
        .map((item) => {
          const loc = Array.isArray(item.loc)
            ? item.loc.filter((part) => part !== "body").join(".")
            : "";
          return loc ? `${loc}: ${item.msg}` : item.msg;
        })
        .join("; ");
      return `Validation error (${status}): ${details}`;
    }
    if (typeof data?.detail === "string") {
      return `Server error (${status}): ${data.detail}`;
    }
    if (typeof data?.error === "string") {
      return `Server error (${status}): ${data.error}`;
    }
    return `Request failed with status ${status}.`;
  }
  if (error.request) {
    return `Network error: Unable to reach backend at ${API_BASE_URL}.`;
  }
  return error.message || "Unexpected request error.";
}

export async function getHealth() {
  const response = await apiClient.get("/health");
  if (!response.data) {
    throw new Error("Empty response from /health.");
  }
  return response.data;
}

export async function getModelInfo() {
  const response = await apiClient.get("/model-info");
  if (!response.data) {
    throw new Error("Empty response from /model-info.");
  }
  return response.data;
}

export async function predictChurn(customerPayload) {
  const response = await apiClient.post("/predict", customerPayload);
  if (!response.data) {
    throw new Error("Empty response from /predict.");
  }
  return response.data;
}

export async function explainChurn(customerPayload) {
  const response = await apiClient.post("/explain", customerPayload);
  if (!response.data) {
    throw new Error("Empty response from /explain.");
  }
  return response.data;
}

export { API_BASE_URL };
export default apiClient;
