import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import MainLayout from "./components/MainLayout";
import Dashboard from "./pages/Dashboard";
import Faq from "./pages/Faq";
import Models from "./pages/Models";
import Predict from "./pages/Predict";
import { extractApiError, getHealth, getModelInfo } from "./services/api";

export default function App() {
  const [healthStatus, setHealthStatus] = useState("checking");
  const [modelInfo, setModelInfo] = useState(null);
  const [modelInfoLoading, setModelInfoLoading] = useState(true);
  const [modelInfoError, setModelInfoError] = useState("");
  const [sessionPredictions, setSessionPredictions] = useState([]);

  const checkBackend = useCallback(async () => {
    setHealthStatus("checking");
    setModelInfoLoading(true);
    setModelInfoError("");

    try {
      const health = await getHealth();
      setHealthStatus(health?.status === "healthy" ? "connected" : "disconnected");
    } catch {
      setHealthStatus("disconnected");
    }

    try {
      const info = await getModelInfo();
      setModelInfo(info);
    } catch (err) {
      setModelInfo(null);
      setModelInfoError(extractApiError(err));
    } finally {
      setModelInfoLoading(false);
    }
  }, []);

  useEffect(() => {
    checkBackend();
  }, [checkBackend]);

  const handlePredictionSuccess = (prediction) => {
    setSessionPredictions((prev) => [
      { ...prediction, timestamp: new Date().toLocaleTimeString() },
      ...prev,
    ]);
  };

  return (
    <BrowserRouter>
      <MainLayout healthStatus={healthStatus} onRefreshHealth={checkBackend}>
        <Routes>
          <Route
            path="/"
            element={
              <Dashboard
                modelInfo={modelInfo}
                modelInfoError={modelInfoError}
                healthStatus={healthStatus}
                sessionPredictions={sessionPredictions}
              />
            }
          />
          <Route
            path="/predict"
            element={<Predict onPredictionSuccess={handlePredictionSuccess} />}
          />
          <Route
            path="/models"
            element={
              <Models
                modelInfo={modelInfo}
                modelInfoLoading={modelInfoLoading}
                modelInfoError={modelInfoError}
                onReload={checkBackend}
              />
            }
          />
          <Route path="/faq" element={<Faq />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </MainLayout>
    </BrowserRouter>
  );
}
