import { useCallback, useEffect, useState } from "react";
import { fetchHealth, fetchModelInfo, loadModelCheckpoint } from "../services/apiClient";
import type { HealthResponse, ModelInfoResponse } from "../types/api";

export function useModelStatus() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [backendConnected, setBackendConnected] = useState<boolean>(false);
  const [isLoadingCheckpoint, setIsLoadingCheckpoint] = useState<boolean>(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [h, info] = await Promise.all([fetchHealth(), fetchModelInfo()]);
      setHealth(h);
      setModelInfo(info);
      setBackendConnected(h.backend_running);
      setStatusError(null);
    } catch (err) {
      setBackendConnected(false);
      setHealth(null);
      setStatusError(err instanceof Error ? err.message : "Backend unreachable");
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, 10000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const switchCheckpoint = useCallback(async (checkpointPath: string) => {
    setIsLoadingCheckpoint(true);
    setStatusError(null);
    try {
      const updated = await loadModelCheckpoint(checkpointPath);
      setModelInfo(updated);
      const h = await fetchHealth();
      setHealth(h);
      setBackendConnected(true);
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Failed to load checkpoint");
      throw err;
    } finally {
      setIsLoadingCheckpoint(false);
    }
  }, []);

  return {
    health,
    modelInfo,
    backendConnected,
    isLoadingCheckpoint,
    statusError,
    refresh,
    switchCheckpoint,
  };
}
