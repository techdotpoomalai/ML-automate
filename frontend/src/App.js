import React, { useCallback, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Toaster } from "react-hot-toast";
import "bootstrap/dist/css/bootstrap.min.css";
import "./App.css";

import StudioNavbar from "./Component/Navbar";
import Upload from "./Component/Upload";
import Analysis from "./Component/Analysis";
import Preprocess from "./Component/Preprocess";
import Train from "./Component/Train";
import Finetune from "./Component/Finetune";
import Predict from "./Component/Predict";
import Server from "./Component/Server/Server";

const server = new Server();

function App() {
  const [status, setStatus] = useState(null);

  const refreshStatus = useCallback(async () => {
    try {
      const data = await server.getStatus();
      setStatus(data);
    } catch {
      setStatus(null);
    }
  }, []);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  return (
    <BrowserRouter>
      <div className="app-shell">
        <StudioNavbar status={status} onRefreshStatus={refreshStatus} />
        <main className="flex-grow-1 d-flex flex-column">
          <Routes>
            <Route path="/" element={<Navigate to="/upload" replace />} />
            <Route path="/upload" element={<Upload onStatusChange={refreshStatus} />} />
            <Route path="/analysis" element={<Analysis onStatusChange={refreshStatus} />} />
            <Route path="/preprocess" element={<Preprocess onStatusChange={refreshStatus} />} />
            <Route path="/model_train" element={<Train onStatusChange={refreshStatus} />} />
            <Route path="/fine_tune" element={<Finetune onStatusChange={refreshStatus} />} />
            <Route path="/prediction" element={<Predict onStatusChange={refreshStatus} />} />
          </Routes>
        </main>
        <Toaster position="top-right" />
      </div>
    </BrowserRouter>
  );
}

export default App;
