import React, { useCallback, useEffect, useState } from "react";
import { Badge, Button, Col, Form, Row } from "react-bootstrap";
import { BarChart } from "@mui/x-charts/BarChart";
import { LineChart } from "@mui/x-charts/LineChart";
import { useNavigate } from "react-router-dom";
import toast from "react-hot-toast";

import Loader from "./Sub_component/Loader";
import ServerError from "./Sub_component/ServerError";
import PipelineEmptyState from "./Sub_component/PipelineEmptyState";
import AnimatedGauge from "./Sub_component/AnimatedGauge";
import Server from "./Server/Server";

const server = new Server();

const ALGORITHMS = {
  Regression: [
    { id: "linear", label: "Linear Regression" },
    { id: "polynomial", label: "Polynomial Regression (deg=2)" },
    { id: "ridge", label: "Ridge Regression (L2)" },
    { id: "lasso", label: "Lasso Regression (L1)" },
    { id: "decisiontree", label: "Decision Tree Regressor" },
    { id: "randomforest", label: "Random Forest Regressor" },
    { id: "gradientboosting", label: "Gradient Boosting Regressor" },
    { id: "svr", label: "Support Vector Regressor (SVR)" },
  ],
  Classification: [
    { id: "logistic", label: "Logistic Regression" },
    { id: "knn", label: "K-Nearest Neighbors (KNN)" },
    { id: "svc", label: "Support Vector Classifier (SVC)" },
    { id: "decisiontree", label: "Decision Tree Classifier" },
    { id: "randomforest", label: "Random Forest Classifier" },
    { id: "gradientboosting", label: "Gradient Boosting Classifier" },
    { id: "naivebayes", label: "Gaussian Naive Bayes" },
  ],
};

function Train({ onStatusChange }) {
  const navigate = useNavigate();

  const [isLoading, setIsLoading] = useState(true);
  const [isTraining, setIsTraining] = useState(false);
  const [serverOnline, setServerOnline] = useState(true);

  const [columns, setColumns] = useState([]);
  const [problem, setProblem] = useState("Classification");
  const [algorithm, setAlgorithm] = useState("randomforest");
  const [target, setTarget] = useState("");
  const [splitValue, setSplitValue] = useState(80);
  const [metrics, setMetrics] = useState(null);

  const loadColumns = useCallback(async () => {
    setIsLoading(true);
    const online = await server.test();
    setServerOnline(online);
    if (!online) {
      setIsLoading(false);
      return;
    }

    try {
      const [colRes, statusRes] = await Promise.all([server.fetch_column(), server.getStatus()]);
      const cols = colRes.data || [];
      setColumns(cols);
      if (cols.length > 0) {
        setTarget(statusRes.target_column || cols[cols.length - 1]);
      }
      if (statusRes.problem) setProblem(statusRes.problem);
      if (statusRes.algorithm) setAlgorithm(statusRes.algorithm);

      if (statusRes.model_trained) {
        try {
          const paramRes = await server.get_parameter();
          if (paramRes.data?.baseline_metrics) {
            setMetrics({
              ...paramRes.data.baseline_metrics,
              status: "positive",
              problem: paramRes.data.problem,
              algorithm: paramRes.data.algorithem,
              target: paramRes.data.target,
            });
          }
        } catch {
          // ignore if not trained yet
        }
      }
    } catch (err) {
      console.error("Error loading training page:", err);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadColumns();
  }, [loadColumns]);

  const handleProblemChange = (nextProb) => {
    setProblem(nextProb);
    setAlgorithm(ALGORITHMS[nextProb][0].id);
  };

  const handleBuildModel = async () => {
    if (!target) {
      toast.error("Please select a target column.");
      return;
    }
    setIsTraining(true);
    try {
      const res = await server.model_build(problem, algorithm, splitValue, target);
      if (res.data?.status === "positive") {
        setMetrics(res.data);
        if (onStatusChange) await onStatusChange();
        toast.success("Model trained and evaluated!");
      } else {
        toast.error(res.data?.error || "Failed to build model.");
      }
    } catch (err) {
      toast.error(err.message || "Error during model training.");
    } finally {
      setIsTraining(false);
    }
  };

  const handleDownloadModel = async () => {
    try {
      const res = await server.download_model();
      const blob = new Blob([res.data], { type: "application/octet-stream" });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.setAttribute("download", `${algorithm}_model.pkl`);
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
      toast.success("Downloaded trained model (.pkl)");
    } catch {
      toast.error("Train a model before downloading.");
    }
  };

  if (isLoading) return <Loader message="Loading model training studio..." />;
  if (!serverOnline) return <ServerError onRetry={loadColumns} />;
  if (columns.length === 0) {
    return (
      <PipelineEmptyState
        title="No Dataset Loaded"
        message="Upload and preprocess a dataset before training a machine learning model."
        actionLabel="Go to Upload"
        actionPath="/upload"
      />
    );
  }

  return (
    <div className="workspace-grid">
      {/* Left Sidebar: Training Configuration */}
      <div className="studio-card p-3 d-flex flex-column justify-content-between">
        <div>
          <h5 className="fw-bold mb-1">4. Model Training</h5>
          <p className="text-muted small mb-3">Configure problem type, algorithm, target, and split.</p>

          <div className="mb-3">
            <Form.Label className="small fw-semibold">Problem Type</Form.Label>
            <div className="btn-group w-100">
              {["Classification", "Regression"].map((prob) => (
                <Button
                  key={prob}
                  size="sm"
                  variant={problem === prob ? "primary" : "outline-secondary"}
                  onClick={() => handleProblemChange(prob)}
                >
                  {prob}
                </Button>
              ))}
            </div>
          </div>

          <div className="mb-3">
            <Form.Label className="small fw-semibold">Algorithm</Form.Label>
            <Form.Select size="sm" value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>
              {ALGORITHMS[problem].map((algo) => (
                <option key={algo.id} value={algo.id}>
                  {algo.label}
                </option>
              ))}
            </Form.Select>
          </div>

          <div className="mb-3">
            <Form.Label className="small fw-semibold">Target Column (y)</Form.Label>
            <Form.Select size="sm" value={target} onChange={(e) => setTarget(e.target.value)}>
              {columns.map((col) => (
                <option key={col} value={col}>
                  {col}
                </option>
              ))}
            </Form.Select>
          </div>

          <div className="mb-3">
            <Form.Label className="small fw-semibold d-flex justify-content-between">
              <span>Train / Test Split</span>
              <Badge bg="light" text="dark" className="border">
                {splitValue}% Train / {100 - splitValue}% Test
              </Badge>
            </Form.Label>
            <Form.Range min={50} max={90} step={5} value={splitValue} onChange={(e) => setSplitValue(Number(e.target.value))} />
          </div>

          <div className="d-grid gap-2">
            <Button variant="primary" onClick={handleBuildModel} disabled={isTraining}>
              {isTraining ? "Training Model..." : "Build & Evaluate Model"}
            </Button>
            {metrics && (
              <Button variant="outline-success" size="sm" onClick={handleDownloadModel}>
                Download .pkl Model
              </Button>
            )}
          </div>
        </div>

        <Button
          variant="success"
          className="w-100 mt-3"
          disabled={!metrics}
          onClick={() => navigate("/fine_tune")}
        >
          Proceed to Finetune →
        </Button>
      </div>

      {/* Right Panel: Metrics & Visualizations */}
      <div className="studio-card p-3 d-flex flex-column">
        {!metrics ? (
          <div className="d-flex flex-column align-items-center justify-content-center flex-grow-1 text-center py-5">
            <div className="fs-1 mb-2">🤖</div>
            <h5 className="fw-bold">Ready to Train</h5>
            <p className="text-muted mb-3" style={{ maxWidth: 420 }}>
              Target: <strong>{target}</strong> · Features: <strong>{Math.max(0, columns.length - 1)}</strong> · Algorithm:{" "}
              <strong>{algorithm}</strong> ({problem})
            </p>
            <Button variant="primary" onClick={handleBuildModel} disabled={isTraining}>
              {isTraining ? "Training..." : "Train Model Now"}
            </Button>
          </div>
        ) : (
          <div>
            <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 pb-3 mb-3 border-bottom">
              <div>
                <h5 className="fw-bold mb-0">Model Performance Dashboard</h5>
                <small className="text-muted">
                  {metrics.problem} · <strong>{metrics.algorithm}</strong> · Target: <strong>{metrics.target}</strong>
                  {metrics.train_rows ? ` · Train: ${metrics.train_rows} / Test: ${metrics.test_rows}` : ""}
                </small>
              </div>
              <Badge bg="primary" className="fs-6 px-3 py-2">
                Score: {metrics.primary_score}%
              </Badge>
            </div>

            {metrics.problem === "Classification" ? (
              <div className="d-flex flex-column gap-4">
                <Row className="g-3 text-center">
                  {[
                    { label: "Accuracy", val: metrics.accuracy, color: "#4f46e5" },
                    { label: "Precision", val: metrics.precision, color: "#0ea5e9" },
                    { label: "Recall", val: metrics.recall, color: "#10b981" },
                    { label: "F1 Score", val: metrics.f1Score, color: "#f59e0b" },
                  ].map((m) => (
                    <Col key={m.label} xs={6} md={3} className="d-flex flex-column align-items-center">
                      <AnimatedGauge target={m.val} color={m.color} />
                      <div className="fw-semibold small text-muted">{m.label}</div>
                    </Col>
                  ))}
                </Row>

                <Row className="g-3">
                  {metrics.confusion_matrix && (
                    <Col lg={6}>
                      <div className="border rounded p-3 h-100">
                        <h6 className="fw-bold mb-2">Confusion Matrix</h6>
                        <div className="table-responsive">
                          <table className="table table-sm table-bordered text-center mb-0">
                            <thead>
                              <tr>
                                <th>Actual \ Pred</th>
                                {metrics.confusion_matrix.labels.map((lbl) => (
                                  <th key={lbl}>{lbl}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {metrics.confusion_matrix.matrix.map((row, i) => (
                                <tr key={i}>
                                  <th>{metrics.confusion_matrix.labels[i]}</th>
                                  {row.map((cell, j) => (
                                    <td
                                      key={j}
                                      className={i === j ? "bg-success-subtle fw-bold" : ""}
                                    >
                                      {cell}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </Col>
                  )}

                  {metrics.feature_importance?.length > 0 && (
                    <Col lg={6}>
                      <div className="border rounded p-3 h-100">
                        <h6 className="fw-bold mb-2">Top Feature Importance</h6>
                        <BarChart
                          series={[{ data: metrics.feature_importance.map((f) => f.importance), label: "Importance", color: "#4f46e5" }]}
                          xAxis={[{ data: metrics.feature_importance.map((f) => f.feature), scaleType: "band" }]}
                          height={240}
                        />
                      </div>
                    </Col>
                  )}
                </Row>
              </div>
            ) : (
              <div className="d-flex flex-column gap-4">
                <Row className="g-3 align-items-center">
                  <Col md={4} className="d-flex flex-column align-items-center">
                    <AnimatedGauge target={metrics.R2pct} color="#4f46e5" />
                    <div className="fw-semibold small text-muted">R² Score ({metrics.R2score})</div>
                  </Col>
                  <Col md={8}>
                    <Row className="g-2">
                      {[
                        { label: "R² (Raw)", val: metrics.R2score },
                        { label: "MSE", val: metrics.MSE },
                        { label: "RMSE", val: metrics.RMSE },
                        { label: "MAE", val: metrics.MAE },
                      ].map((k) => (
                        <Col key={k.label} xs={6}>
                          <div className="kpi-card">
                            <div className="kpi-label">{k.label}</div>
                            <div className="kpi-value">{k.val}</div>
                          </div>
                        </Col>
                      ))}
                    </Row>
                  </Col>
                </Row>

                <Row className="g-3">
                  {metrics.actual_vs_pred?.length > 0 && (
                    <Col lg={6}>
                      <div className="border rounded p-3">
                        <h6 className="fw-bold mb-2">Actual vs Predicted (Test Sample)</h6>
                        <LineChart
                          xAxis={[{ data: metrics.actual_vs_pred.map((p) => p.index), label: "Sample #" }]}
                          series={[
                            { data: metrics.actual_vs_pred.map((p) => p.actual), label: "Actual", color: "#0ea5e9" },
                            { data: metrics.actual_vs_pred.map((p) => p.predicted), label: "Predicted", color: "#4f46e5" },
                          ]}
                          height={240}
                        />
                      </div>
                    </Col>
                  )}

                  <Col lg={6}>
                    <div className="border rounded p-3">
                      <h6 className="fw-bold mb-2">Error Metrics Comparison</h6>
                      <BarChart
                        series={[{ data: [metrics.MSE, metrics.RMSE, metrics.MAE], label: "Error", color: "#f59e0b" }]}
                        xAxis={[{ data: ["MSE", "RMSE", "MAE"], scaleType: "band" }]}
                        height={240}
                      />
                    </div>
                  </Col>
                </Row>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default Train;
