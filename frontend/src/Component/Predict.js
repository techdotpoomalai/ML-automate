import React, { useCallback, useEffect, useRef, useState } from "react";
import { Badge, Button, Col, Form, ProgressBar, Row, Tab, Tabs } from "react-bootstrap";
import toast from "react-hot-toast";

import Loader from "./Sub_component/Loader";
import ServerError from "./Sub_component/ServerError";
import PipelineEmptyState from "./Sub_component/PipelineEmptyState";
import Server from "./Server/Server";

const server = new Server();

function Predict() {
  const batchInputRef = useRef(null);

  const [isLoading, setIsLoading] = useState(true);
  const [serverOnline, setServerOnline] = useState(true);

  const [schema, setSchema] = useState(null);
  const [formValues, setFormValues] = useState({});
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);

  const [batchResult, setBatchResult] = useState(null);
  const [isBatchRunning, setIsBatchRunning] = useState(false);

  const loadPredictionSchema = useCallback(async () => {
    setIsLoading(true);
    const online = await server.test();
    setServerOnline(online);
    if (!online) {
      setIsLoading(false);
      return;
    }

    try {
      const res = await server.get_predict_data();
      const data = res.data;
      setSchema(data);

      const defaults = {};
      (data.input_fields || []).forEach((field) => {
        defaults[field.name] = field.default_value ?? "";
      });
      setFormValues(defaults);
    } catch {
      setSchema(null);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadPredictionSchema();
  }, [loadPredictionSchema]);

  const handleFieldChange = (name, value) => {
    setFormValues((prev) => ({ ...prev, [name]: value }));
  };

  const handlePredictSingle = async (e) => {
    e.preventDefault();
    setIsPredicting(true);
    try {
      const payload = {};
      (schema.input_fields || []).forEach((f) => {
        const raw = formValues[f.name];
        payload[f.name] = f.input_type === "number" ? Number(raw) : raw;
      });
      const res = await server.predictSingle(payload);
      setPredictionResult(res.data);
      toast.success("Prediction generated!");
    } catch (err) {
      toast.error(err.message || "Prediction failed.");
    } finally {
      setIsPredicting(false);
    }
  };

  const handleBatchUpload = async (file) => {
    if (!file) return;
    setIsBatchRunning(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await server.predictBatch(formData);
      setBatchResult(res.data);
      toast.success(`Predicted ${res.data.rows} rows!`);
    } catch (err) {
      toast.error(err.message || "Batch prediction failed.");
    } finally {
      setIsBatchRunning(false);
    }
  };

  const handleDownloadBatchCsv = () => {
    if (!batchResult?.csv) return;
    const blob = new Blob([batchResult.csv], { type: "text/csv;charset=utf-8;" });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", "predictions.csv");
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.URL.revokeObjectURL(url);
  };

  const handleDownloadModel = async () => {
    try {
      const res = await server.download_model();
      const blob = new Blob([res.data], { type: "application/octet-stream" });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.setAttribute("download", `${schema?.model_info?.algorithm || "trained"}_model.pkl`);
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch {
      toast.error("Failed to download model.");
    }
  };

  if (isLoading) return <Loader message="Preparing prediction studio..." />;
  if (!serverOnline) return <ServerError onRetry={loadPredictionSchema} />;
  if (!schema) {
    return (
      <PipelineEmptyState
        title="No Model Ready for Prediction"
        message="Train a model (and optionally finetune it) before running predictions."
        actionLabel="Go to Model Training"
        actionPath="/model_train"
      />
    );
  }

  const { model_info, used_columns, unused_columns, input_fields } = schema;

  return (
    <div className="workspace-grid">
      {/* Left Sidebar: Active Model Summary & Columns */}
      <div className="studio-card p-3 d-flex flex-column justify-content-between">
        <div>
          <h5 className="fw-bold mb-1">6. Model Prediction</h5>
          <p className="text-muted small mb-3">Run live single-row or batch CSV inference.</p>

          <div className="border rounded p-2 bg-light small mb-3">
            <div className="d-flex justify-content-between py-1 border-bottom">
              <span className="text-muted">Problem</span>
              <strong>{model_info.problem}</strong>
            </div>
            <div className="d-flex justify-content-between py-1 border-bottom">
              <span className="text-muted">Algorithm</span>
              <strong>{model_info.algorithm}</strong>
            </div>
            <div className="d-flex justify-content-between py-1 border-bottom">
              <span className="text-muted">Variant</span>
              <Badge bg="success">{model_info.variant}</Badge>
            </div>
            <div className="d-flex justify-content-between py-1 border-bottom">
              <span className="text-muted">Target</span>
              <strong>{model_info.target}</strong>
            </div>
            <div className="d-flex justify-content-between py-1">
              <span className="text-muted">Score</span>
              <strong>{model_info.score}%</strong>
            </div>
          </div>

          <div className="mb-3">
            <div className="fw-semibold small mb-1">Used Input Features ({used_columns.length})</div>
            <div className="d-flex flex-wrap gap-1">
              {used_columns.map((c) => (
                <Badge key={c} bg="primary-subtle" text="primary-emphasis">
                  {c}
                </Badge>
              ))}
            </div>
          </div>

          <div>
            <div className="fw-semibold small mb-1">Dropped Columns ({unused_columns.length})</div>
            {unused_columns.length > 0 ? (
              <div className="d-flex flex-wrap gap-1">
                {unused_columns.map((c) => (
                  <Badge key={c} bg="secondary">
                    {c}
                  </Badge>
                ))}
              </div>
            ) : (
              <small className="text-muted">None</small>
            )}
          </div>
        </div>

        <Button variant="outline-success" className="w-100 mt-3" onClick={handleDownloadModel}>
          Download Active .pkl Model
        </Button>
      </div>

      {/* Right Panel: Single & Batch Inference */}
      <div className="studio-card p-3">
        <Tabs defaultActiveKey="single" className="mb-3">
          <Tab eventKey="single" title="Single Prediction">
            <Form onSubmit={handlePredictSingle}>
              <Row className="g-3">
                {input_fields.map((field) => (
                  <Col key={field.name} md={6} lg={4}>
                    <Form.Group>
                      <Form.Label className="small fw-semibold mb-1">
                        {field.name}{" "}
                        <span className="text-muted fw-normal">({field.dtype})</span>
                      </Form.Label>
                      {field.input_type === "select" ? (
                        <Form.Select
                          size="sm"
                          value={formValues[field.name] ?? ""}
                          onChange={(e) => handleFieldChange(field.name, e.target.value)}
                        >
                          {field.options.map((opt) => (
                            <option key={opt} value={opt}>
                              {opt}
                            </option>
                          ))}
                        </Form.Select>
                      ) : (
                        <Form.Control
                          size="sm"
                          type={field.input_type === "number" ? "number" : "text"}
                          step="any"
                          required
                          value={formValues[field.name] ?? ""}
                          onChange={(e) => handleFieldChange(field.name, e.target.value)}
                        />
                      )}
                      {field.input_type === "number" && field.min !== null && (
                        <Form.Text className="text-muted" style={{ fontSize: "0.72rem" }}>
                          Range in training data: {field.min} – {field.max}
                        </Form.Text>
                      )}
                    </Form.Group>
                  </Col>
                ))}
              </Row>

              <div className="mt-4 d-flex gap-2">
                <Button type="submit" variant="primary" disabled={isPredicting}>
                  {isPredicting ? "Predicting..." : `Predict ${model_info.target}`}
                </Button>
              </div>
            </Form>

            {predictionResult && (
              <div className="mt-4 p-4 rounded border bg-light">
                <div className="small text-uppercase fw-semibold text-muted mb-1">
                  Predicted {predictionResult.target}
                </div>
                <div className="display-6 fw-bold text-primary mb-2">
                  {String(predictionResult.prediction)}
                </div>
                <small className="text-muted">
                  Generated by <strong>{predictionResult.algorithm}</strong> ({predictionResult.model_variant})
                </small>

                {predictionResult.probabilities && (
                  <div className="mt-3 pt-3 border-top">
                    <div className="small fw-semibold mb-2">Class Probabilities</div>
                    <div className="d-flex flex-column gap-2">
                      {predictionResult.probabilities.map((p) => (
                        <div key={p.label}>
                          <div className="d-flex justify-content-between small mb-1">
                            <span>{p.label}</span>
                            <strong>{p.probability}%</strong>
                          </div>
                          <ProgressBar now={p.probability} style={{ height: 8 }} />
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </Tab>

          <Tab eventKey="batch" title="Batch CSV Prediction">
            <div className="p-3 border rounded bg-light mb-3 d-flex flex-wrap justify-content-between align-items-center gap-2">
              <div>
                <div className="fw-semibold small">Upload CSV for Batch Inference</div>
                <small className="text-muted">
                  Include columns: {used_columns.join(", ")}
                </small>
              </div>
              <div className="d-flex gap-2">
                <input
                  type="file"
                  accept=".csv,text/csv"
                  ref={batchInputRef}
                  className="d-none"
                  onChange={(e) => handleBatchUpload(e.target.files?.[0])}
                />
                <Button
                  variant="primary"
                  size="sm"
                  disabled={isBatchRunning}
                  onClick={() => batchInputRef.current?.click()}
                >
                  {isBatchRunning ? "Predicting..." : "Upload CSV"}
                </Button>
                {batchResult && (
                  <Button variant="success" size="sm" onClick={handleDownloadBatchCsv}>
                    Download predictions.csv
                  </Button>
                )}
              </div>
            </div>

            {batchResult && batchResult.records.length > 0 && (
              <div className="table-scroll slim-scroll">
                <table className="table table-sm table-bordered table-hover mb-0">
                  <thead>
                    <tr>
                      <th>#</th>
                      {Object.keys(batchResult.records[0]).map((col) => (
                        <th
                          key={col}
                          className={col === batchResult.prediction_column ? "table-success" : ""}
                        >
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {batchResult.records.map((row, idx) => (
                      <tr key={idx}>
                        <td className="text-muted small">{idx + 1}</td>
                        {Object.entries(row).map(([col, val]) => (
                          <td
                            key={col}
                            className={`small ${
                              col === batchResult.prediction_column ? "fw-bold text-success" : ""
                            }`}
                          >
                            {String(val ?? "")}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Tab>
        </Tabs>
      </div>
    </div>
  );
}

export default Predict;
