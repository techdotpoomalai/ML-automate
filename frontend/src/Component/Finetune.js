import React, { useCallback, useEffect, useState } from "react";
import { Badge, Button, Card, Col, Row } from "react-bootstrap";
import { useNavigate } from "react-router-dom";
import toast from "react-hot-toast";

import Loader from "./Sub_component/Loader";
import ServerError from "./Sub_component/ServerError";
import PipelineEmptyState from "./Sub_component/PipelineEmptyState";
import AnimatedGauge from "./Sub_component/AnimatedGauge";
import Server from "./Server/Server";

const server = new Server();

function Finetune({ onStatusChange }) {
  const navigate = useNavigate();

  const [isLoading, setIsLoading] = useState(true);
  const [isTuning, setIsTuning] = useState(false);
  const [serverOnline, setServerOnline] = useState(true);

  const [info, setInfo] = useState(null);
  const [tuningData, setTuningData] = useState(null);
  const [selectedVariant, setSelectedVariant] = useState("original");

  const loadParams = useCallback(async () => {
    setIsLoading(true);
    const online = await server.test();
    setServerOnline(online);
    if (!online) {
      setIsLoading(false);
      return;
    }

    try {
      const res = await server.get_parameter();
      const d = res.data;
      setInfo(d);
      setSelectedVariant(d.selected_variant || "original");

      if (d.finetuned) {
        setTuningData({
          original: { score: d.result, params: d.param },
          random: { score: d.random_score, best_params: d.random_best_params },
          grid: { score: d.grid_score, best_params: d.grid_best_params },
        });
      }
    } catch {
      setInfo(null);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadParams();
  }, [loadParams]);

  const handleFinetune = async () => {
    setIsTuning(true);
    try {
      const res = await server.finetune_model();
      setTuningData(res.data);
      if (onStatusChange) await onStatusChange();
      toast.success("Hyperparameter tuning completed (RandomizedSearchCV & GridSearchCV)!");
    } catch (err) {
      toast.error(err.message || "Finetuning failed.");
    } finally {
      setIsTuning(false);
    }
  };

  const handleSelectVariant = async (variant) => {
    try {
      await server.selectModel(variant);
      setSelectedVariant(variant);
      if (onStatusChange) await onStatusChange();
      toast.success(`Selected '${variant}' model for prediction & export.`);
    } catch (err) {
      toast.error(err.message || "Failed to select model.");
    }
  };

  if (isLoading) return <Loader message="Loading hyperparameter tuner..." />;
  if (!serverOnline) return <ServerError onRetry={loadParams} />;
  if (!info) {
    return (
      <PipelineEmptyState
        title="No Trained Model Found"
        message="Train a baseline model first before tuning hyperparameters."
        actionLabel="Go to Model Training"
        actionPath="/model_train"
      />
    );
  }

  const variants = [
    {
      key: "original",
      title: "Baseline Model",
      subtitle: "Default parameters",
      score: info.result,
      cvScore: null,
      params: info.param,
      available: true,
      color: "#64748b",
    },
    {
      key: "random",
      title: "RandomizedSearchCV",
      subtitle: "Stochastic CV search",
      score: tuningData?.random?.score ?? null,
      cvScore: tuningData?.random?.cv_score ?? null,
      params: tuningData?.random?.best_params ?? null,
      available: Boolean(tuningData?.random),
      color: "#4f46e5",
    },
    {
      key: "grid",
      title: "GridSearchCV",
      subtitle: "Exhaustive CV search",
      score: tuningData?.grid?.score ?? null,
      cvScore: tuningData?.grid?.cv_score ?? null,
      params: tuningData?.grid?.best_params ?? null,
      available: Boolean(tuningData?.grid),
      color: "#10b981",
    },
  ];

  return (
    <div className="workspace-grid">
      {/* Left Sidebar: Current Parameters & Search Space */}
      <div className="studio-card p-3 d-flex flex-column justify-content-between">
        <div>
          <h5 className="fw-bold mb-1">5. Hyperparameter Tuning</h5>
          <p className="text-muted small mb-3">
            Model: <strong>{info.algorithem}</strong> ({info.problem})
          </p>

          <div className="d-grid mb-3">
            <Button variant="primary" onClick={handleFinetune} disabled={isTuning}>
              {isTuning ? "Running CV Search..." : tuningData ? "Re-run Tuning" : "Run Hyperparameter Tuning"}
            </Button>
          </div>

          <div className="mb-3">
            <div className="fw-semibold small text-uppercase text-muted mb-1" style={{ fontSize: "0.72rem" }}>
              Search Space
            </div>
            <div className="slim-scroll" style={{ maxHeight: "22vh", overflowY: "auto" }}>
              {Object.entries(info.search_space || {}).map(([k, vals]) => (
                <div key={k} className="small border-bottom py-1">
                  <div className="fw-semibold text-dark">{k}</div>
                  <div className="text-muted">{JSON.stringify(vals)}</div>
                </div>
              ))}
            </div>
          </div>

          <div>
            <div className="fw-semibold small text-uppercase text-muted mb-1" style={{ fontSize: "0.72rem" }}>
              Baseline Parameters
            </div>
            <div className="slim-scroll" style={{ maxHeight: "24vh", overflowY: "auto" }}>
              <table className="table table-sm table-bordered small mb-0">
                <tbody>
                  {Object.entries(info.param || {}).map(([k, v]) => (
                    <tr key={k}>
                      <th className="text-truncate" style={{ maxWidth: 130 }} title={k}>
                        {k}
                      </th>
                      <td>{v === null ? "None" : String(v)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <Button variant="success" className="w-100 mt-3" onClick={() => navigate("/prediction")}>
          Proceed to Prediction →
        </Button>
      </div>

      {/* Right Panel: Side-by-Side Comparison */}
      <div className="studio-card p-3">
        <div className="d-flex flex-wrap justify-content-between align-items-center mb-3 pb-2 border-bottom">
          <div>
            <h5 className="fw-bold mb-0">Baseline vs Tuned Models</h5>
            <small className="text-muted">
              Compare test scores from RandomizedSearchCV and GridSearchCV, then choose your production model.
            </small>
          </div>
          <Badge bg="success" className="py-2 px-3">
            Active: {selectedVariant.toUpperCase()}
          </Badge>
        </div>

        <Row className="g-3">
          {variants.map((v) => {
            const isSelected = selectedVariant === v.key;
            return (
              <Col key={v.key} lg={4}>
                <Card className={`h-100 ${isSelected ? "model-card-selected" : ""}`}>
                  <Card.Body className="d-flex flex-column align-items-center text-center">
                    <div className="d-flex align-items-center gap-2 mb-1">
                      <Card.Title className="fs-6 fw-bold mb-0">{v.title}</Card.Title>
                      {isSelected && <Badge bg="success">Selected</Badge>}
                    </div>
                    <small className="text-muted mb-3">{v.subtitle}</small>

                    {v.available && v.score !== null ? (
                      <>
                        <AnimatedGauge target={v.score} color={v.color} />
                        <div className="small fw-semibold mb-2">
                          Test Score: {v.score}%
                          {v.cvScore !== null && (
                            <span className="text-muted ms-2">(CV: {v.cvScore}%)</span>
                          )}
                        </div>

                        {v.params && (
                          <div
                            className="w-100 text-start border rounded p-2 bg-light slim-scroll mt-2"
                            style={{ maxHeight: 160, overflowY: "auto" }}
                          >
                            <div className="fw-semibold small text-muted mb-1">
                              {v.key === "original" ? "Parameters" : "Best Tuned Params"}
                            </div>
                            {Object.entries(v.params).map(([pk, pv]) => (
                              <div key={pk} className="small d-flex justify-content-between border-bottom py-1">
                                <span className="text-truncate me-2">{pk}</span>
                                <strong>{pv === null ? "None" : String(pv)}</strong>
                              </div>
                            ))}
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="text-muted my-auto py-5 small">
                        Click <strong>Run Hyperparameter Tuning</strong> to evaluate {v.title}.
                      </div>
                    )}
                  </Card.Body>
                  <Card.Footer className="bg-white border-top-0">
                    <Button
                      variant={isSelected ? "success" : "outline-primary"}
                      className="w-100"
                      disabled={!v.available}
                      onClick={() => handleSelectVariant(v.key)}
                    >
                      {isSelected ? "✓ Active Model" : "Select This Model"}
                    </Button>
                  </Card.Footer>
                </Card>
              </Col>
            );
          })}
        </Row>
      </div>
    </div>
  );
}

export default Finetune;
