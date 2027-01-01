import React, { useCallback, useEffect, useState } from "react";
import { Badge, Button, Col, Row } from "react-bootstrap";
import { BarChart } from "@mui/x-charts/BarChart";
import { useNavigate } from "react-router-dom";

import Loader from "./Sub_component/Loader";
import ServerError from "./Sub_component/ServerError";
import PipelineEmptyState from "./Sub_component/PipelineEmptyState";
import Server from "./Server/Server";

const server = new Server();

function corrColor(val) {
  const abs = Math.min(1, Math.abs(val));
  if (val >= 0) {
    return `rgba(79, 70, 229, ${(0.08 + abs * 0.55).toFixed(2)})`;
  }
  return `rgba(239, 68, 68, ${(0.08 + abs * 0.55).toFixed(2)})`;
}

function Analysis() {
  const navigate = useNavigate();
  const [isLoading, setIsLoading] = useState(true);
  const [serverOnline, setServerOnline] = useState(true);
  const [summary, setSummary] = useState(null);
  const [selectedCol, setSelectedCol] = useState(null);

  const loadAnalysis = useCallback(async () => {
    setIsLoading(true);
    const online = await server.test();
    setServerOnline(online);
    if (!online) {
      setIsLoading(false);
      return;
    }

    try {
      const res = await server.getAnalysisSummary();
      setSummary(res.data);
      if (res.data?.columns?.length > 0) {
        setSelectedCol(res.data.columns[0].name);
      }
    } catch {
      setSummary(null);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalysis();
  }, [loadAnalysis]);

  if (isLoading) return <Loader message="Computing exploratory data analysis..." />;
  if (!serverOnline) return <ServerError onRetry={loadAnalysis} />;
  if (!summary) {
    return (
      <PipelineEmptyState
        title="No Dataset Loaded"
        message="Upload a CSV or load a sample dataset before running Exploratory Data Analysis."
        actionLabel="Go to Upload"
        actionPath="/upload"
      />
    );
  }

  const { overview, columns, correlation } = summary;
  const activeProfile = columns.find((c) => c.name === selectedCol) || columns[0];

  const chartLabels =
    activeProfile?.kind === "numeric"
      ? activeProfile.histogram?.bins || []
      : (activeProfile?.top_values || []).map((v) => v.label);

  const chartCounts =
    activeProfile?.kind === "numeric"
      ? activeProfile.histogram?.counts || []
      : (activeProfile?.top_values || []).map((v) => v.count);

  return (
    <div className="workspace-grid">
      {/* Left Sidebar: Column Inspector Selector */}
      <div className="studio-card p-3 d-flex flex-column justify-content-between">
        <div>
          <h5 className="fw-bold mb-1">2. Data Analysis</h5>
          <p className="text-muted small mb-3">Click any column to inspect its distribution &amp; statistics.</p>

          <div className="slim-scroll" style={{ maxHeight: "62vh", overflowY: "auto" }}>
            {columns.map((col) => {
              const active = col.name === activeProfile?.name;
              return (
                <div
                  key={col.name}
                  onClick={() => setSelectedCol(col.name)}
                  role="button"
                  className={`p-2 rounded mb-1 border d-flex justify-content-between align-items-center ${
                    active ? "border-primary bg-primary-subtle" : "bg-light"
                  }`}
                >
                  <div className="text-truncate me-2">
                    <div className="fw-semibold small text-truncate">{col.name}</div>
                    <div className="text-muted" style={{ fontSize: "0.72rem" }}>
                      {col.kind} · {col.unique_count} unique
                    </div>
                  </div>
                  {col.missing > 0 ? (
                    <Badge bg="warning" text="dark">
                      {col.missing} null
                    </Badge>
                  ) : (
                    <Badge bg="success-subtle" text="success">
                      clean
                    </Badge>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <Button variant="primary" className="w-100 mt-3" onClick={() => navigate("/preprocess")}>
          Proceed to Preprocess →
        </Button>
      </div>

      {/* Right Panel: EDA Dashboard */}
      <div className="d-flex flex-column gap-3">
        {/* Overview KPI Row */}
        <Row className="g-2">
          {[
            { label: "Rows", value: overview.rows },
            { label: "Columns", value: overview.cols },
            { label: "Missing Cells", value: overview.total_missing },
            { label: "Duplicate Rows", value: overview.duplicates },
            { label: "Numeric / Cat", value: `${overview.numeric_count} / ${overview.categorical_count}` },
            { label: "Memory", value: `${overview.memory_kb} KB` },
          ].map((kpi) => (
            <Col key={kpi.label} xs={6} md={4} lg={2}>
              <div className="kpi-card">
                <div className="kpi-label">{kpi.label}</div>
                <div className="kpi-value">{kpi.value}</div>
              </div>
            </Col>
          ))}
        </Row>

        {/* Active Column Profile + Distribution Chart */}
        {activeProfile && (
          <div className="studio-card p-3">
            <div className="d-flex flex-wrap justify-content-between align-items-center mb-3">
              <div>
                <h5 className="fw-bold mb-0">
                  Column: <span className="text-primary">{activeProfile.name}</span>
                </h5>
                <small className="text-muted">
                  Type: {activeProfile.dtype} ({activeProfile.kind}) · Non-null: {activeProfile.non_null} · Missing:{" "}
                  {activeProfile.missing} ({activeProfile.missing_pct}%) · Unique: {activeProfile.unique_count}
                </small>
              </div>
            </div>

            <Row className="g-3 align-items-center">
              <Col lg={5}>
                {activeProfile.kind === "numeric" ? (
                  <table className="table table-sm table-bordered mb-0 small">
                    <tbody>
                      <tr><th>Mean</th><td>{activeProfile.mean}</td><th>Std Dev</th><td>{activeProfile.std}</td></tr>
                      <tr><th>Min</th><td>{activeProfile.min}</td><th>Max</th><td>{activeProfile.max}</td></tr>
                      <tr><th>25%</th><td>{activeProfile.q25}</td><th>75%</th><td>{activeProfile.q75}</td></tr>
                      <tr><th>Median</th><td>{activeProfile.median}</td><th>Skew</th><td>{activeProfile.skew}</td></tr>
                    </tbody>
                  </table>
                ) : (
                  <table className="table table-sm table-bordered mb-0 small">
                    <thead>
                      <tr>
                        <th>Top Category</th>
                        <th>Count</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(activeProfile.top_values || []).map((item) => (
                        <tr key={item.label}>
                          <td>{item.label}</td>
                          <td>{item.count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </Col>

              <Col lg={7}>
                {chartLabels.length > 0 ? (
                  <div style={{ width: "100%", height: 260 }}>
                    <BarChart
                      series={[{ data: chartCounts, label: "Count", color: "#4f46e5" }]}
                      xAxis={[{ data: chartLabels, scaleType: "band" }]}
                      height={250}
                    />
                  </div>
                ) : (
                  <div className="text-muted text-center py-5">No distribution data available.</div>
                )}
              </Col>
            </Row>
          </div>
        )}

        {/* Correlation Matrix */}
        {correlation?.columns?.length >= 2 && (
          <div className="studio-card p-3">
            <h6 className="fw-bold mb-2">Numeric Feature Correlation Matrix (Pearson)</h6>
            <div className="table-responsive slim-scroll">
              <table className="table table-sm table-bordered mb-0 align-middle">
                <thead>
                  <tr>
                    <th>Feature</th>
                    {correlation.columns.map((c) => (
                      <th key={c} className="small text-center">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {correlation.columns.map((rowCol, i) => (
                    <tr key={rowCol}>
                      <th className="small">{rowCol}</th>
                      {correlation.matrix[i].map((val, j) => (
                        <td
                          key={`${i}-${j}`}
                          className="corr-cell"
                          style={{ backgroundColor: corrColor(val) }}
                        >
                          {val.toFixed(2)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default Analysis;
