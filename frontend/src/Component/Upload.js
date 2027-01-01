import React, { useCallback, useEffect, useRef, useState } from "react";
import { Badge, Button, Form } from "react-bootstrap";
import { useNavigate } from "react-router-dom";
import toast from "react-hot-toast";

import Loader from "./Sub_component/Loader";
import ServerError from "./Sub_component/ServerError";
import Server from "./Server/Server";
import uploadBackground from "./images/NeonBlue_Digital_Terrain.png";

const server = new Server();

const SAMPLES = [
  { id: "iris", label: "Iris (Classification)" },
  { id: "wine", label: "Wine (Classification)" },
  { id: "diabetes", label: "Diabetes (Regression)" },
  // { id: "my_data", label: "Custom Mixed (my_data.csv)" },
];

function Upload({ onStatusChange }) {
  const navigate = useNavigate();
  const fileInputRef = useRef(null);

  const [isLoading, setIsLoading] = useState(true);
  const [serverOnline, setServerOnline] = useState(true);
  const [dragActive, setDragActive] = useState(false);

  const [filename, setFilename] = useState("");
  const [summary, setSummary] = useState(null);
  const [records, setRecords] = useState([]);
  const [searchTerm, setSearchTerm] = useState("");

  const loadExistingData = useCallback(async () => {
    setIsLoading(true);
    const online = await server.test();
    setServerOnline(online);
    if (!online) {
      setIsLoading(false);
      return;
    }

    try {
      const status = await server.getStatus();
      if (status.dataset_loaded) {
        const res = await server.data_extract(200);
        const rows = res.data || [];
        setRecords(rows);
        setFilename(status.filename || "dataset.csv");
        const eda = await server.getAnalysisSummary();
        const colsMap = {};
        const missingMap = {};
        eda.data.columns.forEach((c) => {
          colsMap[c.name] = c.dtype;
          missingMap[c.name] = c.missing;
        });
        setSummary({
          rows: status.rows,
          cols: status.cols,
          des: colsMap,
          missing: missingMap,
        });
      }
    } catch (err) {
      console.error("Failed to load existing dataset:", err);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadExistingData();
  }, [loadExistingData]);

  const handleFile = async (file) => {
    if (!file) return;
    setIsLoading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const uploadRes = await server.file_upload(formData);
      const dataRes = await server.data_extract(200);
      setFilename(uploadRes.data.filename || file.name);
      setSummary(uploadRes.data.summary);
      setRecords(dataRes.data || []);
      if (onStatusChange) await onStatusChange();
      toast.success(`Loaded ${file.name} (${uploadRes.data.summary.rows} rows)`);
    } catch (err) {
      toast.error(err.message || "Failed to upload CSV.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleSampleLoad = async (sampleId) => {
    setIsLoading(true);
    try {
      const res = await server.loadSample(sampleId);
      const dataRes = await server.data_extract(200);
      setFilename(res.data.filename);
      setSummary(res.data.summary);
      setRecords(dataRes.data || []);
      if (onStatusChange) await onStatusChange();
      toast.success(`Loaded sample dataset: ${res.data.filename}`);
    } catch (err) {
      toast.error(err.message || "Could not load sample dataset.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  if (isLoading) return <Loader message="Loading workspace..." />;
  if (!serverOnline) return <ServerError onRetry={loadExistingData} />;

  const columns = records.length > 0 ? Object.keys(records[0]) : [];
  const filteredRecords = searchTerm.trim()
    ? records.filter((row) =>
        Object.values(row).some((val) =>
          String(val ?? "").toLowerCase().includes(searchTerm.trim().toLowerCase())
        )
      )
    : records;

  return (
    <div className="workspace-grid">
      {/* Left Sidebar */}
      <div className="studio-card p-3 d-flex flex-column justify-content-between">
        <div>
          <h5 className="fw-bold mb-1">1. Data Upload</h5>
          <p className="text-muted small mb-3">Upload a CSV dataset or start with a sample.</p>

          <div
            className={`dropzone-box mb-3 ${dragActive ? "drag-active" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            role="button"
            tabIndex={0}
          >
            <input
              type="file"
              accept=".csv,text/csv"
              ref={fileInputRef}
              className="d-none"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <div className="fs-2 mb-1">📁</div>
            <div className="fw-semibold small">Click or drag &amp; drop CSV</div>
            <div className="text-muted" style={{ fontSize: "0.75rem" }}>
              Supports UTF-8 &amp; CP1252 CSV files
            </div>
          </div>

          <div className="mb-3">
            <div className="fw-semibold small text-muted mb-2">Quick Sample Datasets</div>
            <div className="d-grid gap-2">
              {SAMPLES.map((s) => (
                <Button
                  key={s.id}
                  variant="outline-secondary"
                  size="sm"
                  className="text-start"
                  onClick={() => handleSampleLoad(s.id)}
                >
                  {s.label}
                </Button>
              ))}
            </div>
          </div>

          {summary && (
            <div className="border-top pt-3 mt-2">
              <div className="fw-semibold small mb-2">Dataset Schema</div>
              <div className="small text-muted mb-2">
                File: <strong className="text-dark">{filename}</strong>
                <br />
                Shape: <strong>{summary.rows}</strong> rows × <strong>{summary.cols}</strong> cols
              </div>
              <div className="slim-scroll" style={{ maxHeight: "230px", overflowY: "auto" }}>
                {Object.entries(summary.des || {}).map(([col, dtype]) => (
                  <div
                    key={col}
                    className="d-flex justify-content-between align-items-center py-1 border-bottom small"
                  >
                    <span className="text-truncate me-2 fw-medium" title={col}>
                      {col}
                    </span>
                    <div className="d-flex gap-1 align-items-center">
                      {summary.missing?.[col] > 0 && (
                        <Badge bg="warning" text="dark">
                          {summary.missing[col]} null
                        </Badge>
                      )}
                      <Badge bg="light" text="dark" className="border">
                        {dtype}
                      </Badge>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <Button
          variant="primary"
          className="w-100 mt-3"
          disabled={!summary}
          onClick={() => navigate("/analysis")}
        >
          Proceed to Analysis →
        </Button>
      </div>

      {/* Right Panel: Data Preview */}
      <div className="studio-card p-3 d-flex flex-column">
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <div>
            <h5 className="fw-bold mb-0">Data Preview</h5>
            <small className="text-muted">
              {records.length > 0
                ? `Showing ${filteredRecords.length} of ${summary?.rows || records.length} total rows`
                : "No dataset loaded yet"}
            </small>
          </div>
          {records.length > 0 && (
            <Form.Control
              size="sm"
              type="search"
              placeholder="Filter rows..."
              style={{ maxWidth: 240 }}
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
            />
          )}
        </div>

        {records.length > 0 ? (
          <div className="table-scroll slim-scroll flex-grow-1">
            <table className="table table-sm table-hover table-bordered mb-0 align-middle">
              <thead>
                <tr>
                  <th className="text-muted">#</th>
                  {columns.map((col) => (
                    <th key={col}>{col}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filteredRecords.map((row, idx) => (
                  <tr key={idx}>
                    <td className="text-muted small">{idx + 1}</td>
                    {columns.map((col) => (
                      <td key={col} className="small">
                        {row[col] === null || row[col] === "" ? (
                          <span className="badge bg-warning-subtle text-warning-emphasis">null</span>
                        ) : (
                          String(row[col])
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div
            className="d-flex flex-column align-items-center justify-content-center flex-grow-1 py-5 rounded"
            style={{
              backgroundImage: `url(${uploadBackground})`,
              backgroundSize: "cover",
              backgroundPosition: "center",
              minHeight: "320px",
              opacity: 0.75,
              position: "relative",
            }}
          >
            <p
              className="mb-0 fw-bold text-white"
              style={{
                position: "absolute",
                top: "80%",
                left: "50%",
                transform: "translate(-50%, -50%)",
                textShadow: "0 2px 8px rgba(189, 200, 68, 0.85)",
                whiteSpace: "nowrap",
              }}
            >
              Upload a CSV file or select a sample dataset on the left to begin.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

export default Upload;
