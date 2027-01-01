import React, { useCallback, useEffect, useState } from "react";
import { Badge, Button, Modal } from "react-bootstrap";
import { useNavigate } from "react-router-dom";
import toast from "react-hot-toast";

import Loader from "./Sub_component/Loader";
import ServerError from "./Sub_component/ServerError";
import PipelineEmptyState from "./Sub_component/PipelineEmptyState";
import Server from "./Server/Server";

const server = new Server();

const OPERATION_GROUPS = [
  {
    title: "Clean Missing & Duplicates",
    ops: [
      { id: "fillna_mean", label: "Fill Nulls (Mean / Mode)" },
      { id: "fillna_median", label: "Fill Nulls (Median / Mode)" },
      { id: "fillna_mode", label: "Fill Nulls (Mode)" },
      { id: "dropna", label: "Drop Null Rows" },
      { id: "drop_duplicates", label: "Drop Duplicate Rows (all cols)" },
    ],
  },
  {
    title: "Encode & Scale",
    ops: [
      { id: "labelencode", label: "Label Encode" },
      { id: "onehotencode", label: "One-Hot Encode" },
      { id: "standard_scale", label: "Standard Scale (Z-score)" },
      { id: "minmax_scale", label: "Min-Max Scale (0–1)" },
    ],
  },
  {
    title: "Convert & Reduce",
    ops: [
      { id: "to_numeric", label: "Convert to Numeric" },
      { id: "to_string", label: "Convert to String" },
      { id: "reduction", label: "Drop Selected Columns" },
    ],
  },
];

function Preprocess({ onStatusChange }) {
  const navigate = useNavigate();

  const [isLoading, setIsLoading] = useState(true);
  const [isApplying, setIsApplying] = useState(false);
  const [serverOnline, setServerOnline] = useState(true);

  const [data, setData] = useState([]);
  const [describe, setDescribe] = useState({});
  const [unique, setUnique] = useState({});
  const [nullStr, setNullStr] = useState({ null: 0, str: 0, null_columns: [], non_numeric_columns: [] });
  const [history, setHistory] = useState([]);

  const [selectedCols, setSelectedCols] = useState({});
  const [selectedOp, setSelectedOp] = useState("fillna_mean");
  const [inspectCol, setInspectCol] = useState(null);

  const refreshAll = useCallback(async () => {
    setIsLoading(true);
    const online = await server.test();
    setServerOnline(online);
    if (!online) {
      setIsLoading(false);
      return;
    }

    try {
      const [rowsRes, descRes, uniqRes, checkRes, histRes] = await Promise.all([
        server.preprocessDataExtract(),
        server.fetch_describe(),
        server.fetch_unique(),
        server.check_null_str(),
        server.getPreprocessHistory(),
      ]);
      setData(rowsRes.data || []);
      setDescribe(descRes.data || {});
      setUnique(uniqRes.data || {});
      setNullStr(checkRes.data || { null: 0, str: 0, null_columns: [], non_numeric_columns: [] });
      setHistory(histRes.data || []);
      setSelectedCols({});
    } catch (err) {
      console.error("Failed to fetch preprocess state:", err);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const columns = data.length > 0 ? Object.keys(data[0]) : [];

  const toggleCol = (col) => {
    setSelectedCols((prev) => ({ ...prev, [col]: !prev[col] }));
  };

  const selectColumnsByFilter = (list) => {
    const next = {};
    list.forEach((c) => {
      next[c] = true;
    });
    setSelectedCols(next);
  };

  const handleExecute = async (e) => {
    e.preventDefault();
    const chosen = Object.keys(selectedCols).filter((k) => selectedCols[k]);
    if (selectedOp !== "drop_duplicates" && chosen.length === 0) {
      toast.error("Select at least one column in the table.");
      return;
    }

    setIsApplying(true);
    try {
      const res = await server.fetch_preprocess(selectedCols, selectedOp);
      toast.success(res.data?.message || "Preprocessing applied.");
      if (onStatusChange) await onStatusChange();
      await refreshAll();
    } catch (err) {
      toast.error(err.message || "Preprocessing failed.");
    } finally {
      setIsApplying(false);
    }
  };

  const handleReset = async () => {
    setIsApplying(true);
    try {
      await server.resetPreprocess();
      toast.success("Reverted to original uploaded dataset.");
      if (onStatusChange) await onStatusChange();
      await refreshAll();
    } catch (err) {
      toast.error(err.message || "Reset failed.");
    } finally {
      setIsApplying(false);
    }
  };

  const handleNext = () => {
    if (nullStr.null > 0) {
      toast.error(`Please clean ${nullStr.null} missing value(s) in [${nullStr.null_columns.join(", ")}] first.`);
      return;
    }
    if (nullStr.str > 0) {
      toast.error(
        `Please encode or drop ${nullStr.str} non-numeric column(s) [${nullStr.non_numeric_columns.join(", ")}] first.`
      );
      return;
    }
    navigate("/model_train");
  };

  if (isLoading) return <Loader message="Loading preprocessing studio..." />;
  if (!serverOnline) return <ServerError onRetry={refreshAll} />;
  if (data.length === 0) {
    return (
      <PipelineEmptyState
        title="No Dataset Loaded"
        message="Upload a CSV or load a sample dataset before preprocessing."
        actionLabel="Go to Upload"
        actionPath="/upload"
      />
    );
  }

  const readyForTrain = nullStr.null === 0 && nullStr.str === 0;
  const activeCount = Object.values(selectedCols).filter(Boolean).length;

  return (
    <div className="workspace-grid">
      {/* Left Sidebar: Operations & History */}
      <div className="studio-card p-3 d-flex flex-column justify-content-between">
        <div>
          <h5 className="fw-bold mb-1">3. Preprocess Data</h5>
          <div className="mb-3">
            {readyForTrain ? (
              <Badge bg="success" className="w-100 py-2">
                ✓ Ready for Model Training
              </Badge>
            ) : (
              <div className="alert alert-warning py-2 px-2 small mb-0">
                <div>
                  <strong>Missing cells:</strong> {nullStr.null}
                </div>
                <div>
                  <strong>Non-numeric cols:</strong> {nullStr.str}
                </div>
              </div>
            )}
          </div>

          <form onSubmit={handleExecute}>
            <div className="slim-scroll" style={{ maxHeight: "42vh", overflowY: "auto" }}>
              {OPERATION_GROUPS.map((group) => (
                <div key={group.title} className="mb-3">
                  <div className="fw-semibold small text-uppercase text-muted mb-1" style={{ fontSize: "0.72rem" }}>
                    {group.title}
                  </div>
                  {group.ops.map((op) => (
                    <label
                      key={op.id}
                      className={`d-flex align-items-center gap-2 p-2 rounded mb-1 border small ${
                        selectedOp === op.id ? "border-primary bg-primary-subtle fw-semibold" : "bg-light"
                      }`}
                      style={{ cursor: "pointer" }}
                    >
                      <input
                        type="radio"
                        name="preprocess_op"
                        value={op.id}
                        checked={selectedOp === op.id}
                        onChange={(e) => setSelectedOp(e.target.value)}
                      />
                      <span>{op.label}</span>
                    </label>
                  ))}
                </div>
              ))}
            </div>

            <div className="d-grid gap-2 mt-2">
              <Button type="submit" variant="primary" disabled={isApplying}>
                {isApplying ? "Applying..." : `Apply to ${selectedOp === "drop_duplicates" ? "Dataset" : `${activeCount} Col(s)`}`}
              </Button>
              <Button type="button" variant="outline-secondary" size="sm" onClick={handleReset} disabled={isApplying}>
                Reset to Raw Data
              </Button>
            </div>
          </form>

          {history.length > 0 && (
            <div className="mt-3 pt-2 border-top">
              <div className="fw-semibold small mb-1">Applied Steps ({history.length})</div>
              <div className="slim-scroll" style={{ maxHeight: "120px", overflowY: "auto" }}>
                {history.map((h) => (
                  <div key={h.step} className="small text-muted border-bottom py-1">
                    <strong>#{h.step}</strong> {h.operation} ({h.columns.join(", ") || "all"})
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <Button variant={readyForTrain ? "success" : "primary"} className="w-100 mt-3" onClick={handleNext}>
          Proceed to Model Train →
        </Button>
      </div>

      {/* Right Panel: Interactive Table with Column Selection */}
      <div className="studio-card p-3 d-flex flex-column">
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
          <div>
            <h5 className="fw-bold mb-0">Feature Table &amp; Column Selector</h5>
            <small className="text-muted">
              Check columns to transform, or click a column&apos;s info badge to inspect stats &amp; unique values.
            </small>
          </div>
          <div className="d-flex flex-wrap gap-1">
            <Button size="sm" variant="outline-primary" onClick={() => selectColumnsByFilter(columns)}>
              Select All
            </Button>
            <Button
              size="sm"
              variant="outline-warning"
              onClick={() => selectColumnsByFilter(nullStr.null_columns || [])}
            >
              Select Nulls ({nullStr.null_columns?.length || 0})
            </Button>
            <Button
              size="sm"
              variant="outline-info"
              onClick={() => selectColumnsByFilter(nullStr.non_numeric_columns || [])}
            >
              Select Strings ({nullStr.non_numeric_columns?.length || 0})
            </Button>
            <Button size="sm" variant="outline-secondary" onClick={() => setSelectedCols({})}>
              Clear
            </Button>
          </div>
        </div>

        <div className="table-scroll slim-scroll flex-grow-1">
          <table className="table table-sm table-bordered table-hover mb-0 align-middle">
            <thead>
              <tr>
                <th className="text-muted">#</th>
                {columns.map((col) => {
                  const meta = describe[col] || {};
                  const hasNull = (meta.nulls || 0) > 0;
                  const isStr = (nullStr.non_numeric_columns || []).includes(col);
                  return (
                    <th key={col} style={{ minWidth: 150 }}>
                      <div className="d-flex align-items-center justify-content-between gap-2">
                        <label className="d-flex align-items-center gap-2 mb-0" style={{ cursor: "pointer" }}>
                          <input
                            type="checkbox"
                            className="form-check-input mt-0"
                            checked={Boolean(selectedCols[col])}
                            onChange={() => toggleCol(col)}
                          />
                          <span className="small fw-bold">{col}</span>
                        </label>
                        <Button
                          size="sm"
                          variant="light"
                          className="py-0 px-1 border"
                          title="Inspect column statistics"
                          onClick={() => setInspectCol(col)}
                        >
                          ⓘ
                        </Button>
                      </div>
                      <div className="d-flex gap-1 mt-1">
                        <Badge bg={isStr ? "info" : "secondary"} className="fw-normal" style={{ fontSize: "0.68rem" }}>
                          {meta.dtype || "col"}
                        </Badge>
                        {hasNull && (
                          <Badge bg="warning" text="dark" className="fw-normal" style={{ fontSize: "0.68rem" }}>
                            {meta.nulls} null
                          </Badge>
                        )}
                      </div>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {data.map((row, idx) => (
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
      </div>

      {/* Column Stats & Unique Values Modal */}
      <Modal show={Boolean(inspectCol)} onHide={() => setInspectCol(null)} centered>
        <Modal.Header closeButton>
          <Modal.Title className="fs-6 fw-bold">Column Profile: {inspectCol}</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          {inspectCol && describe[inspectCol] && (
            <>
              <h6 className="fw-semibold small text-muted text-uppercase">Summary Statistics</h6>
              <table className="table table-sm table-bordered small mb-3">
                <tbody>
                  {Object.entries(describe[inspectCol]).map(([k, v]) => (
                    <tr key={k}>
                      <th className="w-50">{k}</th>
                      <td>{String(v ?? "—")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
          {inspectCol && unique[inspectCol] && (
            <>
              <h6 className="fw-semibold small text-muted text-uppercase">
                Sample Unique Values (up to 20)
              </h6>
              <div className="d-flex flex-wrap gap-1">
                {unique[inspectCol].map((val, i) => (
                  <Badge key={i} bg="light" text="dark" className="border">
                    {String(val)}
                  </Badge>
                ))}
              </div>
            </>
          )}
        </Modal.Body>
      </Modal>
    </div>
  );
}

export default Preprocess;
