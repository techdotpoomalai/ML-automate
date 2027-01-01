import React from "react";
import { NavLink, useNavigate } from "react-router-dom";
import { Badge, Button } from "react-bootstrap";
import toast from "react-hot-toast";
import Server from "./Server/Server";

const server = new Server();

const STEPS = [
  { path: "/upload", num: 1, label: "Upload" },
  { path: "/analysis", num: 2, label: "Analysis" },
  { path: "/preprocess", num: 3, label: "Preprocess" },
  { path: "/model_train", num: 4, label: "Train" },
  { path: "/fine_tune", num: 5, label: "Finetune" },
  { path: "/prediction", num: 6, label: "Predict" },
];

function StudioNavbar({ status, onRefreshStatus }) {
  const navigate = useNavigate();

  const handleReset = async () => {
    try {
      await server.resetPipeline();
      toast.success("Pipeline reset.");
      if (onRefreshStatus) await onRefreshStatus();
      navigate("/upload");
    } catch {
      toast.error("Failed to reset pipeline.");
    }
  };

  return (
    <header className="studio-navbar d-flex flex-wrap align-items-center justify-content-between gap-2">
      <div className="d-flex align-items-center gap-3 flex-wrap">
        <span
          className="text-white fw-bold fs-5 me-2"
          style={{ cursor: "pointer", letterSpacing: "-0.02em" }}
          onClick={() => navigate("/upload")}
        >
          ML<span style={{ color: "#818cf8" }}>Automate</span>
        </span>

        <nav className="d-flex align-items-center gap-1 flex-wrap">
          {STEPS.map((step) => (
            <NavLink
              key={step.path}
              to={step.path}
              className={({ isActive }) => `step-pill ${isActive ? "active" : ""}`}
            >
              <span className="step-num">{step.num}</span>
              <span>{step.label}</span>
            </NavLink>
          ))}
        </nav>
      </div>

      <div className="d-flex align-items-center gap-2">
        {status?.dataset_loaded && (
          <Badge bg="secondary" className="py-2 px-2 fw-normal">
            {status.filename} ({status.rows}x{status.cols})
          </Badge>
        )}
        {status?.model_trained && (
          <Badge bg="success" className="py-2 px-2 fw-normal">
            {status.algorithm} ({status.selected_variant || "original"})
          </Badge>
        )}
        <Button size="sm" variant="outline-light" onClick={handleReset}>
          Reset
        </Button>
      </div>
    </header>
  );
}

export default StudioNavbar;
