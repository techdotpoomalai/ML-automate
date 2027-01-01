import React from "react";
import { Button } from "react-bootstrap";
import { useNavigate } from "react-router-dom";

function PipelineEmptyState({
  title = "Step Not Ready Yet",
  message = "Please complete the previous pipeline step first.",
  actionLabel = "Go to Upload",
  actionPath = "/upload",
}) {
  const navigate = useNavigate();

  return (
    <div className="d-flex align-items-center justify-content-center w-100" style={{ minHeight: "70vh" }}>
      <div className="studio-card p-5 text-center" style={{ maxWidth: 500 }}>
        <h4 className="fw-bold mb-2">{title}</h4>
        <p className="text-muted mb-4">{message}</p>
        <Button variant="primary" onClick={() => navigate(actionPath)}>
          {actionLabel}
        </Button>
      </div>
    </div>
  );
}

export default PipelineEmptyState;
