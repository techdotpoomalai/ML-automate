import React from "react";
import { Button } from "react-bootstrap";

function ServerError({ onRetry }) {
  return (
    <div className="d-flex align-items-center justify-content-center w-100" style={{ minHeight: "70vh" }}>
      <div className="studio-card p-5 text-center" style={{ maxWidth: 480 }}>
        <div className="fs-1 mb-2">⚠️</div>
        <h4 className="fw-bold mb-2">Backend Server Offline</h4>
        <p className="text-muted mb-4">
          Could not connect to the FastAPI backend at <code>http://localhost:8000</code>. Make sure the backend server is running and try again.
        </p>
        {onRetry && (
          <Button variant="primary" onClick={onRetry}>
            Retry Connection
          </Button>
        )}
      </div>
    </div>
  );
}

export default ServerError;
