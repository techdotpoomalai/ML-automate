import React from "react";

const Loader = ({ message = "Loading..." }) => {
  return (
    <div className="d-flex flex-column align-items-center justify-content-center py-5 w-100" style={{ minHeight: "65vh" }}>
      <div className="spinner-border text-primary mb-3" role="status" style={{ width: "2.5rem", height: "2.5rem" }}>
        <span className="visually-hidden">Loading...</span>
      </div>
      <div className="text-muted fw-medium">{message}</div>
    </div>
  );
};

export default Loader;
