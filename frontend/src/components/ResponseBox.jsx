import React from "react";

export default function ResponseBox({ result, error, loading }) {
  if (loading) {
    return (
      <div className="card">
        <div className="label">Answer</div>
        <div>Retrieving context and asking the local LLM...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="card">
        <div className="label">Error</div>
        <div className="error">{error}</div>
      </div>
    );
  }

  if (!result) return null;

  return (
    <div className="card">
      <div className="label">Answer</div>
      <div className="answer">{result.answer}</div>

      {result.retrieved?.length > 0 && (
        <div className="sources">
          <div className="label" style={{ marginTop: 18 }}>
            Retrieved context ({result.retrieved.length})
          </div>
          {result.retrieved.map((d, i) => (
            <div className="source" key={i}>
              <strong>
                Doc {i + 1}
                {d.metadata?.name ? ` — ${d.metadata.name}` : ""}
              </strong>
              <div style={{ marginTop: 4 }}>{d.text}</div>
              <div style={{ marginTop: 4, color: "#64748b", fontSize: 11 }}>
                score (distance): {d.score?.toFixed(4)}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
