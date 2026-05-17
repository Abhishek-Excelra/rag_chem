import React from "react";

const EXAMPLES = [
  "CC(=O)OC1=CC=CC=C1C(=O)O",
  "What is the use of caffeine?",
  "Tell me about ibuprofen",
  "c1ccccc1",
];

export default function QueryBox({ value, onChange, onSubmit, loading }) {
  return (
    <div className="card">
      <div className="label">Your query (SMILES or chemistry text)</div>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="e.g. CC(=O)OC1=CC=CC=C1C(=O)O  or  'What is aspirin used for?'"
        disabled={loading}
      />
      <button onClick={onSubmit} disabled={loading || !value.trim()}>
        {loading ? "Thinking..." : "Ask"}
      </button>

      <div className="examples">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            className="chip"
            onClick={() => onChange(ex)}
            disabled={loading}
          >
            {ex.length > 32 ? ex.slice(0, 30) + "..." : ex}
          </button>
        ))}
      </div>
    </div>
  );
}
