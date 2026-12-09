import React, { useState } from "react";

const PALETTE = [
  "#38bdf8",
  "#0ea5e9",
  "#22c55e",
  "#f59e0b",
  "#ec4899",
  "#7dd3fc",
  "#14b8a6",
  "#ef4444",
];

function polarToCartesian(cx, cy, r, angleDeg) {
  const rad = ((angleDeg - 90) * Math.PI) / 180.0;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function arcSector(cx, cy, rInner, rOuter, startAngle, endAngle) {
  const p1 = polarToCartesian(cx, cy, rOuter, endAngle);
  const p2 = polarToCartesian(cx, cy, rOuter, startAngle);
  const p3 = polarToCartesian(cx, cy, rInner, startAngle);
  const p4 = polarToCartesian(cx, cy, rInner, endAngle);
  return [
    `M ${p1.x} ${p1.y}`,
    `A ${rOuter} ${rOuter} 0 0 0 ${p2.x} ${p2.y}`,
    `L ${p3.x} ${p3.y}`,
    `A ${rInner} ${rInner} 0 0 1 ${p4.x} ${p4.y}`,
    "Z",
  ].join(" ");
}

export default function HabitWheelSvg({ slices = [] }) {
  const [selected, setSelected] = useState(null);
  const activityColors = {};
  let colorIdx = 0;

  slices.forEach((s) => {
    if (s.dominant_activity && !(s.dominant_activity in activityColors)) {
      activityColors[s.dominant_activity] =
        s.dominant_activity === "No Data" ? "#e2e8f0" : PALETTE[colorIdx++ % PALETTE.length];
    }
  });

  const cx = 210;
  const cy = 210;

  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "24px", alignItems: "center" }}>
      <svg width="420" height="420" viewBox="0 0 420 420" role="img" aria-label="24-Hour Habit Fingerprint Wheel">
        {slices.map((s) => {
          const startA = s.hour * 15;
          const endA = (s.hour + 1) * 15 - 1;
          const outerR = 110 + (s.regularity_score / 100) * 65;
          const fill = activityColors[s.dominant_activity] || "#cbd5e1";
          const driftRingR = 185;
          const driftColor =
            s.drift_intensity >= 50 ? "#ef4444" : s.drift_intensity >= 25 ? "#f59e0b" : "#22c55e";
          const labelPos = polarToCartesian(cx, cy, 198, startA + 7.5);

          return (
            <g
              key={s.hour}
              onMouseEnter={() => setSelected(s)}
              style={{ cursor: "pointer" }}
            >
              <path
                d={arcSector(cx, cy, 55, outerR, startA, endA)}
                fill={fill}
                fillOpacity={Math.max(0.28, 1.0 - s.uncertainty_score / 130)}
                stroke="#eef7ff"
                strokeWidth="1.2"
              />
              <path
                d={arcSector(cx, cy, driftRingR - 6, driftRingR, startA, endA)}
                fill={driftColor}
                fillOpacity={0.75}
              />
              {s.hour % 3 === 0 && (
                <text
                  x={labelPos.x}
                  y={labelPos.y}
                  fill="#334155"
                  fontSize="10"
                  textAnchor="middle"
                  dominantBaseline="middle"
                >
                  {`${String(s.hour).padStart(2, "0")}h`}
                </text>
              )}
            </g>
          );
        })}
        <circle cx={cx} cy={cy} r="48" fill="#f0f9ff" stroke="#bae6fd" />
        <text x={cx} y={cy - 6} textAnchor="middle" fill="#0f172a" fontSize="12" fontWeight="700">
          24h Habit
        </text>
        <text x={cx} y={cy + 12} textAnchor="middle" fill="#0284c7" fontSize="11">
          Fingerprint
        </text>
      </svg>

      <div style={{ flex: 1, minWidth: "240px" }}>
        <h4>Hovered Hour Details</h4>
        {selected ? (
          <div className="card">
            <div><strong>Hour:</strong> {String(selected.hour).padStart(2, "0")}:00</div>
            <div><strong>Dominant Activity:</strong> {selected.dominant_activity}</div>
            <div><strong>Regularity:</strong> {selected.regularity_score}%</div>
            <div><strong>Uncertainty:</strong> {selected.uncertainty_score}%</div>
            <div><strong>Drift Intensity:</strong> {selected.drift_intensity}%</div>
            <div><strong>Repeated:</strong> {(selected.repeated_activities || []).join(", ") || "None"}</div>
          </div>
        ) : (
          <p style={{ color: "#475569" }}>Hover over any hour sector on the wheel to inspect activity regularity, uncertainty, and drift.</p>
        )}
      </div>
    </div>
  );
}
