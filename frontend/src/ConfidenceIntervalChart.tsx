export type IntervalEvidence = { fill_level: number; lift: number; lo: number; hi: number };

export function ConfidenceIntervalChart({ evidence, chosenFill }: {
  evidence: IntervalEvidence[]; chosenFill: number;
}) {
  if (!evidence.length) return null;
  const rows = [...evidence].sort((a, b) => a.fill_level - b.fill_level);
  const extent = Math.max(0.005, ...rows.flatMap((row) => [Math.abs(row.lo), Math.abs(row.hi), Math.abs(row.lift)])) * 1.15;
  const left = 98, right = 472;
  const x = (value: number) => left + (value + extent) / (2 * extent) * (right - left);
  const height = 80 + rows.length * 44;
  const bottom = height - 38;
  const signed = (value: number) => `${value > 0 ? "+" : ""}${value.toFixed(3)}`;
  const verdict = (row: IntervalEvidence) => row.lo > 0 ? "Above zero" : row.hi < 0 ? "Below zero" : "Crosses zero";
  const description = rows.map((row) =>
    `${(row.fill_level * 100).toFixed(3)}% fill: lift ${signed(row.lift)}, 95% confidence interval ${signed(row.lo)} to ${signed(row.hi)}. ${verdict(row)}.`
  ).join(" ");

  return (
    <figure className="ciChart">
      <div className="ciScroll">
        <svg viewBox={`0 0 620 ${height}`} role="img" aria-label={`Validation PR-AUC confidence intervals. ${description}`}>
          <text x={left} y={16} className="ciDirection">Lower PR-AUC</text>
          <text x={right} y={16} textAnchor="end" className="ciDirection">Higher PR-AUC</text>
          <text x={4} y={40} className="ciAxis">Fill</text>
          {[-1, -0.5, 0, 0.5, 1].map((fraction) => (
            <g key={fraction}>
              <line x1={x(fraction * extent)} x2={x(fraction * extent)} y1={26} y2={bottom}
                className={fraction === 0 ? "ciZero" : "ciGrid"} />
              <text x={x(fraction * extent)} y={bottom + 21} textAnchor="middle" className="ciAxis">
                {signed(fraction * extent)}
              </text>
            </g>
          ))}
          {rows.map((row, i) => {
            const y = 58 + i * 44;
            const tone = row.lo > 0 ? "positive" : row.hi < 0 ? "negative" : "crosses";
            return (
              <g key={row.fill_level} className={`ciInterval ${tone}`}>
                <title>{`${(row.fill_level * 100).toFixed(3)}% fill · lift ${signed(row.lift)} · 95% CI [${signed(row.lo)}, ${signed(row.hi)}] · ${verdict(row)}`}</title>
                {row.fill_level === chosenFill && <rect x={0} y={y - 18} width={620} height={36} rx={5} className="ciChosen" />}
                <text x={4} y={y + 4} className="ciFill">{(row.fill_level * 100).toFixed(3)}%</text>
                <line x1={x(row.lo)} x2={x(row.hi)} y1={y} y2={y} stroke="currentColor" strokeWidth={3} />
                {[row.lo, row.hi].map((value, end) => (
                  <line key={end} x1={x(value)} x2={x(value)} y1={y - 6} y2={y + 6} stroke="currentColor" strokeWidth={2} />
                ))}
                <circle cx={x(row.lift)} cy={y} r={5} fill="currentColor" />
                <text x={490} y={y + 4} fill="currentColor" className="ciVerdict">{verdict(row)}</text>
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption>
        <strong>Validation PR-AUC change vs cleaned real-only data.</strong> The dot is the measured
        change; the line is its 95% bootstrap confidence interval. The dashed zero line means no change.
        An interval crossing zero is inconclusive. Blue is entirely above zero; orange is entirely below.
      </figcaption>
    </figure>
  );
}
