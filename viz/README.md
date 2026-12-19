# Visualization (M8)

Planned: a 3D globe animation of the live NYC-London path over time
(satellites as points, active ISL path highlighted), exported as a GIF for the
README. Candidates: plotly `scatter_geo`/`Scatter3d` frames, or CesiumJS (as
Hypatia's satviz does) for an interactive page.

Input: `results/e1/rtt_*.csv` plus the recorded paths from
`run_ground_pairs(..., record_paths=True)`.
