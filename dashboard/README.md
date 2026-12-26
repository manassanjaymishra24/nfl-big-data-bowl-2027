# NFL Performance Intelligence — v2

This version fixes the first-run usability issues:
- Player Explorer explicitly identifies players by NFL ID because the integrated files do not currently include names.
- ID and season fields are excluded from metric selectors.
- Performance Analysis uses performance metrics and combine predictors, not IDs as chart axes.
- Combine Analytics excludes NFL ID and draft year from feature distributions.
- Player Comparison is restricted to one position group and aggregates the selected metric per player.

Run:
```powershell
pip install -r requirements.txt
streamlit run app.py
```
Use the same project data folder as the previous version.
