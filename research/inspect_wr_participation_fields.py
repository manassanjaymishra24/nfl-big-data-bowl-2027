import pandas as pd

df = pd.read_csv("player_play.csv", nrows=5)

print("===== PARTICIPATION-RELATED COLUMNS =====")

keywords = [
    "route", "target", "pass", "play",
    "position", "align", "motion",
    "snap", "block", "coverage"
]

for col in df.columns:
    if any(word in col.lower() for word in keywords):
        print(col)

print("\n===== SAMPLE RECORDS =====")

selected = [
    col for col in df.columns
    if any(word in col.lower() for word in keywords)
]

print(df[selected].to_string(index=False))