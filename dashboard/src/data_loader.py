
from pathlib import Path
import pandas as pd


POSITION_FILES = {
    "WR_TE": "wr_te_player_season_integrated.csv",
    "DB": "db_player_season_integrated.csv",
    "DL": "dl_player_season_integrated.csv",
    "OL": "ol_player_season_integrated.csv",
}


def is_research_folder(folder):
    """Check whether a folder contains the required research outputs."""
    return (
        folder.is_dir()
        and (folder / "integrated_player_performance").is_dir()
        and (folder / "final_statistical_analysis").is_dir()
    )


def discover_data_root():
    """
    Discover the research folder automatically.

    Expected structure:
        project/
        ├── dashboard/
        │   └── src/
        │       └── data_loader.py
        └── research/
            ├── integrated_player_performance/
            └── final_statistical_analysis/
    """

    # Locate the main project directory from this Python file.
    project_root = Path(__file__).resolve().parents[2]

    candidates = [
        project_root / "research",
        project_root,
        Path.cwd() / "research",
        Path.cwd(),
        Path.cwd().parent / "research",
        Path.home() / "Desktop" / "Manas" /
        "nfl-big-data-bowl-2027" / "nfl-big-data-bowl-2027" / "research",
    ]

    checked = set()

    for folder in candidates:
        folder = folder.expanduser().resolve()

        if folder in checked:
            continue

        checked.add(folder)

        if is_research_folder(folder):
            return folder

    return None


def read_csv_checked(path, dataset_name):
    """Read a CSV and raise a useful error instead of hiding failures."""

    try:
        df = pd.read_csv(path, low_memory=False)

        if df.empty:
            raise ValueError(f"{dataset_name} is empty.")

        return df

    except Exception as exc:
        raise RuntimeError(
            f"Could not load {dataset_name} from:\n{path}\n\n"
            f"Reason: {exc}"
        ) from exc


def load_project_data(root):
    """
    Load processed NFL project outputs from the research folder.

    Raw NFL tracking files are deliberately not loaded.
    """

    root = Path(root).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"The selected research folder does not exist:\n{root}"
        )

    if not is_research_folder(root):
        raise FileNotFoundError(
            "The selected folder does not contain the required research "
            "directories:\n"
            f"{root}\n\n"
            "Expected: integrated_player_performance and "
            "final_statistical_analysis."
        )

    integrated_folder = root / "integrated_player_performance"

    frames = []
    found = {}
    missing = []

    # Load integrated player-season data for all four position groups.
    for group, filename in POSITION_FILES.items():

        path = integrated_folder / filename

        if not path.exists():
            missing.append(filename)
            continue

        df = read_csv_checked(
            path,
            f"{group} integrated data"
        )

        if "nfl_id" not in df.columns:
            raise ValueError(
                f"{filename} does not contain the required nfl_id column."
            )

        df["position_group"] = group

        frames.append(df)
        found[group] = str(path)

    if not frames:
        raise FileNotFoundError(
            "No integrated player-season CSV files were found in:\n"
            f"{integrated_folder}"
        )

    players = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    if "season" in players.columns:
        players["season"] = pd.to_numeric(
            players["season"],
            errors="coerce"
        )

    # Load combine movement features.
    combine_path = (
        root
        / "final_combine_movement"
        / "combine_player_drill_features.csv"
    )

    if combine_path.exists():
        combine = read_csv_checked(
            combine_path,
            "Combine movement features"
        )

        found["combine_tracking"] = str(combine_path)

    else:
        combine = pd.DataFrame()

        missing.append(
            "final_combine_movement/combine_player_drill_features.csv"
        )

    # Load final adjusted statistical models.
    models_path = (
        root
        / "final_statistical_analysis"
        / "final_adjusted_models.csv"
    )

    if models_path.exists():
        models = read_csv_checked(
            models_path,
            "Final statistical models"
        )

        found["final_models"] = str(models_path)

    else:
        models = pd.DataFrame()

        missing.append(
            "final_statistical_analysis/final_adjusted_models.csv"
        )

    # Load the final research report.
    report_path = (
        root
        / "final_project_results"
        / "final_research_report.md"
    )

    report_text = None

    if report_path.exists():
        report_text = report_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        found["research_report"] = str(report_path)

    return {
        "players": players,
        "combine": combine,
        "models": models,
        "files": found,
        "missing": missing,
        "report": report_text,
        "root": str(root),
    }
