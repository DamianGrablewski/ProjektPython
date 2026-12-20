import re
import unicodedata
from pathlib import Path
import pandas as pd

# KONFIGURACJA ŚCIEŻEK
BASE_DIR = Path(__file__).resolve().parent.parent
SUROWE_DIR = BASE_DIR / "dane" / "surowe"
FBREF_DIR = SUROWE_DIR / "fbref"                      # Podfolder na pliki HTML z FBref
TM_PLAYERS_PATH = SUROWE_DIR / "players.csv"          # Plik z Transfermarkt
TM_VALUATIONS_PATH = SUROWE_DIR / "player_valuations.csv"  # Plik wycen z Transfermarkt
OUTPUT_PATH = BASE_DIR / "dane" / "przetworzone" / "players_merged.csv"

def clean_name(name: str) -> str:
    """Normalizuje nazwiska: usuwa znaki diakrytyczne, interpunkcję i wielkie litery."""
    if not isinstance(name, str):
        return ""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("utf-8")
    name = name.lower().strip()
    name = re.sub(r"[^a-z\s-]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name

def load_fbref_files(fbref_dir: Path) -> pd.DataFrame:
    """Wczytuje i łączy pliki ze statystykami FBref dla poszczególnych sezonów."""
    frames = []
    for file_path in sorted(fbref_dir.glob("*.html")):
        match = re.search(r"(20\d{2})", file_path.stem)
        season = int(match.group(1)) if match else None

        tables = pd.read_html(file_path)
        df = tables[0].copy()

        # Spłaszczenie wielopoziomowych nagłówków kolumn (jeśli występują)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                f"{col[0]}_{col[1]}" if "Unnamed" not in str(col[0]) else str(col[1])
                for col in df.columns
            ]

        # Usunięcie powtarzających się co 25 wierszy nagłówków
        if "Player" in df.columns:
            df = df[df["Player"] != "Player"].copy()

        # Usunięcie zbędnej kolumny z linkami
        df = df.drop(columns=[c for c in df.columns if "Matches" in c], errors="ignore")

        df["Season"] = season
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"Nie znaleziono plików HTML w folderze: {fbref_dir}")

    fbref_df = pd.concat(frames, ignore_index=True)

    # Czyszczenie nazwisk do złączenia
    fbref_df["clean_name"] = fbref_df["Player"].apply(clean_name)

    # Podstawowa konwersja kolumn numerycznych
    for col in ["Age", "MP", "Starts", "Min", "Gls", "Ast"]:
        if col in fbref_df.columns:
            fbref_df[col] = pd.to_numeric(fbref_df[col], errors="coerce")

    return fbref_df

def load_transfermarkt_data(players_path: Path, valuations_path: Path) -> pd.DataFrame:
    """Wczytuje dane zawodników oraz przypisuje najnowszą wycenę dla każdego sezonu."""
    players = pd.read_csv(players_path)
    valuations = pd.read_csv(valuations_path)

    # Parsowanie daty wyceny i wyznaczenie sezonu piłkarskiego (lipiec–czerwiec)
    valuations["date"] = pd.to_datetime(valuations["date"], errors="coerce")
    valuations = valuations.dropna(subset=["date"])
    valuations["Season"] = valuations["date"].apply(
        lambda d: d.year if d.month >= 7 else d.year - 1
    )

    # Wybór ostatniej (najbardziej aktualnej) wyceny w ramach każdego sezonu
    valuations = (
        valuations.sort_values("date")
        .groupby(["player_id", "Season"], as_index=False)
        .last()[["player_id", "Season", "date", "market_value_in_eur"]]
    )

    # Połączenie wycen z metryczką zawodnika
    tm_df = valuations.merge(
        players[["player_id", "name", "country_of_citizenship", "height_in_cm", "foot", "position"]],
        on="player_id",
        how="left",
    )

    tm_df["clean_name"] = tm_df["name"].apply(clean_name)
    return tm_df

def main():
    print("1. Wczytywanie danych z FBref...")
    fbref_df = load_fbref_files(FBREF_DIR)
    print(f"   Załadowano {len(fbref_df)} wierszy z FBref.")

    print("2. Wczytywanie danych z Transfermarkt...")
    tm_df = load_transfermarkt_data(TM_PLAYERS_PATH, TM_VALUATIONS_PATH)
    print(f"   Załadowano {len(tm_df)} rekordów wycen z Transfermarkt.")

    print("3. Łączenie zbiorów po nazwisku i sezonie...")
    merged_df = fbref_df.merge(
        tm_df.drop(columns=["name"]),
        on=["clean_name", "Season"],
        how="left",
        suffixes=("_fbref", "_tm"),
    )

    # Deduplikacja
    merged_df = merged_df.drop_duplicates(subset=["Player", "Squad", "Season"], keep="first")

    # Raport dopasowania
    matched = merged_df["market_value_in_eur"].notna().sum()
    match_rate = (matched / len(merged_df)) * 100
    print(f"   Złączono zbiór: {merged_df.shape[0]} wierszy, {merged_df.shape[1]} kolumn.")
    print(f"   Dopasowanie wycen rynkowych: {matched}/{len(merged_df)} ({match_rate:.1f}%).")

    # Zapis do pliku CSV
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"4. Zapisano gotowy zbiór danych w: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
