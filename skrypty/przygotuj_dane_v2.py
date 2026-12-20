from pathlib import Path
import numpy as np
import pandas as pd

# Ścieżki (dostosuj tylko jeśli trzymasz surowy CSV w innym folderze niż dane/surowe/)
INPUT_PATH = Path("dane/surowe/master_fbref_tm_valuations_2010_2026.csv")
OUTPUT_PATH = Path("dane/przetworzone/players_clean_2019_2025.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def fix_encoding(text):
    """Naprawia znaki typu 'MbappÃ©' -> 'Mbappé' powstałe przy mieszanym kodowaniu."""
    if pd.isna(text):
        return text
    s = str(text)
    try:
        return s.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def join_unique(series):
    vals = pd.unique(series.dropna())
    return ", ".join(map(str, vals))


def main():
    # 1. Wczytanie
    df = pd.read_csv(INPUT_PATH, sep=";", encoding="latin1", low_memory=False)
    print(f"Wczytano surowy plik: {df.shape[0]} wierszy, {df.shape[1]} kolumn")

    # 2. Filtr sezonów 2018/19 (2019) – 2024/25 (2025)
    df = df[df["Season_End_Year"].between(2019, 2025)].copy()
    print(f"Po filtrze 2018/19–2024/25: {len(df)} wierszy")

    # 3. Naprawa brakującego wieku (szczególnie cały sezon 2023/24)
    braki_age_przed = df["Age"].isna().sum()
    df["Age"] = df["Age"].fillna(df["Season_End_Year"] - 1 - df["Born"])
    print(f"Uzupełniono braki w Age: {braki_age_przed} -> {df['Age'].isna().sum()}")

    # 4. Naprawa kodowania w nazwiskach i klubach
    for col in ["Player", "Squad"]:
        if col in df.columns:
            df[col] = df[col].apply(fix_encoding)

    # 5. Odrzucenie kolumn z największymi brakami (>50% NA)
    na_ratio = df.isna().mean()
    drop_cols = na_ratio[na_ratio > 0.50].index.tolist()
    # Zachowujemy transfer_fee_mln_eur, from_club_tm, to_club_tm jako informację o transferach
    keep_despite_na = {"transfer_fee_mln_eur", "from_club_tm", "to_club_tm"}
    drop_cols = [c for c in drop_cols if c not in keep_despite_na]
    df = df.drop(columns=drop_cols)

    # 6. Agregacja transferów w trakcie sezonu (1 wiersz = 1 zawodnik-sezon)
    df_sorted = df.sort_values(
        ["Player", "Season_End_Year", "Min_Playing"],
        ascending=[True, True, False],
    ).copy()

    sum_cols = [
        "MP_Playing", "Starts_Playing", "Min_Playing", "Mins_Per_90_Playing",
        "Gls", "Ast", "G.A", "G_minus_PK", "PK", "PKatt", "CrdY", "CrdR",
        "PrgC_Carries", "TklW", "Clr",
    ]
    agg_dict = {c: "sum" for c in sum_cols if c in df_sorted.columns}
    agg_dict.update({
        "Squad": join_unique,
        "Comp": join_unique,
        "Nation": "first",
        "Pos": "first",
        "TmPos": "first",
        "Age": "first",
        "Born": "first",
        "player_id": "first",
        "UrlTmarkt": "first",
        "mv_end_season_mln_eur": "first",
        "mv_max_season_mln_eur": "first",
        "transfer_fee_mln_eur": "first",
    })
    agg_dict = {k: v for k, v in agg_dict.items() if k in df_sorted.columns}

    df_agg = df_sorted.groupby(["Player", "Season_End_Year"], as_index=False).agg(agg_dict)

    # Informacje o transferach i główna liga
    df_agg["liczba_klubow"] = df_agg["Squad"].str.count(",") + 1
    df_agg["czy_transfer"] = df_agg["liczba_klubow"] > 1
    df_agg["Comp_clean"] = df_agg["Comp"].str.split(",").str[0].str.strip()

    # Przeliczenie Per 90 z łącznych sum
    df_agg["Mins_Per_90_Playing"] = (df_agg["Min_Playing"] / 90.0).round(2)
    per90_map = {
        "Gls_Per": "Gls",
        "Ast_Per": "Ast",
        "G.A_Per": "G.A",
        "G_minus_PK_Per": "G_minus_PK",
    }
    for p90_col, raw_col in per90_map.items():
        if raw_col in df_agg.columns:
            df_agg[p90_col] = np.where(
                df_agg["Min_Playing"] > 0,
                (df_agg[raw_col] / df_agg["Min_Playing"] * 90).round(2),
                0.0,
            )

    # 7. Filtrowanie pod analizę i modelowanie
    df_clean = df_agg.dropna(subset=["mv_end_season_mln_eur", "Age"]).copy()
    df_clean = df_clean[df_clean["Min_Playing"] >= 450].copy()

    # Etykieta sezonu i zmienna logarytmiczna
    df_clean["Sezon_label"] = (
        (df_clean["Season_End_Year"] - 1).astype(str)
        + "/"
        + df_clean["Season_End_Year"].astype(str).str[-2:]
    )
    df_clean["log_mv_end_season"] = np.log1p(df_clean["mv_end_season_mln_eur"])

    # Czytelna kolejność kolumn: Sezon_label po lewej, Season_End_Year przy wycenie
    first_cols = [
        "Sezon_label", "Player", "Squad", "Comp_clean", "czy_transfer",
        "Pos", "TmPos", "Age", "Min_Playing",
    ]
    wycena_cols = [
        "Season_End_Year", "mv_end_season_mln_eur",
        "mv_max_season_mln_eur", "log_mv_end_season", "transfer_fee_mln_eur",
    ]
    other_cols = [c for c in df_clean.columns if c not in first_cols + wycena_cols]
    df_clean = df_clean[first_cols + other_cols + wycena_cols]

    # Zapis gotowego zbioru
    df_clean.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Zapisano gotowy zbiór: {OUTPUT_PATH}")
    print(f"Wymiary końcowe: {df_clean.shape[0]} wierszy, {df_clean.shape[1]} kolumn")
    print(f"Liczba zawodniko-sezonów z transferem w trakcie sezonu: {df_clean['czy_transfer'].sum()}")


if __name__ == "__main__":
    main()
