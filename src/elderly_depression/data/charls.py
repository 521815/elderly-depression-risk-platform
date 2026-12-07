"""Build a standardized elderly risk table from Harmonized CHARLS."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CESD_THRESHOLD, DATA_DIR, HARMONIZED_GLOB, MIN_AGE

CHRONIC_FIELDS = [
    "hibpe",
    "diabe",
    "cancre",
    "lunge",
    "hearte",
    "stroke",
    "psyche",
    "arthre",
    "dyslipe",
    "livere",
    "kidneye",
    "digeste",
    "asthmae",
    "memrye",
]

WAVE_FIELDS = {
    "age": "agey",
    "marital_status": "mstat",
    "self_rated_health": "shlt",
    "adl_score": "adla_c",
    "mobility_score": "mobilsev",
    "vigorous_activity": "vgact_c",
    "moderate_activity": "mdact_c",
    "light_activity": "ltact_c",
    "sleep_quality": "sleeprl",
    "smoker": "smokev",
    "drinker": "drinkev",
    "self_memory": "slfmem",
    "immediate_recall": "imrc",
    "delayed_recall": "dlrc",
    "serial7": "ser7",
    "income_earn": "itearn",
    "income_pension": "ipen",
    "social_work": "socwk",
    "cesd_score": "cesd10",
}

WAVE_ALT_SUFFIX = {
    "self_rated_health": {4: "shlta"},
}

W6_CHRONIC_SOURCES = {
    "chronic_hibpe": "da011_1_",
    "chronic_dyslipe": "da011_2_",
    "chronic_diabe": "da011_3_",
    "chronic_cancre": "da011_4_",
    "chronic_lunge": "da011_5_",
    "chronic_livere": "da011_6_",
    "chronic_hearte": "da011_7_",
    "chronic_stroke": "da011_8_",
    "chronic_kidneye": "da011_9_",
    "chronic_digeste": "da011_10_",
    "chronic_psyche": "da011_11_",
    "chronic_memrye": "da011_12_",
    "chronic_brain_atrophye": "da011_13_",
    "chronic_parkinsone": "da011_14_",
    "chronic_arthre": "da011_15_",
    "chronic_asthmae": "da011_16_",
}

W6_CHRONIC_PRIOR_SOURCES = {
    output_column: source_column.replace("da011_", "da012_")
    for output_column, source_column in W6_CHRONIC_SOURCES.items()
}

W6_CESD_ITEMS = {
    "dc051": False,
    "dc052": False,
    "dc053": False,
    "dc054": False,
    "dc055": True,
    "dc056": False,
    "dc057": False,
    "dc058": True,
    "dc059": False,
    "dc060": False,
}

W6_ADL_ITEMS = ["db001", "db003", "db005", "db007", "db009", "db011"]
W6_IADL_ITEMS = ["db012", "db014", "db016", "db018", "db020", "db022"]

W5_CHRONIC_SOURCES = {
    "chronic_hibpe": "da003_1_",
    "chronic_dyslipe": "da003_2_",
    "chronic_diabe": "da003_3_",
    "chronic_cancre": "da003_4_",
    "chronic_lunge": "da003_5_",
    "chronic_livere": "da003_6_",
    "chronic_hearte": "da003_7_",
    "chronic_stroke": "da003_8_",
    "chronic_kidneye": "da003_9_",
    "chronic_digeste": "da003_10_",
    "chronic_psyche": "da003_11_",
    "chronic_memrye": "da003_12_",
    "chronic_parkinsone": "da003_13_",
    "chronic_arthre": "da003_14_",
    "chronic_asthmae": "da003_15_",
}

W5_CESD_ITEMS = {
    "dc016": False,
    "dc017": False,
    "dc018": False,
    "dc019": False,
    "dc020": True,
    "dc021": False,
    "dc022": False,
    "dc023": True,
    "dc024": False,
    "dc025": False,
}


def find_harmonized_dta(charls_root: Path | str) -> Path:
    root = Path(charls_root)
    matches = sorted(root.glob(HARMONIZED_GLOB))
    if not matches:
        raise FileNotFoundError(f"No Harmonized CHARLS dta found under {root}")
    return matches[0]


def _read_harmonized(path: Path) -> pd.DataFrame:
    needed = ["id"]
    for wave in range(1, 5):
        needed.append(f"r{wave}agey")
        needed.append("ragender")
        needed.append("raeduc_c")
        for out_name, raw_suffix in WAVE_FIELDS.items():
            raw_suffix = WAVE_ALT_SUFFIX.get(out_name, {}).get(wave, raw_suffix)
            needed.append(f"r{wave}{raw_suffix}")
        for cond in CHRONIC_FIELDS:
            needed.append(f"r{wave}{cond}")
    reader = pd.read_stata(path, convert_categoricals=False, iterator=True, chunksize=1)
    first = next(reader)
    available = set(first.columns)
    needed = [c for c in sorted(set(needed)) if c in available]
    return pd.read_stata(path, convert_categoricals=False, columns=needed)


def _melt_waves(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for wave in range(1, 5):
        cols = {"id": "id", "ragender": "gender", "raeduc_c": "education"}
        for out_name, raw_suffix in WAVE_FIELDS.items():
            raw_suffix = WAVE_ALT_SUFFIX.get(out_name, {}).get(wave, raw_suffix)
            col = f"r{wave}{raw_suffix}"
            if col in df.columns:
                cols[col] = out_name
        for cond in CHRONIC_FIELDS:
            cols[f"r{wave}{cond}"] = f"chronic_{cond}"
        sub = df[list(cols)].rename(columns=cols)
        sub["wave"] = wave
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def _add_derived(df: pd.DataFrame) -> pd.DataFrame:
    chronic_cols = [f"chronic_{c}" for c in CHRONIC_FIELDS]
    for c in chronic_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([-999, -998], np.nan)
    df["comorbidity_count"] = df[chronic_cols].eq(1).sum(axis=1, min_count=1)
    df["cesd_score"] = pd.to_numeric(df["cesd_score"], errors="coerce")
    df["depression"] = (df["cesd_score"] >= CESD_THRESHOLD).astype(int)
    return df


def _find_stata_module(
    year_root: Path,
    module_name: str,
) -> Path | None:
    target = module_name.lower()
    for path in sorted(year_root.rglob("*.dta")):
        if path.stem.lower() == target:
            return path
    for path in sorted(year_root.rglob("*.dta")):
        if target in path.stem.lower():
            return path
    return None


def _read_stata_columns(path: Path, wanted: list[str]) -> pd.DataFrame:
    with pd.read_stata(
        path,
        convert_categoricals=False,
        iterator=True,
        chunksize=1,
    ) as reader:
        first = next(reader)
    lower_to_actual = {str(column).lower(): str(column) for column in first.columns}
    actual = [
        lower_to_actual[name.lower()]
        for name in wanted
        if name.lower() in lower_to_actual
    ]
    if "id" not in lower_to_actual:
        raise ValueError(f"{path.name} 缺少受访者 ID 字段")
    data = pd.read_stata(
        path,
        convert_categoricals=False,
        columns=actual,
    )
    data = data.rename(
        columns={
            lower_to_actual[name.lower()]: name
            for name in wanted
            if name.lower() in lower_to_actual
        }
    )
    for name in wanted:
        if name not in data.columns:
            data[name] = np.nan
    return data


def _count_positive_columns(
    frame: pd.DataFrame,
    columns: list[str],
) -> pd.Series:
    available = [column for column in columns if column in frame.columns]
    if not available:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = frame[available].apply(pd.to_numeric, errors="coerce")
    return values.gt(0).sum(axis=1, min_count=1).astype(float)


def _count_difficulty_columns(
    frame: pd.DataFrame,
    columns: list[str],
) -> pd.Series:
    available = [column for column in columns if column in frame.columns]
    if not available:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = frame[available].apply(pd.to_numeric, errors="coerce")
    valid = values.ge(1) & values.le(4)
    return values.where(valid).gt(1).sum(axis=1, min_count=1).astype(float)


def _derive_cesd(
    frame: pd.DataFrame,
    item_map: dict[str, bool],
    dataset_name: str,
) -> pd.Series:
    missing = [column for column in item_map if column not in frame.columns]
    if missing:
        raise ValueError(f"{dataset_name} 缺少 CESD-10 字段：{missing}")
    scored = pd.DataFrame(index=frame.index)
    for column, reversed_item in item_map.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        values = values.where(values.between(1, 4))
        scored[column] = 4 - values if reversed_item else values - 1
    total = scored.sum(axis=1, min_count=len(scored.columns))
    return total.where(scored.notna().all(axis=1))


def _derive_wave6_cesd(frame: pd.DataFrame) -> pd.Series:
    return _derive_cesd(
        frame,
        W6_CESD_ITEMS,
        "Cognition_Depression",
    )


def standardize_wave5_survey(
    year_root: Path | str,
    *,
    survey_year: int = 2020,
) -> pd.DataFrame:
    """Read the cleaned CHARLS 2020 annual package into the local schema."""
    root = Path(year_root)
    demographics_path = _find_stata_module(root, "clean_Demographic_Background")
    health_path = _find_stata_module(root, "clean_Health_Status_and_Functioning")
    if not all((demographics_path, health_path)):
        raise FileNotFoundError(
            f"{root} 缺少 Wave 5 Demographic 或 Health 清洗文件"
        )

    demographics = _read_stata_columns(
        demographics_path,
        ["id", "xrage", "xrgender", "zredu"],
    )
    recall_columns = [f"dc012_s{index}" for index in range(1, 11)]
    delayed_columns = [f"dc028_s{index}" for index in range(1, 11)]
    serial_columns = [
        "dc007_1_1",
        "dc007_2_1",
        "dc007_3_1",
        "dc007_4_1",
        "dc007_5_1",
    ]
    health = _read_stata_columns(
        health_path,
        [
            "id",
            "da001",
            "da030",
            "da032_1_",
            "da032_2_",
            "da032_3_",
            "da046",
            "da047",
            "da051",
            "db001",
            "db003",
            "db005",
            "db007",
            "db009",
            "db011",
            "db012",
            "db014",
            "db016",
            "db018",
            "db020",
            "db022",
            "dc006",
            *W5_CESD_ITEMS,
            *recall_columns,
            *delayed_columns,
            *serial_columns,
            *W5_CHRONIC_SOURCES.values(),
            *(f"da002_{index}_" for index in range(1, 16)),
        ],
    )
    frame = demographics.merge(health, on="id", how="inner")
    frame = frame.rename(
        columns={
            "xrage": "age",
            "xrgender": "gender",
            "zredu": "education",
            "da001": "self_rated_health",
            "da030": "sleep_hours",
            "da032_1_": "vigorous_activity",
            "da032_2_": "moderate_activity",
            "da032_3_": "light_activity",
            "dc006": "self_memory",
        }
    )

    frame["age"] = pd.to_numeric(frame["age"], errors="coerce")
    frame.loc[frame["age"] <= 0, "age"] = np.nan
    for column in [
        "gender",
        "education",
        "self_rated_health",
        "sleep_hours",
        "self_memory",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["marital_status"] = np.nan
    for column in ["vigorous_activity", "moderate_activity", "light_activity"]:
        values = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = values.map({1: 1, 2: 0})

    for output_column, source_column in W5_CHRONIC_SOURCES.items():
        current = pd.to_numeric(frame[source_column], errors="coerce")
        suffix = source_column.removeprefix("da003_").removesuffix("_")
        prior = pd.to_numeric(frame[f"da002_{suffix}_"], errors="coerce")
        frame[output_column] = np.select(
            [
                current.eq(1) | prior.isin([1, 2, 3]),
                current.eq(2) & ~prior.isin([1, 2, 3]),
            ],
            [1.0, 0.0],
            default=np.nan,
        )
        frame = frame.drop(columns=[source_column])
    frame = frame.drop(
        columns=[
            f"da002_{index}_"
            for index in range(1, 16)
            if f"da002_{index}_" in frame
        ]
    )
    frame["chronic_brain_atrophye"] = np.nan
    chronic_columns = [
        *(f"chronic_{field}" for field in CHRONIC_FIELDS),
        "chronic_brain_atrophye",
        "chronic_parkinsone",
    ]
    frame["comorbidity_count"] = frame[chronic_columns].eq(1).sum(
        axis=1,
        min_count=1,
    )

    frame["adl_score"] = _count_difficulty_columns(frame, W6_ADL_ITEMS)
    frame["iadl_score"] = _count_difficulty_columns(frame, W6_IADL_ITEMS)
    frame["mobility_score"] = np.nan
    frame = frame.drop(
        columns=[
            column
            for column in [*W6_ADL_ITEMS, *W6_IADL_ITEMS]
            if column in frame
        ]
    )

    ever_smoked = pd.to_numeric(frame["da046"], errors="coerce")
    current_smoker = pd.to_numeric(frame["da047"], errors="coerce")
    frame["smoker"] = current_smoker.map({1: 1, 2: 0, 3: 0})
    frame.loc[frame["smoker"].isna() & ever_smoked.eq(1), "smoker"] = 1
    frame.loc[frame["smoker"].isna() & ever_smoked.eq(2), "smoker"] = 0
    frame["drinker"] = pd.to_numeric(frame["da051"], errors="coerce").map(
        {1: 1, 2: 1, 3: 0}
    )
    frame = frame.drop(columns=["da046", "da047", "da051"])

    frame["immediate_recall"] = _count_positive_columns(frame, recall_columns)
    frame["delayed_recall"] = _count_positive_columns(frame, delayed_columns)
    serial_values = frame[serial_columns].apply(pd.to_numeric, errors="coerce")
    comparisons = pd.DataFrame(
        {
            column: serial_values[column].eq(value)
            for column, value in zip(serial_columns, [93, 86, 79, 72, 65])
        },
        index=frame.index,
    )
    frame["serial7"] = comparisons.sum(axis=1, min_count=1)
    frame = frame.drop(
        columns=[*recall_columns, *delayed_columns, *serial_columns]
    )

    frame["cesd_score"] = _derive_cesd(
        frame,
        W5_CESD_ITEMS,
        "CHARLS 2020 Health_Status_and_Functioning",
    )
    frame["depression"] = (frame["cesd_score"] >= CESD_THRESHOLD).astype(float)
    frame.loc[frame["cesd_score"].isna(), "depression"] = np.nan
    frame = frame.drop(columns=list(W5_CESD_ITEMS))
    frame["wave"] = 5
    frame["source_year"] = int(survey_year)
    return frame


def build_wave5_standardized(
    raw_root: Path | str,
    output_path: Path | str | None = None,
    min_age: int = MIN_AGE,
) -> pd.DataFrame:
    frame = standardize_wave5_survey(raw_root, survey_year=2020)
    frame = frame[
        frame["age"].ge(min_age) & frame["cesd_score"].notna()
    ].copy()
    frame = frame.sort_values(["id"]).drop(columns=["source_year"]).reset_index(
        drop=True
    )
    if output_path is None:
        output_path = DATA_DIR / "charls_wave5_standardized.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    if "wave6" in output_path.name:
        output_path.chmod(0o600)
    return frame


def standardize_wave6_survey(
    year_root: Path | str,
    *,
    survey_year: int,
) -> pd.DataFrame:
    """Read one CHARLS Wave 6 annual package and map it to the local schema."""
    root = Path(year_root)
    demographics_path = _find_stata_module(root, "Demographics")
    health_path = _find_stata_module(root, "Health_Status_and_Functioning")
    cognition_path = _find_stata_module(root, "Cognition_Depression")
    if not all((demographics_path, health_path, cognition_path)):
        raise FileNotFoundError(
            f"{root} 缺少 Wave 6 必需的 Demographics、"
            "Health_Status_and_Functioning 或 Cognition_Depression .dta"
        )

    demographics = _read_stata_columns(
        demographics_path,
        [
            "ID",
            "xrage",
            "xrgender",
            "xredu",
            "xrmaritalstatus",
        ],
    )
    health_columns = [
        "ID",
        "da001",
        "da078",
        "da082_1_",
        "da082_2_",
        "da082_3_",
        "da099",
        "da101",
        "da108",
        "db052",
        *W6_ADL_ITEMS,
        *W6_IADL_ITEMS,
        *W6_CHRONIC_SOURCES.values(),
        *W6_CHRONIC_PRIOR_SOURCES.values(),
        *(
            f"da016_{disease}_"
            for disease in range(1, len(W6_CHRONIC_SOURCES) + 1)
        ),
        *(
            f"da016_1_{disease}_"
            for disease in range(1, len(W6_CHRONIC_SOURCES) + 1)
        ),
        *(
            f"da016_2_{disease}_"
            for disease in range(1, len(W6_CHRONIC_SOURCES) + 1)
        ),
    ]
    health = _read_stata_columns(health_path, health_columns)
    recall_columns = [f"dc039_s{index}" for index in range(1, 11)]
    delayed_columns = [f"dc061_s{index}" for index in range(1, 11)]
    serial_columns = [f"dc0{index}_1" for index in range(17, 22)]
    cognition = _read_stata_columns(
        cognition_path,
        [
            "ID",
            "dc011",
            *W6_CESD_ITEMS,
            *recall_columns,
            *delayed_columns,
            *serial_columns,
        ],
    )

    for table in (demographics, health, cognition):
        table["ID"] = table["ID"].astype(str).str.strip()
    frame = demographics.merge(health, on="ID", how="inner").merge(
        cognition,
        on="ID",
        how="inner",
    )
    frame = frame.rename(
        columns={
            "ID": "id",
            "xrage": "age",
            "xrgender": "gender",
            "xredu": "education",
            "xrmaritalstatus": "marital_status",
            "da001": "self_rated_health",
            "da078": "sleep_hours",
            "da082_1_": "vigorous_activity",
            "da082_2_": "moderate_activity",
            "da082_3_": "light_activity",
            "dc011": "self_memory",
        }
    )

    frame["age"] = pd.to_numeric(frame["age"], errors="coerce")
    frame.loc[frame["age"] <= 0, "age"] = np.nan
    for column in [
        "gender",
        "education",
        "marital_status",
        "self_rated_health",
        "sleep_hours",
        "self_memory",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ["vigorous_activity", "moderate_activity", "light_activity"]:
        values = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = values.map({1: 1, 2: 0})

    def numeric_or_nan(column: str) -> pd.Series:
        if column not in frame:
            return pd.Series(np.nan, index=frame.index, dtype=float)
        return pd.to_numeric(frame[column], errors="coerce")

    chronic_raw_columns: list[str] = []
    for output_column, source_column in W6_CHRONIC_SOURCES.items():
        prior_column = W6_CHRONIC_PRIOR_SOURCES[output_column]
        suffix = source_column.removeprefix("da011_").removesuffix("_")
        onset_type_column = f"da016_{suffix}_"
        onset_year_column = f"da016_1_{suffix}_"
        onset_age_column = f"da016_2_{suffix}_"

        current = numeric_or_nan(source_column)
        prior = numeric_or_nan(prior_column)
        frame[output_column] = np.select(
            [
                current.eq(1) | prior.isin([1, 2, 3]),
                current.eq(2) | prior.eq(99),
            ],
            [1.0, 0.0],
            default=np.nan,
        )

        onset_type = numeric_or_nan(onset_type_column)
        onset_year = numeric_or_nan(onset_year_column)
        onset_age = numeric_or_nan(onset_age_column)
        valid_year = onset_year.between(1900, survey_year)
        valid_age = onset_age.between(0, 110) & onset_age.le(
            frame["age"] + 1
        )
        type_accepts_year = onset_type.ne(2)
        type_accepts_age = onset_type.ne(1)
        valid_year &= type_accepts_year
        valid_age &= type_accepts_age
        derived_year = np.where(
            valid_year,
            onset_year,
            np.where(valid_age, survey_year - onset_age, np.nan),
        )
        derived_age = np.where(
            valid_age,
            onset_age,
            np.where(
                valid_year,
                frame["age"] - (survey_year - onset_year),
                np.nan,
            ),
        )
        valid_derived_age = pd.Series(
            derived_age,
            index=frame.index,
        ).between(0, 110)
        frame[f"{output_column}_onset_year"] = pd.Series(
            derived_year,
            index=frame.index,
        ).where(valid_year | valid_age)
        frame[f"{output_column}_onset_age"] = pd.Series(
            derived_age,
            index=frame.index,
        ).where(valid_age | (valid_year & valid_derived_age))
        chronic_raw_columns.extend(
            column
            for column in [
                source_column,
                prior_column,
                onset_type_column,
                onset_year_column,
                onset_age_column,
            ]
            if column in frame
        )
    frame = frame.drop(columns=chronic_raw_columns)
    chronic_columns = list(W6_CHRONIC_SOURCES)
    frame["comorbidity_known_count"] = frame[chronic_columns].notna().sum(
        axis=1
    )
    frame["comorbidity_count"] = frame[chronic_columns].eq(1).sum(
        axis=1,
        min_count=1,
    )

    frame["adl_score"] = _count_difficulty_columns(frame, W6_ADL_ITEMS)
    frame["iadl_score"] = _count_difficulty_columns(frame, W6_IADL_ITEMS)
    mobility = pd.to_numeric(frame.get("db052"), errors="coerce")
    frame["indoor_walking_difficulty"] = mobility.map(
        {1: 0, 2: 1, 3: 2, 4: 3}
    )
    frame["mobility_score"] = np.nan
    frame = frame.drop(columns=[column for column in ["db052", *W6_ADL_ITEMS, *W6_IADL_ITEMS] if column in frame])

    current_smoker = pd.to_numeric(frame["da101"], errors="coerce")
    ever_smoked = pd.to_numeric(frame["da099"], errors="coerce")
    frame["smoker"] = current_smoker.map({1: 1, 2: 0, 3: 0})
    frame.loc[frame["smoker"].isna() & ever_smoked.eq(1), "smoker"] = 1
    frame.loc[frame["smoker"].isna() & ever_smoked.eq(2), "smoker"] = 0
    frame["drinker"] = pd.to_numeric(frame["da108"], errors="coerce").map(
        {1: 1, 2: 1, 3: 0}
    )
    frame = frame.drop(columns=["da099", "da101", "da108"])

    frame["immediate_recall"] = _count_positive_columns(frame, recall_columns)
    frame["delayed_recall"] = _count_positive_columns(frame, delayed_columns)
    serial_values = frame[serial_columns].apply(pd.to_numeric, errors="coerce")
    expected = [93, 86, 79, 72, 65]
    comparisons = pd.DataFrame(
        {
            column: serial_values[column].eq(value)
            for column, value in zip(serial_columns, expected)
        },
        index=frame.index,
    )
    frame["serial7"] = comparisons.sum(axis=1, min_count=1)
    frame = frame.drop(columns=[*recall_columns, *delayed_columns, *serial_columns])

    frame["cesd_score"] = _derive_wave6_cesd(frame)
    frame["depression"] = (frame["cesd_score"] >= CESD_THRESHOLD).astype(float)
    frame.loc[frame["cesd_score"].isna(), "depression"] = np.nan
    frame = frame.drop(columns=list(W6_CESD_ITEMS))
    frame["wave"] = 6
    frame["source_year"] = int(survey_year)
    return frame


def build_wave6_standardized(
    raw_root: Path | str,
    output_path: Path | str | None = None,
    min_age: int = MIN_AGE,
) -> pd.DataFrame:
    """Build one subject-level Wave 6 table from 2021-2023 annual releases."""
    root = Path(raw_root)
    year_roots = [
        path
        for path in sorted(root.iterdir())
        if path.is_dir() and re.fullmatch(r"20\d{2}", path.name)
    ] if root.exists() else []
    if not year_roots:
        raise FileNotFoundError(
            f"{root} 下没有 2021、2022、2023 年度数据目录"
        )

    frames = [
        standardize_wave6_survey(path, survey_year=int(path.name))
        for path in year_roots
        if _find_stata_module(path, "Demographics")
    ]
    if not frames:
        raise FileNotFoundError(f"{root} 下未找到可读取的 Wave 6 年度数据包")
    frame = pd.concat(frames, ignore_index=True)
    chronic_columns = [
        *W6_CHRONIC_SOURCES,
        "comorbidity_known_count",
        "comorbidity_count",
    ]
    onset_columns = [
        column
        for column in frame.columns
        if column.endswith(("_onset_year", "_onset_age"))
    ]
    aggregated_chronic = frame.groupby("id", as_index=False).agg(
        {
            **{column: "max" for column in chronic_columns},
            **{column: "first" for column in onset_columns},
        }
    )
    feature_columns = [
        column
        for column in frame.columns
        if column not in {
            "id",
            "source_year",
            "wave",
            "comorbidity_known_count",
            "comorbidity_count",
            *onset_columns,
        }
    ]
    frame["_completeness"] = frame[feature_columns].notna().sum(axis=1)
    frame["_valid_cesd"] = frame["cesd_score"].notna().astype(int)
    frame = frame.sort_values(
        ["id", "_valid_cesd", "source_year", "_completeness"]
    ).drop_duplicates("id", keep="last")
    frame = frame.drop(columns=["_completeness", "_valid_cesd"])
    frame = frame.drop(
        columns=[
            column
            for column in [*chronic_columns, *onset_columns]
            if column in frame.columns
        ]
    ).merge(aggregated_chronic, on="id", how="left")
    frame = frame[
        frame["age"].ge(min_age) & frame["cesd_score"].notna()
    ].copy()
    frame = frame.sort_values(["id"]).reset_index(drop=True)

    if output_path is None:
        output_path = DATA_DIR / "charls_wave6_standardized.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    return frame


def merge_standardized_waves(
    existing_path: Path | str,
    incoming: pd.DataFrame,
    output_path: Path | str,
) -> pd.DataFrame:
    """Create a combined table without modifying the validated legacy CSV."""
    existing = pd.read_csv(existing_path)
    combined = pd.concat([existing, incoming], ignore_index=True, sort=False)
    combined["wave"] = pd.to_numeric(combined["wave"], errors="coerce")
    combined = combined.sort_values(["id", "wave"]).drop_duplicates(
        ["id", "wave"],
        keep="last",
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False, encoding="utf-8-sig")
    if "wave6" in output.name:
        output.chmod(0o600)
    return combined


def build_standardized(
    charls_root: Path | str | None = None,
    min_age: int = MIN_AGE,
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    root = Path(charls_root) if charls_root else None
    if root is None:
        from ..config import CHARLS_ROOT

        root = CHARLS_ROOT
    dta_path = find_harmonized_dta(root)
    df = _read_harmonized(dta_path)
    df = _melt_waves(df)
    df = _add_derived(df)

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["cesd_score"] = pd.to_numeric(df["cesd_score"], errors="coerce")
    df = df[df["age"] >= min_age].copy()
    df = df[df["cesd_score"].notna()].copy()
    df = df.sort_values(["id", "wave"]).reset_index(drop=True)

    if output_path is None:
        output_path = DATA_DIR / "charls_standardized.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df
