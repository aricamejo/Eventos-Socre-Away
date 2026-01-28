
"""
eventing2csv_like.py

Convierte el JSON/JSONP de StatsPerform (matchevents) descargado manualmente desde Scoresway/StatsPerform
a un CSV "tipo eventing2csv" (aprox).

Características:
- Parseo de JSONP (callback(...)) o JSON puro.
- "Explode" de qualifiers en columnas: type_value_<Nombre> (si no hay nombre conocido => type_value_Q<id>)
- Columnas base similares a eventing2csv (eventId, minute, second, teamId, x, y, period, type, typeId, etc.)
- Opción para alinear el output a un CSV plantilla (mismo set/orden de columnas).

Uso CLI:
    python eventing2csv_like.py --json partido.json --out partido.csv
    python eventing2csv_like.py --json partido.json --out partido.csv --template algun_eventing2csv.csv
    python eventing2csv_like.py --json partido.json --out partido.csv --qualifier-map qualifier_map.csv

Formato qualifier_map.csv:
    qualifierId,name
    140,Pass End X
    141,Pass End Y
    ...

Requiere: pandas
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


# Mapeo parcial (mejorable cargando --qualifier-map)
DEFAULT_QUALIFIER_NAME_MAP: Dict[int, str] = {
    56: "Zone",
    140: "Pass End X",
    141: "Pass End Y",
    212: "Angle",
    213: "Length",
    130: "Jersey number",
    197: "Player position",
    194: "Team player formation",
    233: "Opposite related event ID",
    102: "Goal mouth y coordinate",
    103: "Goal mouth z coordinate",
}

# Mapeo de typeId -> type (extraído de outputs eventing2csv típicos; se puede ampliar)
DEFAULT_TYPE_MAP: Dict[int, str] = {
    1: "Pass",
    2: "OffsidePass",
    3: "TakeOn",
    4: "Foul",
    6: "CornerAwarded",
    7: "Tackle",
    8: "Interception",
    10: "Save",
    11: "Claim",
    12: "Clearance",
    13: "Miss",
    14: "Post",
    15: "AttemptSaved",
    16: "Goal",
    17: "Card",
    18: "PlayerOff",
    19: "PlayerOn",
    20: "PlayerChange",
    21: "PlayerRetired",
    22: "PlayerReturned",
    23: "PlayerOnOff",
    24: "PlayerOffside",
    25: "PlayerOffsideInfringement",
    27: "Aerial",
    28: "Error",
    30: "Start",
    32: "Start",
    34: "Start",
    35: "End",
    36: "End",
    37: "End",
    38: "End",
    45: "Challenge",
    49: "BallRecovery",
}


def _parse_json_or_jsonp(text: str) -> Dict[str, Any]:
    """
    StatsPerform suele venir como JSONP: callback(<json>)
    """
    m = re.match(r"^[^(]*\((.*)\)\s*$", text, flags=re.S)
    if m:
        return json.loads(m.group(1))
    return json.loads(text)


def load_qualifier_map(path: Optional[str]) -> Dict[int, str]:
    m = dict(DEFAULT_QUALIFIER_NAME_MAP)
    if not path:
        return m
    df = pd.read_csv(path)
    if "qualifierId" not in df.columns or "name" not in df.columns:
        raise ValueError("qualifier_map.csv debe tener columnas: qualifierId,name")
    for qid, name in df[["qualifierId", "name"]].dropna().itertuples(index=False):
        try:
            m[int(qid)] = str(name)
        except Exception:
            continue
    return m


def _coerce_value(v: Any) -> Any:
    if v is None:
        return np.nan
    if isinstance(v, (int, float, np.number)):
        return v
    if isinstance(v, str):
        s = v.strip()
        if s == "":
            return np.nan
        # número (int/float)
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            try:
                return float(s) if "." in s else int(s)
            except Exception:
                return s
        return s
    return v


def build_event_df(
    obj: Dict[str, Any],
    qualifier_name_map: Optional[Dict[int, str]] = None,
    type_map: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    qualifier_name_map = qualifier_name_map or DEFAULT_QUALIFIER_NAME_MAP
    type_map = type_map or DEFAULT_TYPE_MAP

    match = obj.get("matchInfo", {}) or {}
    events = (obj.get("liveData", {}) or {}).get("event", []) or []

    # Teams
    team_map: Dict[str, Dict[str, Any]] = {}
    for c in (match.get("contestant", []) or []):
        team_map[c.get("id")] = c
    home = next((c for c in (match.get("contestant", []) or []) if c.get("position") == "home"), {}) or {}
    away = next((c for c in (match.get("contestant", []) or []) if c.get("position") == "away"), {}) or {}

    # Period length (min)
    period_len = 45
    try:
        if match.get("periodLength"):
            period_len = int(match.get("periodLength"))
    except Exception:
        pass

    base_rows: List[Dict[str, Any]] = []
    qual_pivot: Dict[int, Dict[str, Any]] = {}  # eventId -> {col: value}

    for e in events:
        row: Dict[str, Any] = {}
        event_id = e.get("eventId")
        row["eventId"] = event_id
        row["minute"] = _coerce_value(e.get("timeMin"))
        row["second"] = _coerce_value(e.get("timeSec"))
        row["teamId"] = e.get("contestantId")
        row["x"] = _coerce_value(e.get("x"))
        row["y"] = _coerce_value(e.get("y"))
        row["period"] = _coerce_value(e.get("periodId"))

        t_id = e.get("typeId")
        row["typeId"] = _coerce_value(t_id)
        t_name = None
        try:
            if t_id is not None:
                t_name = type_map.get(int(t_id))
        except Exception:
            t_name = None
        row["type"] = t_name if t_name is not None else (f"type_{t_id}" if t_id is not None else np.nan)

        row["outcomeType"] = _coerce_value(e.get("outcome"))
        row["playerId"] = _coerce_value(e.get("playerId"))
        row["playerName"] = e.get("playerName")
        row["timeStamp"] = e.get("timeStamp")

        # Derivada
        try:
            if row["period"] is not np.nan and row["minute"] is not np.nan:
                row["cumulative_mins"] = (int(row["period"]) - 1) * period_len + float(row["minute"])
            else:
                row["cumulative_mins"] = np.nan
        except Exception:
            row["cumulative_mins"] = np.nan

        # Match meta (extras)
        row["matchId"] = match.get("id")
        row["competition"] = (match.get("competition", {}) or {}).get("name")
        row["season"] = (match.get("tournamentCalendar", {}) or {}).get("name")
        row["venueName"] = (match.get("venue", {}) or {}).get("name")
        row["homeTeamName"] = home.get("name")
        row["awayTeamName"] = away.get("name")
        row["teamName"] = (team_map.get(row["teamId"]) or {}).get("name")

        # Qualifiers
        qlist = e.get("qualifier") or []
        q_type_vals: List[int] = []
        q_type_names: List[str] = []
        q_vals: List[Any] = []
        qdict: Dict[int, Any] = {}

        for q in qlist:
            qid = q.get("qualifierId")
            if qid is None:
                continue
            qid_int = int(qid)
            qval = q.get("value")
            qdict[qid_int] = qval

            q_type_vals.append(qid_int)
            q_name = qualifier_name_map.get(qid_int, f"Q{qid_int}")
            q_type_names.append(q_name)
            q_vals.append(qval)

            col = f"type_value_{q_name}"
            if event_id is not None:
                qual_pivot.setdefault(int(event_id), {})[col] = _coerce_value(qval if qval is not None else 1)

        row["qualifiers.type.value"] = q_type_vals if q_type_vals else np.nan
        row["qualifiers.type.displayName"] = q_type_names if q_type_names else np.nan
        row["qualifiers.value"] = q_vals if q_vals else np.nan

        # endX/endY típicos: 140/141
        row["endX"] = _coerce_value(qdict.get(140))
        row["endY"] = _coerce_value(qdict.get(141))

        base_rows.append(row)

    df = pd.DataFrame(base_rows)

    if qual_pivot:
        pivot_df = pd.DataFrame.from_dict(qual_pivot, orient="index")
        pivot_df.index.name = "eventId"
        pivot_df = pivot_df.reset_index()
        df = df.merge(pivot_df, on="eventId", how="left")

    return df


def align_to_template(df: pd.DataFrame, template_csv_path: str) -> pd.DataFrame:
    tmpl = pd.read_csv(template_csv_path, nrows=1)
    template_cols = list(tmpl.columns)

    # union de columnas preservando orden del template
    extra = [c for c in df.columns if c not in template_cols]
    all_cols = template_cols + extra

    # reindex: columnas faltantes -> NaN
    return df.reindex(columns=all_cols)


def convert(
    json_path: str,
    out_csv_path: str,
    template_csv_path: Optional[str] = None,
    qualifier_map_csv: Optional[str] = None,
) -> pd.DataFrame:
    text = Path(json_path).read_text(encoding="utf-8", errors="ignore")
    obj = _parse_json_or_jsonp(text)
    qmap = load_qualifier_map(qualifier_map_csv)
    df = build_event_df(obj, qualifier_name_map=qmap)

    if template_csv_path:
        df = align_to_template(df, template_csv_path)

    Path(out_csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv_path, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Ruta al .json descargado desde DevTools")
    ap.add_argument("--out", required=True, help="Ruta del CSV de salida")
    ap.add_argument("--template", default=None, help="CSV plantilla (opcional) para clonar columnas/orden")
    ap.add_argument("--qualifier-map", default=None, help="CSV con mapping qualifierId->name (opcional)")
    args = ap.parse_args()

    convert(args.json, args.out, template_csv_path=args.template, qualifier_map_csv=args.qualifier_map)


if __name__ == "__main__":
    main()
