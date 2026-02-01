import argparse
import ast
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd


# -------------------------
# Helpers para nombres (slug / pretty)
# -------------------------
def _slug(s: str) -> str:
    s = str(s or "").strip().lower()
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"[^a-z0-9\-]+", "", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s or "unknown"


def _pretty(s: str) -> str:
    """Nombre 'lindo' para filename: Ligue_1, Paris_Saint-Germain, etc."""
    s = str(s or "").strip()
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_\-]+", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _load_json_maybe_jsonp(path: Path):
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    # JSONP típico: callback({...});
    if raw and raw[0] != "{":
        i = raw.find("{")
        j = raw.rfind("}")
        if i != -1 and j != -1 and j > i:
            raw = raw[i : j + 1]
    return json.loads(raw)


def _walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def extract_match_context(json_path: Path) -> dict:
    """Intenta extraer competition/season/round/home/away/matchId del JSON."""
    data = _load_json_maybe_jsonp(json_path)
    ctx = {"competition": None, "season": None, "round": None, "home": None, "away": None, "matchId": None}

    # matchId: probamos encontrar alguno razonable
    for d in _walk(data):
        for k in ["matchId", "id"]:
            if k in d and isinstance(d[k], (int, str)):
                val = str(d[k])
                if val.isdigit() and len(val) >= 6:
                    ctx["matchId"] = val
                    break

    # competition / season / round
    for d in _walk(data):
        if not ctx["competition"]:
            for k in ["competition", "competitionName", "tournament", "tournamentName"]:
                if k in d and isinstance(d[k], str) and d[k].strip():
                    ctx["competition"] = d[k].strip()
                    break
        if not ctx["season"]:
            for k in ["season", "seasonName"]:
                if k in d and isinstance(d[k], str) and d[k].strip():
                    ctx["season"] = d[k].strip()
                    break
        if ctx["round"] is None:
            for k in ["matchday", "round", "roundNumber", "gameweek", "week"]:
                if k in d:
                    ctx["round"] = d[k]
                    break

    # home / away (muchas variantes)
    for d in _walk(data):
        if not ctx["home"] and "homeTeamName" in d and isinstance(d["homeTeamName"], str) and d["homeTeamName"].strip():
            ctx["home"] = d["homeTeamName"].strip()
        if not ctx["away"] and "awayTeamName" in d and isinstance(d["awayTeamName"], str) and d["awayTeamName"].strip():
            ctx["away"] = d["awayTeamName"].strip()

        # contestant list (position=home/away)
        if "contestant" in d and isinstance(d["contestant"], list):
            for c in d["contestant"]:
                if not isinstance(c, dict):
                    continue
                pos = str(c.get("position", "")).lower()
                name = c.get("name") or c.get("officialName") or c.get("shortName")
                if isinstance(name, str) and name.strip():
                    if pos == "home" and not ctx["home"]:
                        ctx["home"] = name.strip()
                    if pos == "away" and not ctx["away"]:
                        ctx["away"] = name.strip()

        # homeTeam / awayTeam objects
        if "homeTeam" in d and isinstance(d["homeTeam"], dict) and not ctx["home"]:
            name = d["homeTeam"].get("name") or d["homeTeam"].get("officialName")
            if isinstance(name, str) and name.strip():
                ctx["home"] = name.strip()
        if "awayTeam" in d and isinstance(d["awayTeam"], dict) and not ctx["away"]:
            name = d["awayTeam"].get("name") or d["awayTeam"].get("officialName")
            if isinstance(name, str) and name.strip():
                ctx["away"] = name.strip()

    return ctx


def infer_output_name(df: pd.DataFrame, ctx: dict) -> str:
    """
    Formato:
      <competition>_J<round>_<home>_vs_<away>_<matchId>.csv
    Si no hay round => sin Jxx
    Si no hay nombres en df => usa ctx del JSON
    """
    # competition
    comp = None
    if "competition" in df.columns and df["competition"].notna().any():
        comp = df["competition"].dropna().astype(str).iloc[0]
    comp = comp or ctx.get("competition") or "competition"

    # round/jornada
    rnd = None
    for col in ["matchday", "gameweek", "round", "roundNumber", "week"]:
        if col in df.columns and df[col].notna().any():
            rnd = df[col].dropna().astype(str).iloc[0]
            break
    rnd = rnd or ctx.get("round")
    jtag = None
    if rnd is not None:
        try:
            jtag = f"J{int(float(rnd))}"
        except Exception:
            pass

    # home/away
    home = None
    away = None
    if "homeTeamName" in df.columns and df["homeTeamName"].notna().any():
        home = df["homeTeamName"].dropna().astype(str).iloc[0]
    if "awayTeamName" in df.columns and df["awayTeamName"].notna().any():
        away = df["awayTeamName"].dropna().astype(str).iloc[0]
    home = home or ctx.get("home") or "home"
    away = away or ctx.get("away") or "away"

    # matchId
    mid = None
    if "matchId" in df.columns and df["matchId"].notna().any():
        mid = str(df["matchId"].dropna().astype(str).iloc[0])
    mid = mid or ctx.get("matchId")

    parts = []
    parts.append(_pretty(comp))
    if jtag:
        parts.append(_pretty(jtag))
    parts.append(f"{_pretty(home)}_vs_{_pretty(away)}")
    

    return "_".join([p for p in parts if p]) + ".csv"


# -------------------------
# Parse helpers para qualifiers
# -------------------------
def parse_list_ids(x):
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, list):
            out = []
            for a in v:
                try:
                    out.append(int(a))
                except Exception:
                    pass
            return out
    except Exception:
        pass
    nums = re.findall(r"\d+", s)
    return [int(n) for n in nums] if nums else []


def parse_list_str(x):
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, list):
            return [str(a).strip() for a in v if str(a).strip()]
    except Exception:
        pass
    parts = re.split(r"\s*\|\s*|\s*,\s*", s)
    return [p.strip() for p in parts if p.strip()]


def clean_colname(name: str) -> str:
    s = str(name).strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s-]", "", s)
    return s.strip()


def make_short_name(full_name: str) -> str:
    if not isinstance(full_name, str):
        return ""
    n = full_name.strip()
    if not n:
        return ""
    parts = n.split()
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0][0]}. {parts[-1]}"


def build_type_map(model: pd.DataFrame) -> dict:
    model = model.copy()
    model["typeId"] = pd.to_numeric(model.get("typeId"), errors="coerce")
    model = model.dropna(subset=["typeId", "type"])
    return (
        model.groupby("typeId")["type"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
TYPEID_OVERRIDES = {
    5:  "Out",                        # balón fuera (throw-in / goal kick, no córner)
    43: "DeletedEvent",               # evento borrado/corrección
    56: "ShieldBallOpp",              # proteger balón para que salga
    57: "FoulThrowIn",                # saque de banda mal ejecutado
    65: "ContentiousRefereeDecision", # decisión arbitral polémica
    70: "InjuryTimeAnnouncement",     # anuncio de tiempo añadido
    68: "DeletedEvent",               # en tu feed lo ves como acciones nulas/corregidas -> lo tratamos como borrado
    80: "GoalkeeperRestart",      # arquero controla/ataja y reinicia jugando
    81: "DroppedBallRestart",     # bote a tierra / restart por decisión arbitral
    83: "FailedDefensiveAction",  # intento defensivo sin posesión clara (tackle/recepción fallida)
}


def build_qualifier_map(df: pd.DataFrame) -> dict:
    ids_col = "qualifiers.type.value"
    names_col = "qualifiers.type.displayName"
    if ids_col not in df.columns or names_col not in df.columns:
        return {}

    qid_to_name = {}
    for ids_raw, names_raw in zip(df[ids_col], df[names_col]):
        ids = parse_list_ids(ids_raw)
        names = parse_list_str(names_raw)
        for qid, nm in zip(ids, names):
            if isinstance(qid, int) and nm:
                if qid not in qid_to_name:
                    qid_to_name[qid] = nm
    return qid_to_name


def rename_q_columns(df: pd.DataFrame, qid_to_name: dict):
    rename = {}
    for c in df.columns:
        m = re.fullmatch(r"type_value_Q(\d+)", c)
        if not m:
            continue
        qid = int(m.group(1))
        if qid in qid_to_name:
            new = "type_value_" + clean_colname(qid_to_name[qid])
            if new in df.columns or new in rename.values():
                new = f"{new}_Q{qid}"
            rename[c] = new
    out = df.rename(columns=rename)
    return out, len(rename)


def ensure_model_shape(df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    for c in model_cols:
        if c not in df.columns:
            df[c] = pd.NA
    return df[model_cols]


# -------------------------
# MAIN
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Archivo JSON/JSONP bajado de Scoresway")
    ap.add_argument("--model", required=True, help="CSV modelo (eventing2csv) para columnas/orden y mapping de typeId")
    ap.add_argument("--out", default=None, help="Salida final CSV (opcional)")
    ap.add_argument("--keep-intermediate", action="store_true", help="No borra el CSV intermedio")
    args = ap.parse_args()

    json_path = Path(args.json)
    model_path = Path(args.model)

    if not json_path.exists():
        raise FileNotFoundError(f"No existe JSON: {json_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"No existe modelo: {model_path}")

    # Extraer contexto del JSON (para nombres de equipos/jornada si faltan en df)
    ctx = extract_match_context(json_path)

    # Intermedio (en la misma carpeta del json)
    intermediate = json_path.parent / f"{json_path.stem}_like_model.csv"

    # 1) Llamar al convertidor base (usa template=model)
    cmd = [
        sys.executable,
        "eventing2csv_like.py",
        "--json", str(json_path),
        "--out", str(intermediate),
        "--template", str(model_path),
    ]
    print(">> Ejecutando:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # 2) Cargar intermedio y modelo
    df = pd.read_csv(intermediate, low_memory=False)
    model = pd.read_csv(model_path, low_memory=False)
    model_cols = list(model.columns)

    # 3) Mapear typeId -> type usando el modelo + overrides fijos
    if "typeId" in df.columns and "type" in df.columns:
        type_map_raw = build_type_map(model)

        # normalizar keys (5.0 -> 5) para que matchee con int(tid)
        type_map = {}
        for k, v in type_map_raw.items():
            try:
                type_map[int(float(k))] = v
            except Exception:
                pass

        df["typeId"] = pd.to_numeric(df["typeId"], errors="coerce")

        before = df["type"].astype(str).str.startswith("type_").sum()

        def _map_type(row):
            tid = row["typeId"]
            if pd.isna(tid):
                return row["type"]
            tid = int(tid)

            # prioridad: overrides confirmados -> modelo -> lo que ya venía
            if tid in TYPEID_OVERRIDES:
                return TYPEID_OVERRIDES[tid]
            return type_map.get(tid, row["type"])

        df["type"] = df.apply(_map_type, axis=1)

        after = df["type"].astype(str).str.startswith("type_").sum()
        print(f">> type_ pendientes: {before} -> {after}")

        # opcional recomendado: filtrar eventos de corrección/borrado
        df = df[df["type"] != "DeletedEvent"].copy()



    # 4) Renombrar type_value_Q### usando displayName
    qmap = build_qualifier_map(df)
    df, renamed_n = rename_q_columns(df, qmap)
    print(f">> Renombradas: {renamed_n}")

    # 5) shortName si el modelo la tiene
    if "shortName" in model_cols:
        if "shortName" not in df.columns:
            df["shortName"] = df.get("playerName", pd.Series([""] * len(df))).apply(make_short_name)
        else:
            mask = df["shortName"].isna() | (df["shortName"].astype(str).str.strip() == "")
            if "playerName" in df.columns:
                df.loc[mask, "shortName"] = df.loc[mask, "playerName"].apply(make_short_name)

    # 6) Forzar shape/orden del modelo
    df = ensure_model_shape(df, model_cols)

    # 7) Definir nombre de salida
    out_path = args.out
    if out_path is None:
        out_path = infer_output_name(df, ctx)
    out_path = Path(out_path)

    # 8) Guardar final
    df.to_csv(out_path, index=False)
    print(f">> OK: {out_path}")

    # 9) Limpiar intermedio
    if not args.keep_intermediate:
        try:
            intermediate.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
