import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_list_ids(x):
    """Parsea una celda que puede contener una lista (JSON/lista) de IDs o una string con IDs."""
    if pd.isna(x):
        return []
    s = str(x).strip()
    if not s:
        return []
    # Intento: lista literal tipo [1,2,3]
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
    # Fallback: extraer números de la string
    nums = re.findall(r"\d+", s)
    return [int(n) for n in nums] if nums else []


def parse_list_str(x):
    """Parsea una celda que puede contener lista de strings o string separada por | o ,"""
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
    # separadores comunes
    parts = re.split(r"\s*\|\s*|\s*,\s*", s)
    return [p.strip() for p in parts if p.strip()]


def clean_colname(name: str) -> str:
    """Limpia displayName para usarlo como nombre de columna sin romper CSV."""
    s = str(name).strip()
    s = re.sub(r"\s+", " ", s)
    # quitar símbolos raros, pero mantener letras, números, espacios, guiones y underscores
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
    # elegir el "type" más frecuente por typeId
    return (
        model.groupby("typeId")["type"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )


def build_qualifier_map(df: pd.DataFrame) -> dict:
    """Construye qid -> displayName a partir de columnas raw qualifiers.* si existen."""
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


def rename_q_columns(df: pd.DataFrame, qid_to_name: dict) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        m = re.fullmatch(r"type_value_Q(\d+)", c)
        if not m:
            continue
        qid = int(m.group(1))
        if qid in qid_to_name:
            new = "type_value_" + clean_colname(qid_to_name[qid])
            # si colisiona, desambiguar
            if new in df.columns or new in rename.values():
                new = f"{new}_Q{qid}"
            rename[c] = new
    out = df.rename(columns=rename)
    return out, len(rename)


def ensure_model_shape(df: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """Asegura que existan todas las columnas del modelo y las ordena igual."""
    for c in model_cols:
        if c not in df.columns:
            df[c] = pd.NA
    return df[model_cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Archivo JSON/JSONP bajado de Scoresway")
    ap.add_argument(
        "--model",
        required=True,
        help="CSV modelo (eventing2csv) para columnas/orden y mapping de typeId",
    )
    ap.add_argument("--out", default=None, help="Salida final CSV")
    ap.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="No borra el CSV intermedio",
    )
    args = ap.parse_args()

    json_path = Path(args.json)
    model_path = Path(args.model)

    if not json_path.exists():
        raise FileNotFoundError(f"No existe JSON: {json_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"No existe modelo: {model_path}")

    out_path = Path(args.out) if args.out else json_path.with_suffix("").with_name(json_path.stem + "_final.csv")
    intermediate = json_path.with_suffix("").with_name(json_path.stem + "_like_model.csv")

    # 1) Llamar al convertidor base (usa template=model)
    cmd = [
        sys.executable,
        "eventing2csv_like.py",
        "--json",
        str(json_path),
        "--out",
        str(intermediate),
        "--template",
        str(model_path),
    ]
    print(">> Ejecutando:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # 2) Cargar intermedio y modelo
    df = pd.read_csv(intermediate, low_memory=False)
    model = pd.read_csv(model_path, low_memory=False)
    model_cols = list(model.columns)

    # 3) Mapear typeId -> type usando el modelo (elimina type_44, type_61, etc.)
    if "typeId" in df.columns and "type" in df.columns:
        type_map = build_type_map(model)
        df["typeId"] = pd.to_numeric(df["typeId"], errors="coerce")
        before = df["type"].astype(str).str.startswith("type_").sum()
        df["type"] = df.apply(lambda r: type_map.get(r["typeId"], r["type"]), axis=1)
        after = df["type"].astype(str).str.startswith("type_").sum()
        print(f">> type_ pendientes: {before} -> {after}")

    # 4) Renombrar type_value_Q### usando displayName de qualifiers
    qmap = build_qualifier_map(df)
    df, renamed_n = rename_q_columns(df, qmap)
    print(f">> Renombradas: {renamed_n}")

    # 5) shortName (si el modelo la tiene)
    if "shortName" in model_cols:
        if "shortName" not in df.columns:
            df["shortName"] = df.get("playerName", pd.Series([""] * len(df))).apply(make_short_name)
        else:
            # completar vacíos
            mask = df["shortName"].isna() | (df["shortName"].astype(str).str.strip() == "")
            if "playerName" in df.columns:
                df.loc[mask, "shortName"] = df.loc[mask, "playerName"].apply(make_short_name)

    # 6) Forzar shape/orden del modelo
    df = ensure_model_shape(df, model_cols)

    # 7) Guardar final
    df.to_csv(out_path, index=False)
    print(f">> OK: {out_path}")

    # 8) Limpiar intermedio
    if not args.keep_intermediate:
        try:
            intermediate.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()