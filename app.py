import asyncio
import tempfile
from pathlib import Path

import pandas as pd
from shiny import App, reactive, render, ui

# Importamos tu convertidor y helpers del pipeline (sin subprocess)
from eventing2csv_like import convert as convert_like_model
from run_eventing_pipeline import (
    build_type_map,
    build_qualifier_map,
    rename_q_columns,
    ensure_model_shape,
    make_short_name,
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR / "eventing-marsevsbrest.json-2025-11-12.csv"

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_file("json_file", "JSON/JSONP del partido", accept=[".json", ".txt"], multiple=False),
        ui.input_file("template_csv", "CSV plantilla (opcional)", accept=[".csv"], multiple=False),
        ui.input_file("qualmap_csv", "qualifier_map.csv (opcional)", accept=[".csv"], multiple=False),
        ui.hr(),
        ui.input_task_button("procesar", "Procesar", label_busy="Procesando..."),
        ui.hr(),
        ui.download_button("download_csv", "Descargar CSV"),
        ui.hr(),
        ui.output_text_verbatim("status"),
        width=320,
    ),
    ui.panel_main(
        ui.h2("eventing2csv (Python) — StatsPerform / Scoresway"),
        ui.p("Subí el JSON (matchevents) descargado manualmente desde DevTools."),
        ui.h4("Preview (primeras 30 filas)"),
        ui.output_data_frame("preview"),
        ui.h4("Errores (si los hay)"),
        ui.output_text_verbatim("errors"),
    ),
)


def _save_upload_to_tmp(upload_info, suffix: str) -> Path:
    """Guarda el archivo subido en un temp y devuelve path."""
    if not upload_info:
        raise ValueError("No se subió archivo.")
    # Shiny entrega una lista con dicts
    info = upload_info[0]
    src_path = Path(info["datapath"])
    tmp_dir = Path(tempfile.mkdtemp(prefix="eventing2csv_"))
    dst = tmp_dir / f"upload{suffix}"
    dst.write_bytes(src_path.read_bytes())
    return dst


def _process_sync(json_path: Path, template_path: Path | None, qualmap_path: Path | None) -> pd.DataFrame:
    """Pipeline completo en modo sincrónico (lo corremos en thread)."""
    if template_path is None:
        # Si no mandan plantilla, usamos la default del bundle
        template_path = DEFAULT_MODEL

    if not template_path.exists():
        raise FileNotFoundError(f"No encuentro el CSV modelo/plantilla: {template_path}")

    # 1) Crear CSV intermedio like-model (mismo shape que template)
    tmp_out = json_path.with_suffix("").with_name(json_path.stem + "_like_model.csv")
    convert_like_model(
        str(json_path),
        str(tmp_out),
        template_csv_path=str(template_path),
        qualifier_map_csv=str(qualmap_path) if qualmap_path else None,
    )

    df = pd.read_csv(tmp_out, low_memory=False)
    model = pd.read_csv(template_path, low_memory=False)
    model_cols = list(model.columns)

    # 2) typeId -> type usando modelo
    if "typeId" in df.columns and "type" in df.columns:
        type_map = build_type_map(model)
        df["typeId"] = pd.to_numeric(df["typeId"], errors="coerce")
        df["type"] = df.apply(lambda r: type_map.get(r["typeId"], r["type"]), axis=1)

    # 3) renombrar type_value_Q### -> type_value_<DisplayName>
    qmap = build_qualifier_map(df)
    df, _ = rename_q_columns(df, qmap)

    # 4) shortName si el modelo lo tiene
    if "shortName" in model_cols:
        if "shortName" not in df.columns:
            df["shortName"] = df.get("playerName", pd.Series([""] * len(df))).apply(make_short_name)
        else:
            mask = df["shortName"].isna() | (df["shortName"].astype(str).str.strip() == "")
            if "playerName" in df.columns:
                df.loc[mask, "shortName"] = df.loc[mask, "playerName"].apply(make_short_name)

    # 5) Forzar columnas/orden idénticos al modelo
    df = ensure_model_shape(df, model_cols)

    return df


def server(input, output, session):
    df_val = reactive.Value(None)
    err_val = reactive.Value("")

    # ExtendedTask: no bloquea la app mientras corre
    @ui.bind_task_button("procesar")
    @reactive.extended_task
    async def run_job(json_upload, template_upload, qualmap_upload):
        # Copiamos uploads a archivos temporales para procesar
        json_path = _save_upload_to_tmp(json_upload, suffix=".json")

        template_path = None
        if template_upload:
            template_path = _save_upload_to_tmp(template_upload, suffix=".csv")

        qualmap_path = None
        if qualmap_upload:
            qualmap_path = _save_upload_to_tmp(qualmap_upload, suffix=".csv")

        # Ejecutar el pipeline en un thread (CPU/IO sin bloquear loop)
        df = await asyncio.to_thread(_process_sync, json_path, template_path, qualmap_path)
        return df

    # Cuando se hace click en Procesar, invocamos la tarea
    @reactive.effect
    def _kickoff():
        if input.procesar() == 0:
            return
        err_val.set("")
        df_val.set(None)

        if not input.json_file():
            err_val.set("⚠️ Subí un JSON/JSONP primero.")
            return

        # invoke dispara la tarea con los inputs ya “congelados”
        run_job.invoke(input.json_file(), input.template_csv(), input.qualmap_csv())

    # Cuando termina, guardamos el df; si falla, guardamos error
    @reactive.effect
    def _collect_result():
        try:
            df = run_job.result()
        except Exception as e:
            # Si está corriendo, Shiny maneja el estado "in progress"
            # Si es un error real, cae acá y lo mostramos
            err_val.set(str(e))
            return
        if df is not None:
            df_val.set(df)

    @render.text
    def status():
        df = df_val.get()
        if df is None:
            if err_val.get():
                return "Estado: error"
            return "Estado: esperando / procesando..."
        return f"Estado: listo ✅ | filas={len(df)} | columnas={len(df.columns)}"

    @render.text
    def errors():
        return err_val.get()

    @render.data_frame
    def preview():
        df = df_val.get()
        if df is None:
            # Nada para mostrar todavía
            return pd.DataFrame()
        return df.head(30)

    @render.download(filename=lambda: "eventing_final.csv")
    def download_csv():
        df = df_val.get()
        if df is None:
            # Shiny espera bytes/str; si no hay df, devolvemos vacío
            yield ""
            return
        yield df.to_csv(index=False)


app = App(app_ui, server)
