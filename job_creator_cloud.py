import os
import json
import math
from datetime import datetime
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import streamlit as st
import smtplib
from email.message import EmailMessage
from shapely.geometry import Point, shape

import folium
from folium.plugins import MarkerCluster, Draw
from streamlit_folium import st_folium

# ──────────────────────────────────────────────────────────────
# CONFIG (Cloud + Local Friendly)
# ──────────────────────────────────────────────────────────────

# Base directory of this script (works both locally and on Streamlit Cloud)
BASE_DIR = Path(__file__).parent.resolve()

# Parquet path: by default, expect the file to live next to this script.
# You can override via the DEFAULT_PARQUET env var if needed.
DEFAULT_PARQUET = os.getenv(
    "DEFAULT_PARQUET",
    str(BASE_DIR / "precomputed_nested.parquet"),
)

# Where jobs are written for the processor to consume.
# In the cloud, this is inside the app directory; locally, you can override
# via JOBS_ROOT env var to point to your existing jobs folder.
JOBS_ROOT = Path(os.getenv("JOBS_ROOT", BASE_DIR / "jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

# Hint for where the processor is expected to drop final bundles (for metadata only).
# This is NOT used by the cloud app directly, but kept for compatibility with your
# existing job viewer / processor.
OUTPUT_HINT_DIR = os.getenv(
    "OUTPUT_HINT_DIR",
    str(BASE_DIR / "output"),
)

# Template inside repo for cloud deployment (DOCX file committed to the repo).
REPO_TEMPLATE = Path(
    os.getenv("REPO_TEMPLATE", BASE_DIR / "LocalTermites_template.docx")
)


def _load_email_config() -> dict:
    """
    Load email configuration.

    Priority:
    1. Streamlit secrets: [smtp] section
    2. Local email_config.json file next to this script (for local runs)

    If nothing is configured, return {} and email will be silently skipped.
    """
    cfg: dict = {}

    # Try Streamlit secrets first (for cloud)
    try:
        if "smtp" in st.secrets:
            smtp_cfg = st.secrets["smtp"]
            cfg.update(
                {
                    "smtp_host": smtp_cfg.get("host", "smtp.gmail.com"),
                    "smtp_port": int(smtp_cfg.get("port", 465)),
                    "smtp_user": smtp_cfg.get("user"),
                    "smtp_pass": smtp_cfg.get("pass"),
                    "from_email": smtp_cfg.get("from_email", smtp_cfg.get("user")),
                    "admin_email": smtp_cfg.get("admin_email", "termitelinx@gmail.com"),
                }
            )
    except Exception:
        # If secrets not available, ignore
        pass

    # Fallback: local JSON file (for local developer runs)
    json_path = BASE_DIR / "email_config.json"
    if json_path.is_file():
        try:
            file_cfg = json.loads(json_path.read_text(encoding="utf-8"))
            # Only overwrite keys that aren't already set
            for k, v in file_cfg.items():
                if v and k not in cfg:
                    cfg[k] = v
        except Exception:
            pass

    return cfg

def send_admin_notification_email(job_meta: dict, zip_bytes=None, zip_filename=None):
    """Send a notification to the admin (you) when a new job is submitted.
    Optionally attach a ZIP package with the job files.
    """
    cfg = _load_email_config()
    smtp_host = cfg.get("smtp_host", "smtp.gmail.com")
    smtp_port = int(cfg.get("smtp_port", 465))
    smtp_user = cfg.get("smtp_user")
    smtp_pass = cfg.get("smtp_pass")
    from_email = cfg.get("from_email", smtp_user)
    admin_email = cfg.get("admin_email", "termitelinx@gmail.com")

    # If not configured properly, do nothing
    if not (smtp_user and smtp_pass and from_email and admin_email):
        return

    job_id = job_meta.get("job_id", "unknown")
    n_letters = job_meta.get("n_letters", 0)
    radius_ft = job_meta.get("radius_ft", 200)
    notify_email = job_meta.get("notify_email", "")
    sponsor = job_meta.get("sponsor", {})

    subject = f"[TermiteLinx] New Letter Job Submitted: {job_id}"

    lines = [
        "A new letter job has been submitted from the contractor portal.",
        "",
        f"Job ID: {job_id}",
        f"Notification Email: {notify_email}",
        f"Radius: {radius_ft} ft",
        f"Intended Letters: {n_letters}",
    ]
    if sponsor:
        sponsor_company = (
            sponsor.get("company")
            or sponsor.get("sponsor_company")
            or ""
        )
        if sponsor_company:
            lines.append(f"Sponsor: {sponsor_company}")
    lines.extend(
        [
            "",
            "The job files are attached as a ZIP package.",
            "Download/unzip them into your local TermiteLinx job processor's `jobs` directory and run the processor.",
        ]
    )

    body = "\n".join(lines)

    msg = EmailMessage()
    msg["From"] = from_email
    msg["To"] = admin_email
    msg["Subject"] = subject
    msg.set_content(body)

    # Optional ZIP attachment (for you, not contractors)
    if zip_bytes:
        msg.add_attachment(
            zip_bytes,
            maintype="application",
            subtype="zip",
            filename=zip_filename or "termitelinx_job_package.zip",
        )

    try:
        with smtplib.SMTP_SSL(smtp_host, smtp_port) as smtp:
            smtp.login(smtp_user, smtp_pass)
            smtp.send_message(msg)
    except Exception:
        # Fail soft; the Streamlit app should not crash if email fails
        pass

# Auto-expansion / override tuning
MIN_LETTERS_TARGET = 250
POLY_EXPANSION_STEP_FT = 100
POLY_MAX_EXPANSIONS = 5
FT_TO_DEG = 1.0 / 364000.0  # ~1 deg lat ~= 364,000 ft


st.set_page_config(
    page_title="Termitas Nested Neighbor Letter Tool",
    layout="wide",
)

st.title("📬 LocalTermites Nested Neighbor Letter Tool")

# ──────────────────────────────────────────────────────────────
# Utility functions
# ──────────────────────────────────────────────────────────────


def load_parquet(path_str: str):
    """Load the precomputed nested neighbors parquet."""
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Parquet file does not exist: {path_str}")
    df = pd.read_parquet(p)
    meta = {}
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)
    return df, meta


def infer_radii(meta, nested_df: pd.DataFrame):
    """Try to infer neighbor radii from metadata or column names."""
    radii = set()
    if meta and isinstance(meta, dict):
        rlist = meta.get("radii_ft")
        if rlist:
            return rlist
    for c in nested_df.columns:
        if c.startswith("neighbors_"):
            try:
                r = int(c.split("_", 1)[1])
                radii.add(r)
            except Exception:
                pass
    if not radii:
        radii = {200}
    return sorted(radii)


def flatten_neighbors_row(row, radius_col="neighbors_200"):
    """
    Safely flatten neighbors list, regardless of whether the stored object
    is a Python list, NumPy array, or something else.
    """

    raw = row.get(radius_col)

    # --- Normalize input into a list of dicts ---
    if isinstance(raw, list):
        neighbors = raw
    elif isinstance(raw, np.ndarray):
        # Convert numpy array to Python list
        neighbors = raw.tolist()
    elif raw is None or (isinstance(raw, float) and np.isnan(raw)):
        neighbors = []
    else:
        # Unexpected type (string? scalar?) → treat as empty
        neighbors = []

    out = []
    for n in neighbors:
        if not isinstance(n, dict):
            # In case bad data appears
            continue

        d = dict(n)

        # Carry center_* fields
        d["center_OBJECTID"] = row["OBJECTID"]
        d["center_FullAddress"] = row["FullAddress"]
        d["center_City"] = row["City"]
        d["center_Post_Code"] = row["Post_Code"]
        d["center_Latitude"] = row["Latitude"]
        d["center_Longitude"] = row["Longitude"]
        d["center_inspection_date"] = row.get("most recent inspection", None)
        d["center_inspection_count"] = row.get("# of inspections", None)
        d["center_risk_score"] = row.get("risk_score", None)
        d["center_risk_level"] = row.get("risk_level", None)

        out.append(d)

    return out


def compute_distance_ft(center_lat, center_lon, n_lat, n_lon):
    """Haversine distance in feet between center and neighbor."""
    try:
        if (
            center_lat is None
            or center_lon is None
            or n_lat is None
            or n_lon is None
        ):
            return np.nan
        R = 6371000.0  # meters
        phi1 = math.radians(float(center_lat))
        phi2 = math.radians(float(n_lat))
        dphi = math.radians(float(n_lat) - float(center_lat))
        dlmb = math.radians(float(n_lon) - float(center_lon))
        a = (
            math.sin(dphi / 2.0) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2.0) ** 2
        )
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        dist_m = R * c
        dist_ft = dist_m * 3.28084
        return round(dist_ft)
    except Exception:
        return np.nan


def is_valid_email(email: str) -> bool:
    """Very simple email validation."""
    if not email:
        return False
    email = email.strip()
    if "@" not in email or "." not in email.split("@")[-1]:
        return False
    return True


def build_ctx(flat_row, sponsor):
    """
    Build a sample templating context dict (for debugging only).
    This mirrors what your job_processor uses for letter templating.
    """
    d = dict(flat_row)

    # Neighbor address fields
    d["neighbor_FullAddress"] = d.get("neighbor_FullAddress", d.get("FullAddress", ""))
    d["neighbor_City"] = d.get("neighbor_City", d.get("City", ""))
    d["neighbor_Post_Code"] = d.get("neighbor_Post_Code", d.get("Post_Code", ""))
    d["neighbor_risk_level"] = d.get("neighbor_risk_level", d.get("risk_level", ""))

    # Sponsor info
    d["sponsor_company"] = sponsor.get("company", "")
    d["sponsor_website"] = sponsor.get("website", "")
    d["sponsor_phone"] = sponsor.get("phone", "")
    d["sponsor_email"] = sponsor.get("email", "")

    return d


# ──────────────────────────────────────────────────────────────
# Step 1 (hidden) · Load precomputed nested neighbor parquet
# ──────────────────────────────────────────────────────────────

try:
    nested_df, meta = load_parquet(DEFAULT_PARQUET)
except Exception as e:
    st.error(
        "Failed to load nested neighbors Parquet.\n\n"
        f"Expected at: `{DEFAULT_PARQUET}`\n\n"
        "Make sure `precomputed_nested.parquet` is in the same folder as this script "
        "or set the DEFAULT_PARQUET environment variable."
    )
    st.stop()

# Add parsed inspection date
nested_df["inspection_dt"] = pd.to_datetime(
    nested_df["most recent inspection"], errors="coerce"
)


def build_neighbors_for_polygon(poly_shape, filtered_centers, radius_ft, radius_col="neighbors_200"):
    """Recompute deduped neighbors for a given polygon shape."""
    import pandas as _pd

    centers_mask = filtered_centers.apply(
        lambda r: poly_shape.contains(Point(r["Longitude"], r["Latitude"])), axis=1
    )
    centers_local = filtered_centers.loc[centers_mask].copy()
    if centers_local.empty:
        return centers_local, _pd.DataFrame()

    flat_neighbors = []
    for _, row in centers_local.iterrows():
        flat_neighbors.extend(flatten_neighbors_row(row, radius_col=radius_col))

    neighbors_df = _pd.DataFrame(flat_neighbors)
    if neighbors_df.empty:
        return centers_local, neighbors_df

    # Basic neighbor identity fields
    neighbors_df["neighbor_FullAddress"] = neighbors_df.get(
        "neighbor_FullAddress", neighbors_df.get("FullAddress", "")
    )
    neighbors_df["neighbor_City"] = neighbors_df.get(
        "neighbor_City", neighbors_df.get("City", "")
    )
    neighbors_df["neighbor_Post_Code"] = neighbors_df.get(
        "neighbor_Post_Code", neighbors_df.get("Post_Code", "")
    )

    # Set radius
    neighbors_df["radius_ft"] = radius_ft

    # Neighbor inspection fields from nested dict
    neighbors_df["neighbor_inspection_date"] = neighbors_df.get("most recent inspection")
    neighbors_df["neighbor_inspection_count"] = neighbors_df.get("# of inspections")

    # Neighbor risk level
    neighbors_df["neighbor_risk_level"] = neighbors_df.get("risk_level")

    # Compute distance_ft column (numeric)
    neighbors_df["distance_ft"] = neighbors_df.apply(
        lambda r: compute_distance_ft(
            r.get("center_Latitude"),
            r.get("center_Longitude"),
            r.get("lat"),
            r.get("lon"),
        ),
        axis=1,
    )

    # Apply user-selected radius AFTER distance calculation
    neighbors_df = neighbors_df[
        neighbors_df["distance_ft"].notna()
        & (neighbors_df["distance_ft"] <= radius_ft)
    ].copy()

    # Stable neighbor_key for deduping
    neighbors_df["neighbor_key"] = (
        neighbors_df["neighbor_FullAddress"].astype(str).str.strip()
        + " | "
        + neighbors_df["neighbor_Post_Code"].astype(str).str.strip()
    )

    def _distance_sort_value(v):
        if v == "" or _pd.isna(v):
            return 10**9
        try:
            return int(v)
        except Exception:
            return 10**9

    neighbors_df["_dist_sort"] = neighbors_df["distance_ft"].apply(_distance_sort_value)
    neighbors_df = neighbors_df.sort_values(["neighbor_key", "_dist_sort"]).drop_duplicates(
        subset="neighbor_key", keep="first"
    )
    neighbors_df.drop(columns=["_dist_sort"], inplace=True)

    return centers_local, neighbors_df


# ──────────────────────────────────────────────────────────────
# Step 2 · Draw a Boundary & Filter
# ──────────────────────────────────────────────────────────────

st.markdown("### Step 1 · Draw Boundary & Choose Filters")

valid_dates = nested_df["inspection_dt"].dropna()
if valid_dates.empty:
    st.warning("No valid inspection dates were found in the master file.")
    st.stop()

latest_date = valid_dates.max()


def first_of_month(ts):
    return ts.normalize().replace(day=1)


def months_ago(ts, n):
    year = ts.year
    month = ts.month - n
    while month <= 0:
        month += 12
        year -= 1
    return ts.normalize().replace(year=year, month=month, day=1)


first_current = first_of_month(latest_date)
first_3ago = months_ago(first_current, 3)

min_val = first_3ago
max_val = latest_date
default_min = months_ago(first_current, 1)
default_max = latest_date

st.write(
    f"Most recent inspection date in file: **{latest_date.date()}**. "
    f"Slider spans from **{first_3ago.date()}** to **{latest_date.date()}**."
)

date_range = st.slider(
    "Center 'most recent inspection' date range (last ~3 months)",
    min_value=min_val.to_pydatetime(),
    max_value=max_val.to_pydatetime(),
    value=(default_min.to_pydatetime(), default_max.to_pydatetime()),
    format="MM/DD/YYYY",
)
start_date, end_date = date_range

# Filter by date
mask_date = (nested_df["inspection_dt"] >= start_date) & (
    nested_df["inspection_dt"] <= end_date
)
filtered_centers = nested_df.loc[mask_date].copy()

if filtered_centers.empty:
    st.warning(
        "No inspected addresses fall within the selected date range. Adjust the slider."
    )
    st.stop()

# City filter
city_options = sorted(filtered_centers["City"].dropna().unique())
selected_cities = st.multiselect(
    "Filter by city (optional)",
    options=city_options,
    default=city_options,
)
if selected_cities:
    filtered_centers = filtered_centers[
        filtered_centers["City"].isin(selected_cities)
    ].copy()

if filtered_centers.empty:
    st.warning("No inspected addresses left after applying city filter.")
    st.stop()

# --- Radius selector ---
radius_options = [100, 150, 200]   # always offer these 3
default_radius = 200               # default selection

radius_ft = st.radio(
    "Neighbor radius (ft)",
    options=radius_options,
    index=radius_options.index(default_radius),
    horizontal=True,
)

st.write(
    f"**{len(filtered_centers):,}** inspected addresses in selected date range "
    f"({start_date.date()} – {end_date.date()})."
)

# Map for drawing polygon
st.markdown("#### Map: Draw a rectangle or polygon over inspected addresses")

min_lat, max_lat = (
    filtered_centers["Latitude"].min(),
    filtered_centers["Latitude"].max(),
)
min_lon, max_lon = (
    filtered_centers["Longitude"].min(),
    filtered_centers["Longitude"].max(),
)
center_lat = (min_lat + max_lat) / 2.0
center_lon = (min_lon + max_lon) / 2.0

m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="cartodbpositron")

cluster_layer = MarkerCluster(name="Inspections").add_to(m)
cluster_df = filtered_centers[["Latitude", "Longitude"]].dropna()
for _, r in cluster_df.iterrows():
    try:
        folium.CircleMarker(
            location=[float(r["Latitude"]), float(r["Longitude"])],
            radius=2,
            color="#d32f2f",
            fill=True,
            fill_opacity=0.7,
        ).add_to(cluster_layer)
    except Exception:
        continue

m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])

# Drawing tools
draw = Draw(
    export=False,
    position="topleft",
    draw_options={
        "polyline": False,
        "rectangle": True,
        "polygon": True,
        "circle": False,
        "circlemarker": False,
        "marker": False,
    },
    edit_options={"edit": True, "remove": True},
)

draw.add_to(m)

map_data = st_folium(m, width=1400, height=550, returned_objects=["last_active_drawing"])

geojson_polygon = None
if map_data and map_data.get("last_active_drawing"):
    feat = map_data["last_active_drawing"]
    if feat and feat.get("geometry"):
        geojson_polygon = feat["geometry"]

if geojson_polygon is None:
    st.info("Draw a rectangle or polygon on the map to proceed.")
    st.stop()

poly_shape = shape(geojson_polygon)

centers_in_poly_mask = filtered_centers.apply(
    lambda r: poly_shape.contains(Point(r["Longitude"], r["Latitude"])), axis=1
)
centers_in = filtered_centers.loc[centers_in_poly_mask].copy()

st.markdown("### Step 2 · Review Centers & Neighbor Sample")

st.write(
    f"Inspected addresses inside polygon: **{len(centers_in):,}** "
    f"(from the date & city-filtered {len(filtered_centers):,} centers)."
)

if centers_in.empty:
    st.warning("No inspected addresses inside the polygon. Adjust your boundary.")
    st.stop()

st.dataframe(
    centers_in[["FullAddress", "City", "Post_Code", "most recent inspection"]].head(25),
    use_container_width=True,
)

# ──────────────────────────────────────────────────────────────
# Flatten neighbors for chosen radius
# ──────────────────────────────────────────────────────────────

radius_col = "neighbors_200"
if radius_col not in centers_in.columns:
    st.error("This parquet does not contain 200ft neighbor data.")
    st.stop()

flat_neighbors = []
for _, row in centers_in.iterrows():
    flat_neighbors.extend(flatten_neighbors_row(row, radius_col=radius_col))

neighbors_df = pd.DataFrame(flat_neighbors)
if neighbors_df.empty:
    st.warning("No neighbors found for the selected centers and radius.")
    st.stop()

# Basic neighbor identity fields (from neighbor dict)
neighbors_df["neighbor_FullAddress"] = neighbors_df.get(
    "neighbor_FullAddress", neighbors_df.get("FullAddress", "")
)
neighbors_df["neighbor_City"] = neighbors_df.get(
    "neighbor_City", neighbors_df.get("City", "")
)
neighbors_df["neighbor_Post_Code"] = neighbors_df.get(
    "neighbor_Post_Code", neighbors_df.get("Post_Code", "")
)

# Set radius
neighbors_df["radius_ft"] = radius_ft

# Neighbor inspection fields from nested dict
neighbors_df["neighbor_inspection_date"] = neighbors_df.get("most recent inspection")
neighbors_df["neighbor_inspection_count"] = neighbors_df.get("# of inspections")

# Neighbor risk level
neighbors_df["neighbor_risk_level"] = neighbors_df.get("risk_level")

# Compute distance_ft column (numeric)
neighbors_df["distance_ft"] = neighbors_df.apply(
    lambda r: compute_distance_ft(
        r.get("center_Latitude"),
        r.get("center_Longitude"),
        r.get("lat"),
        r.get("lon"),
    ),
    axis=1,
)

# Apply user-selected radius AFTER distance calculation
neighbors_df = neighbors_df[
    neighbors_df["distance_ft"].notna()
    & (neighbors_df["distance_ft"] <= radius_ft)
].copy()

# Replace NaN with empty string; also avoid showing 0 when formatting
neighbors_df["distance_ft"] = neighbors_df["distance_ft"].apply(
    lambda v: "" if (pd.isna(v) or v == 0) else int(v)
)

# Build a stable neighbor_key for deduping (one letter per neighbor address)
neighbors_df["neighbor_key"] = (
    neighbors_df["neighbor_FullAddress"].astype(str).str.strip()
    + " | "
    + neighbors_df["neighbor_Post_Code"].astype(str).str.strip()
)



def distance_sort_value(v):
    if v == "" or pd.isna(v):
        return 10**9
    try:
        return int(v)
    except Exception:
        return 10**9


# Dedupe: if multiple centers share the same neighbor, keep the closest
neighbors_df["_dist_sort"] = neighbors_df["distance_ft"].apply(distance_sort_value)
neighbors_df = neighbors_df.sort_values(["neighbor_key", "_dist_sort"]).drop_duplicates(
    subset="neighbor_key", keep="first"
)
neighbors_df.drop(columns=["_dist_sort"], inplace=True)

st.write(
    f"Total **deduped** neighbor rows (before any max-letter override): "
    f"**{len(neighbors_df):,}**."
)

sample_preview = neighbors_df.head(10).copy()

st.markdown("#### Sample of Neighbors (limited to 10 rows)")
st.dataframe(
    sample_preview[
        [
            "center_FullAddress",
            "neighbor_FullAddress",
            "neighbor_City",
            "neighbor_Post_Code",
            "distance_ft",
            "neighbor_risk_level",
        ]
    ],
    use_container_width=True,
)

# ──────────────────────────────────────────────────────────────
# Step 3 · Sponsor & Template
# ──────────────────────────────────────────────────────────────

st.markdown("### Step 3 · Sponsor & Template")

col1, col2 = st.columns([2, 1], gap="large")

with col1:
    sponsor_company = st.text_input("Sponsor company", "Local Termites Partner")
    sponsor_website = st.text_input("Sponsor website", "https://example.com")
    sponsor_phone = st.text_input("Sponsor phone", "(555) 123-4567")
    sponsor_email = st.text_input("Sponsor email", "info@example.com")
    st.caption("After typing each field, press Enter or Tab to ensure it is saved.")

with col2:
    st.write("Template used by your offline DOCX/PDF processor:")
    if REPO_TEMPLATE.is_file():
        try:
            with REPO_TEMPLATE.open("rb") as f:
                template_bytes = f.read()
            st.download_button(
                "Download default template DOCX",
                data=template_bytes,
                file_name="LocalTermites_template.docx",
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "wordprocessingml.document"
                ),
            )
        except Exception as e:
            st.error(f"Unable to offer template download: {e}")
    else:
        st.error(
            "Template DOCX not found.\n\n"
            f"Expected at: `{REPO_TEMPLATE}`.\n\n"
            "Make sure `LocalTermites_template.docx` is committed to the repo."
        )

sponsor = dict(
    company=sponsor_company.strip(),
    website=sponsor_website.strip(),
    phone=sponsor_phone.strip(),
    email=sponsor_email.strip(),
)

# Sample context (collapsed by default)
try:
    sample = neighbors_df.iloc[0]
    ctx_prev = build_ctx(sample, sponsor)
    with st.expander("Sample Templating Context (debug view)", expanded=False):
        st.json(ctx_prev)
except Exception:
    st.info("No sample context available yet.")

# ──────────────────────────────────────────────────────────────
# Step 4 · Notification & Submit Job (Cloud-Ready)
# ──────────────────────────────────────────────────────────────

st.markdown("### Step 4 · Notification & Submit Job")

# --- Notification email + max letters input ---
notify_email = st.text_input("Email to notify when letters are ready", "")

max_letters = st.number_input(
    "Max letters to generate (0 = no limit)",
    min_value=0,
    value=0,
    step=1,
    help="Your offline processor can still cap or subset further.",
)

email_ok = is_valid_email(notify_email)
if notify_email and not email_ok:
    st.warning("Please enter a valid email address (e.g. name@example.com).")

# --- BASE NEIGHBOR POOL & POLYGON AUTO-EXPANSION (CASE 1) ---
base_count = len(neighbors_df)
neighbors_working = neighbors_df.copy()

case1_choice = None
case1_active = False

if base_count < MIN_LETTERS_TARGET:
    case1_active = True
    expanded_poly = poly_shape
    best_count = base_count
    expansions_used = 0

    for i in range(POLY_MAX_EXPANSIONS):
        # Expand outward by POLY_EXPANSION_STEP_FT feet (approx in degrees)
        expanded_poly = expanded_poly.buffer(POLY_EXPANSION_STEP_FT * FT_TO_DEG)
        centers_exp, neighbors_exp = build_neighbors_for_polygon(
            expanded_poly, filtered_centers, radius_ft
        )
        if neighbors_exp is None or neighbors_exp.empty:
            continue

        cur_count = len(neighbors_exp)
        if cur_count > best_count:
            best_count = cur_count
            neighbors_working = neighbors_exp
            expansions_used = i + 1

        if best_count >= MIN_LETTERS_TARGET:
            break

    if expansions_used > 0:
        st.info(
            f"Polygon was automatically expanded {expansions_used} time(s) "
            f"(~{expansions_used * POLY_EXPANSION_STEP_FT} ft) to increase the neighbor pool "
            f"from {base_count} to {best_count}."
        )

    if best_count < MIN_LETTERS_TARGET:
        st.error(
            f"Only {best_count} neighbors were found even after maximum polygon expansion "
            f"({POLY_MAX_EXPANSIONS * POLY_EXPANSION_STEP_FT} ft). "
            f"Minimum required is {MIN_LETTERS_TARGET} neighbors.\n\n"
            "Please enlarge your drawn polygon or loosen the filters and try again."
        )
        st.stop()

# At this point, neighbors_working is the final pool after any expansion (or original if no expansion).
final_pool_count = len(neighbors_working)

# --- CASE 1: 250 vs FULL count selection (ONLY when original polygon < 250) ---
if case1_active and final_pool_count >= MIN_LETTERS_TARGET:
    st.info(
        f"Neighbor pool available for letters after expansion: **{final_pool_count}** "
        f"(minimum required is {MIN_LETTERS_TARGET})."
    )
    case1_choice = st.radio(
        "How many letters do you want to send?",
        [
            f"Use minimum {MIN_LETTERS_TARGET} closest neighbors",
            f"Use all {final_pool_count} expanded neighbors",
        ],
        index=0,
        help="250 closest uses the nearest neighbors by distance; full uses the entire expanded neighbor pool.",
    )

# --- CASE 2: Max-letter override > ORIGINAL polygon neighbor count ---
ack_needed = False
ack_override = True

# Case 2 is mutually exclusive with Case 1 and only applies when base_count > MIN_LETTERS_TARGET
if (not case1_active) and base_count > MIN_LETTERS_TARGET and max_letters > base_count:
    st.warning(
        f"⚠️ Max letters override ({max_letters}) cannot exceed the neighbor count "
        f"from the original polygon ({base_count}).\n\n"
        f"The job will use **{base_count}** letters instead."
    )
    ack_needed = True
    ack_override = st.checkbox(
        "I understand and agree to submit using the polygon neighbor count.",
        value=False,
    )

# --- SUBMIT BUTTON (DISABLED IF ACK NEEDED OR CASE1 CHOICE MISSING) ---
submit_disabled = False

if case1_active and final_pool_count >= MIN_LETTERS_TARGET and case1_choice is None:
    submit_disabled = True

if ack_needed and not ack_override:
    submit_disabled = True

submit_btn = st.button("Submit Job", disabled=submit_disabled)

# ──────────────────────────────────────────────────────────────
# SUBMISSION LOGIC (Cloud-Ready + ZIP Download)
# ──────────────────────────────────────────────────────────────
if submit_btn:
    # Basic validation
    if not notify_email.strip():
        st.error("Please enter a notification email before submitting the job.")
        st.stop()
    if not email_ok:
        st.error("The notification email address appears invalid.")
        st.stop()

    # Start from the final neighbor pool
    neighbors_out = neighbors_working.copy()

    # --- Apply CASE 1 choice: 250 closest vs full pool ---
    if case1_active and final_pool_count >= MIN_LETTERS_TARGET and case1_choice is not None:
        if case1_choice.startswith("Use minimum"):
            # Select 250 closest neighbors by distance_ft
            neighbors_out = (
                neighbors_out.assign(
                    _dist_sort=neighbors_out["distance_ft"].apply(distance_sort_value)
                )
                .sort_values("_dist_sort", ascending=True)
                .head(MIN_LETTERS_TARGET)
                .drop(columns=["_dist_sort"])
                .reset_index(drop=True)
            )
        else:
            # Use full expanded pool (no reduction)
            neighbors_out = neighbors_out.reset_index(drop=True)
    else:
        neighbors_out = neighbors_out.reset_index(drop=True)

    # --- Apply CASE 2: override as a cap (but never increase) ---
    total_available = len(neighbors_out)

    # If override is greater than available, treat it as "use all available neighbors"
    if (not case1_active) and max_letters > 0 and max_letters > base_count:
        max_letters = total_available

    if max_letters > 0 and max_letters < total_available:
        neighbors_out = (
            neighbors_out.assign(
                _dist_sort=neighbors_out["distance_ft"].apply(distance_sort_value)
            )
            .sort_values("_dist_sort", ascending=True)
            .head(max_letters)
            .drop(columns=["_dist_sort"])
            .reset_index(drop=True)
        )
    else:
        neighbors_out = neighbors_out.reset_index(drop=True)

    n_out = len(neighbors_out)
    if n_out == 0:
        st.error("No neighbor rows available to write. Job not created.")
        st.stop()

    # Assign sequential map filenames (PNG) for processor to generate later
    neighbors_out["map_url"] = [
        f"map_{i:04d}.png" for i in range(1, n_out + 1)
    ]

    # Create job folder
    job_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_id = f"job_{job_timestamp}"
    job_folder = JOBS_ROOT / job_id
    job_folder.mkdir(parents=True, exist_ok=True)

    # Write neighbors CSV
    csv_name = f"neighbors_{job_timestamp}.csv"
    neighbors_csv = job_folder / csv_name
    neighbors_out.to_csv(neighbors_csv, index=False)

    # Copy template into job folder as template.docx
    template_target = job_folder / "template.docx"
    template_override_used = False
    try:
        if REPO_TEMPLATE.is_file():
            # Use the repo template
            template_bytes = REPO_TEMPLATE.read_bytes()
            template_target.write_bytes(template_bytes)
        else:
            # Fallback: create a tiny placeholder file if missing
            template_target.write_text("Template file missing in repo.", encoding="utf-8")
        template_override_used = False
    except Exception as e:
        st.error(f"Failed to copy template into job folder: {e}")
        st.stop()

    # Prepare job metadata
    job_meta = {
        "job_id": job_id,
        "job_status": "pending",
        "created_at": job_timestamp,
        "parquet_source": DEFAULT_PARQUET,
        "date_range": {
            "start": start_date.strftime("%Y-%m-%d"),
            "end": end_date.strftime("%Y-%m-%d"),
        },
        "polygon_geojson": geojson_polygon,
        "total_centers_in_poly": int(len(centers_in)),
        "total_neighbors_before_cap": int(base_count),
        "total_neighbors_after_cap": int(len(neighbors_out)),
        "radius_ft": int(radius_ft),
        "sponsor": sponsor,
        "output_hint_dir": OUTPUT_HINT_DIR,
        "neighbors_csv": str(neighbors_csv),
        "notify_email": notify_email.strip(),
        "n_letters": int(len(neighbors_out)),
        "sample_mode_limit": 10,
        "maps_dir": str(job_folder / "maps"),  # processor will create this
        "template_filename": "template.docx",
        "template_override_used": template_override_used,
        # Sequential map filenames, one per row; processor will create matching PNGs
        "map_url": neighbors_out["map_url"].tolist(),
    }

    try:
        (job_folder / "job.json").write_text(
            json.dumps(job_meta, indent=2), encoding="utf-8"
        )
    except Exception as e:
        st.error(f"Failed to write job metadata: {e}")
        st.stop()

    # --- Build ZIP package (for admin email attachment) ---
    zip_path = JOBS_ROOT / f"{job_id}.zip"
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            # Include neighbors CSV and job.json and template
            zf.write(neighbors_csv, arcname=neighbors_csv.name)
            zf.write(job_folder / "job.json", arcname="job.json")
            if template_target.is_file():
                zf.write(template_target, arcname="template.docx")
        zip_bytes = zip_path.read_bytes()
    except Exception as e:
        st.error(f"Failed to build ZIP package for admin email: {e}")
        st.stop()

    # Try to notify admin (you) WITH the ZIP attached.
    # Failure here should not block contractor UI.
    try:
        send_admin_notification_email(
            job_meta,
            zip_bytes=zip_bytes,
            zip_filename=f"{job_id}.zip",
        )
    except Exception as e:
        st.warning(f"Admin notification email could not be sent: {e}")

    st.success(
        f"✅ Job submitted: **{job_id}**\n\n"
        f"Neighbor letters in this job: **{len(neighbors_out):,}**\n\n"
        "Thank you for submitting your job request. You will receive an email "
        "confirmation from TermiteLinx with a sample set of letters shortly. No further "
        "action is needed on this page. Be sure to check your spam or junk folder."
    )
