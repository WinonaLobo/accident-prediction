import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import pickle
import folium
from streamlit_folium import folium_static
from src.preprocessing import preprocess_data


st.set_page_config(
    page_title="India Accident Hotspot Predictor",
    page_icon="🚦",
    layout="wide",
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0f14;
    color: #e8e6e1;
}

/* Header */
.hero {
    background: linear-gradient(135deg, #0d0f14 0%, #151a25 60%, #0f1a2e 100%);
    border-bottom: 1px solid #1e2535;
    padding: 2.5rem 2rem 1.5rem;
    margin: -1rem -1rem 2rem -1rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    color: #ffffff;
    margin: 0 0 0.3rem 0;
}
.hero p {
    font-size: 1rem;
    color: #7a8299;
    margin: 0;
    font-weight: 300;
}
.badge {
    display: inline-block;
    background: #1b3a6b;
    color: #5b9cf6;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 0.6rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #10131c !important;
    border-right: 1px solid #1e2535;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSelectbox label {
    color: #9aa0b4 !important;
    font-size: 0.8rem;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    font-weight: 500;
}

/* Selectbox */
.stSelectbox > div > div {
    background: #161b28 !important;
    border: 1px solid #262d3d !important;
    border-radius: 8px !important;
    color: #e8e6e1 !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #1b6ef5 0%, #0e4fc7 100%) !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.5px !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
    box-shadow: 0 4px 20px rgba(27,110,245,0.3) !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* Metric cards */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.metric-card {
    flex: 1;
    min-width: 130px;
    background: #161b28;
    border: 1px solid #1e2535;
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
}
.metric-card .val {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 0.2rem;
}
.metric-card .lbl {
    font-size: 0.72rem;
    color: #7a8299;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    font-weight: 500;
}
.red   { color: #f05252; }
.orange{ color: #f59e0b; }
.green { color: #34d399; }
.blue  { color: #5b9cf6; }

/* Route info box */
.route-info {
    background: #0f1a2e;
    border: 1px solid #1b3a6b;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 1.5rem;
    font-size: 0.88rem;
    color: #7aa8f0;
}
.route-info b { color: #9ec4ff; }

/* Divider */
hr { border-color: #1e2535; margin: 1.5rem 0; }

/* Map container */
[data-testid="stIframe"] { border-radius: 14px; overflow: hidden; }

/* Warning / info */
.stAlert { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero">
    <div class="badge">AI · Safety · Navigation</div>
    <h1>🚦 Accident Hotspot Predictor</h1>
    <p>ML-powered route risk analysis across Indian highways — visualise danger zones before you travel.</p>
</div>
""", unsafe_allow_html=True)


BASE_DIR = os.path.dirname(__file__)
DATA_PATH  = os.path.join(BASE_DIR, "..", "data", "final_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "accident_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

df    = load_data()
model = load_model()


ROUTES = {
    ("Jammu and Kashmir", "Himachal Pradesh"): [
        ("Srinagar",        34.0837, 74.7973),
        ("Banihal",         33.5008, 75.2016),
        ("Jammu",           32.7266, 74.8570),
        ("Pathankot",       32.2733, 75.6522),
        ("Dharamsala",      32.2190, 76.3234),
        ("Shimla",          31.1048, 77.1734),
    ],
    ("Jammu and Kashmir", "Punjab"): [
        ("Srinagar",        34.0837, 74.7973),
        ("Jammu",           32.7266, 74.8570),
        ("Pathankot",       32.2733, 75.6522),
        ("Amritsar",        31.6340, 74.8723),
        ("Ludhiana",        30.9010, 75.8573),
        ("Chandigarh",      30.7333, 76.7794),
    ],
    ("Jammu and Kashmir", "Delhi"): [
        ("Srinagar",        34.0837, 74.7973),
        ("Jammu",           32.7266, 74.8570),
        ("Pathankot",       32.2733, 75.6522),
        ("Chandigarh",      30.7333, 76.7794),
        ("Ambala",          30.3752, 76.7821),
        ("Delhi",           28.7041, 77.1025),
    ],
    ("Jammu and Kashmir", "Uttar Pradesh"): [
        ("Srinagar",        34.0837, 74.7973),
        ("Jammu",           32.7266, 74.8570),
        ("Pathankot",       32.2733, 75.6522),
        ("Chandigarh",      30.7333, 76.7794),
        ("Delhi",           28.7041, 77.1025),
        ("Lucknow",         26.8467, 80.9462),
    ],
    ("Delhi", "Rajasthan"): [
        ("Delhi",           28.7041, 77.1025),
        ("Gurugram",        28.4595, 77.0266),
        ("Alwar",           27.5530, 76.6346),
        ("Jaipur",          26.9124, 75.7873),
        ("Ajmer",           26.4499, 74.6399),
        ("Jodhpur",         26.2389, 73.0243),
    ],
    ("Delhi", "Uttar Pradesh"): [
        ("Delhi",           28.7041, 77.1025),
        ("Ghaziabad",       28.6692, 77.4538),
        ("Agra",            27.1767, 78.0081),
        ("Kanpur",          26.4499, 80.3319),
        ("Lucknow",         26.8467, 80.9462),
        ("Varanasi",        25.3176, 82.9739),
    ],
    ("Delhi", "Madhya Pradesh"): [
        ("Delhi",           28.7041, 77.1025),
        ("Agra",            27.1767, 78.0081),
        ("Gwalior",         26.2183, 78.1828),
        ("Jhansi",          25.4484, 78.5685),
        ("Bhopal",          23.2599, 77.4126),
        ("Indore",          22.7196, 75.8577),
    ],
    ("Delhi", "Maharashtra"): [
        ("Delhi",           28.7041, 77.1025),
        ("Bhopal",          23.2599, 77.4126),
        ("Nagpur",          21.1458, 79.0882),
        ("Aurangabad",      19.8762, 75.3433),
        ("Pune",            18.5204, 73.8567),
        ("Mumbai",          19.0760, 72.8777),
    ],
    ("Mumbai", "Goa"): [
        ("Mumbai",          19.0760, 72.8777),
        ("Pune",            18.5204, 73.8567),
        ("Kolhapur",        16.7050, 74.2433),
        ("Belgaum",         15.8497, 74.4977),
        ("Panaji",          15.4909, 73.8278),
    ],
    ("Mumbai", "Gujarat"): [
        ("Mumbai",          19.0760, 72.8777),
        ("Surat",           21.1702, 72.8311),
        ("Vadodara",        22.3072, 73.1812),
        ("Ahmedabad",       23.0225, 72.5714),
        ("Gandhinagar",     23.2156, 72.6369),
    ],
    ("Mumbai", "Karnataka"): [
        ("Mumbai",          19.0760, 72.8777),
        ("Pune",            18.5204, 73.8567),
        ("Kolhapur",        16.7050, 74.2433),
        ("Hubli",           15.3647, 75.1240),
        ("Dharwad",         15.4589, 75.0078),
        ("Bangalore",       12.9716, 77.5946),
    ],
    ("Karnataka", "Tamil Nadu"): [
        ("Bangalore",       12.9716, 77.5946),
        ("Hosur",           12.7409, 77.8253),
        ("Krishnagiri",     12.5266, 78.2138),
        ("Salem",           11.6643, 78.1460),
        ("Coimbatore",      11.0168, 76.9558),
        ("Chennai",         13.0827, 80.2707),
    ],
    ("Karnataka", "Telangana"): [
        ("Bangalore",       12.9716, 77.5946),
        ("Kolar",           13.1370, 78.1305),
        ("Anantapur",       14.6819, 77.6006),
        ("Kurnool",         15.8281, 78.0373),
        ("Hyderabad",       17.3850, 78.4867),
    ],
    ("Tamil Nadu", "Kerala"): [
        ("Chennai",         13.0827, 80.2707),
        ("Coimbatore",      11.0168, 76.9558),
        ("Palakkad",        10.7867, 76.6548),
        ("Thrissur",        10.5276, 76.2144),
        ("Kochi",            9.9312, 76.2673),
        ("Thiruvananthapuram", 8.5241, 76.9366),
    ],
    ("Tamil Nadu", "Andhra Pradesh"): [
        ("Chennai",         13.0827, 80.2707),
        ("Nellore",         14.4426, 79.9865),
        ("Ongole",          15.5057, 80.0499),
        ("Vijayawada",      16.5062, 80.6480),
        ("Visakhapatnam",   17.6868, 83.2185),
    ],
    ("Andhra Pradesh", "Odisha"): [
        ("Visakhapatnam",   17.6868, 83.2185),
        ("Srikakulam",      18.2949, 83.8935),
        ("Berhampur",       19.3150, 84.7941),
        ("Bhubaneswar",     20.2961, 85.8245),
        ("Cuttack",         20.4625, 85.8830),
    ],
    ("Odisha", "West Bengal"): [
        ("Bhubaneswar",     20.2961, 85.8245),
        ("Balasore",        21.4942, 86.9264),
        ("Midnapore",       22.4243, 87.3196),
        ("Howrah",          22.5958, 88.2636),
        ("Kolkata",         22.5726, 88.3639),
    ],
    ("West Bengal", "Bihar"): [
        ("Kolkata",         22.5726, 88.3639),
        ("Asansol",         23.6889, 86.9661),
        ("Dhanbad",         23.7957, 86.4304),
        ("Gaya",            24.7914, 84.9994),
        ("Patna",           25.5941, 85.1376),
    ],
    ("Bihar", "Uttar Pradesh"): [
        ("Patna",           25.5941, 85.1376),
        ("Ara",             25.5560, 84.6656),
        ("Varanasi",        25.3176, 82.9739),
        ("Allahabad",       25.4358, 81.8463),
        ("Lucknow",         26.8467, 80.9462),
    ],
    ("Uttar Pradesh", "Madhya Pradesh"): [
        ("Lucknow",         26.8467, 80.9462),
        ("Jhansi",          25.4484, 78.5685),
        ("Sagar",           23.8388, 78.7378),
        ("Bhopal",          23.2599, 77.4126),
        ("Indore",          22.7196, 75.8577),
    ],
    ("Rajasthan", "Gujarat"): [
        ("Jaipur",          26.9124, 75.7873),
        ("Ajmer",           26.4499, 74.6399),
        ("Pali",            25.7711, 73.3234),
        ("Sirohi",          24.8857, 72.8633),
        ("Palanpur",        24.1725, 72.4382),
        ("Ahmedabad",       23.0225, 72.5714),
    ],
    ("Assam", "West Bengal"): [
        ("Guwahati",        26.1445, 91.7362),
        ("Siliguri",        26.7271, 88.3953),
        ("Jalpaiguri",      26.5450, 88.7179),
        ("Cooch Behar",     26.3452, 89.4432),
        ("Malda",           25.0108, 88.1418),
        ("Kolkata",         22.5726, 88.3639),
    ],
}


with st.sidebar:
    st.markdown("### ⚙️ Route Settings")
    st.markdown("---")

    states = sorted(df['State Name'].dropna().unique())
    start  = st.selectbox("🔴 Starting State", states, index=states.index("Delhi") if "Delhi" in states else 0)
    end    = st.selectbox("🟢 Destination State", states, index=states.index("Maharashtra") if "Maharashtra" in states else 1)

    st.markdown("---")
    st.markdown("### 🎛️ Filter Options")
    max_points = st.slider("Max hotspot markers", 10, 60, 30, 5)
    threshold  = st.slider("Route proximity (°)", 0.5, 2.0, 1.0, 0.25,
                           help="Degrees of lat/lon tolerance when matching accident records to route.")
    severity_filter = st.multiselect(
        "Show severity levels",
        ["High 🔴", "Medium 🟠", "Low 🟢"],
        default=["High 🔴", "Medium 🟠", "Low 🟢"]
    )

    st.markdown("---")
    show_btn = st.button("🗺️ Analyse Route", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem;color:#4a5268;line-height:1.7">
    <b style="color:#5b6a8a">Legend</b><br>
    🔴 High risk zone<br>
    🟠 Medium risk zone<br>
    🟢 Low risk zone<br>
    🔵 Route waypoints
    </div>
    """, unsafe_allow_html=True)


def find_route(start, end):
    key     = (start, end)
    rev_key = (end, start)
    if key in ROUTES:
        return ROUTES[key], False
    if rev_key in ROUTES:
        return list(reversed(ROUTES[rev_key])), True
    return None, False

def is_near_route(lat, lon, route_coords, threshold):
    for r_lat, r_lon in route_coords:
        if abs(lat - r_lat) < threshold and abs(lon - r_lon) < threshold:
            return True
    return False

SEVERITY_MAP = {2: ("High 🔴",   "red",    "#f05252"),
                1: ("Medium 🟠", "orange", "#f59e0b"),
                0: ("Low 🟢",    "green",  "#34d399")}


if show_btn:
    if start == end:
        st.error("⚠️ Start and destination must be different states.")
        st.stop()

    
    route_df = df[
        (df['State Name'] == start) | (df['State Name'] == end)
    ].copy().reset_index(drop=True)

    if route_df.empty:
        st.warning("No accident records found for the selected states.")
        st.stop()

   
    route_df['original_index'] = route_df.index
    df_processed, _            = preprocess_data(route_df)
    df_processed['original_index'] = df_processed.index

    drop_cols = ["Accident Severity", "Full_Location", "Latitude",
                 "Longitude", "original_index"]
    X = df_processed.drop(drop_cols, axis=1, errors='ignore')

    preds = model.predict(X)
    df_processed['Predicted Severity'] = preds

    route_df = route_df.merge(
        df_processed[['original_index', 'Predicted Severity']],
        on='original_index', how='left'
    )
    route_df['Predicted Severity'] = route_df['Predicted Severity'].fillna(0).astype(int)

    
    route_points, reversed_route = find_route(start, end)

    if route_points:
        route_coords = [(lat, lon) for _, lat, lon in route_points]
        route_label  = f"{route_points[0][0]} → {route_points[-1][0]}"
        if reversed_route:
            st.info("ℹ️ Showing reverse of a known route.")
    else:
        route_coords = route_df[['Latitude', 'Longitude']].dropna().values.tolist()
        route_label  = f"{start} → {end}"
        st.warning("⚠️ No predefined route found — using approximate coordinates from accident data.")

   
    filtered_df = route_df[
        route_df.apply(
            lambda r: is_near_route(r['Latitude'], r['Longitude'], route_coords, threshold),
            axis=1
        )
    ].copy()

    
    sev_allowed = set()
    if "High 🔴"   in severity_filter: sev_allowed.add(2)
    if "Medium 🟠" in severity_filter: sev_allowed.add(1)
    if "Low 🟢"    in severity_filter: sev_allowed.add(0)
    filtered_df = filtered_df[filtered_df['Predicted Severity'].isin(sev_allowed)]

    if len(filtered_df) > max_points:
        
        hi  = filtered_df[filtered_df['Predicted Severity'] == 2]
        med = filtered_df[filtered_df['Predicted Severity'] == 1]
        lo  = filtered_df[filtered_df['Predicted Severity'] == 0]
        parts = []
        remaining = max_points
        for grp in [hi, med, lo]:
            take = min(len(grp), remaining)
            parts.append(grp.sample(take) if take < len(grp) else grp)
            remaining -= take
            if remaining <= 0:
                break
        filtered_df = pd.concat(parts)

    
    total   = len(filtered_df)
    n_high  = (filtered_df['Predicted Severity'] == 2).sum()
    n_med   = (filtered_df['Predicted Severity'] == 1).sum()
    n_low   = (filtered_df['Predicted Severity'] == 0).sum()
    n_stops = len(route_points) if route_points else "—"

    st.markdown(f"""
    <div class="route-info">
        <b>Route:</b> {start} → {end} &nbsp;·&nbsp;
        <b>Waypoints:</b> {n_stops} &nbsp;·&nbsp;
        <b>Hotspots analysed:</b> {total}
    </div>
    <div class="metric-row">
        <div class="metric-card">
            <div class="val red">{n_high}</div>
            <div class="lbl">High Risk</div>
        </div>
        <div class="metric-card">
            <div class="val orange">{n_med}</div>
            <div class="lbl">Medium Risk</div>
        </div>
        <div class="metric-card">
            <div class="val green">{n_low}</div>
            <div class="lbl">Low Risk</div>
        </div>
        <div class="metric-card">
            <div class="val blue">{total}</div>
            <div class="lbl">Total Markers</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

   
    if n_high / max(total, 1) > 0.4:
        st.error("🚨 **High-risk route!** More than 40 % of markers indicate severe accident zones. Exercise extreme caution.")
    elif n_high / max(total, 1) > 0.2:
        st.warning("⚠️ **Moderate risk route.** Several high-risk zones detected. Drive carefully.")
    else:
        st.success("✅ **Relatively safe route.** Most zones are low to medium risk.")

    
    center = route_coords[len(route_coords) // 2]
    m = folium.Map(
        location=center,
        zoom_start=6,
        tiles="CartoDB dark_matter"
    )

    # Route line
    folium.PolyLine(
        route_coords,
        color="#5b9cf6",
        weight=4,
        opacity=0.85,
        tooltip="Planned route"
    ).add_to(m)

   
    for _, row in filtered_df.iterrows():
        sev = int(row.get('Predicted Severity', 0))
        label, color, _ = SEVERITY_MAP.get(sev, ("Low 🟢", "green", "#34d399"))

        popup_html = f"""
        <div style="font-family:DM Sans,sans-serif;font-size:13px;min-width:220px">
            <div style="background:#1b2035;padding:8px 12px;border-radius:6px 6px 0 0;
                        border-bottom:2px solid {'#f05252' if sev==2 else '#f59e0b' if sev==1 else '#34d399'}">
                <b style="color:white;font-size:14px">📍 {row.get('City Name','—')}</b><br>
                <span style="color:#7a8299;font-size:11px">{row.get('State Name','—')}</span>
            </div>
            <div style="background:#131929;padding:10px 12px;border-radius:0 0 6px 6px">
                <b style="color:{'#f05252' if sev==2 else '#f59e0b' if sev==1 else '#34d399'}">
                    ⚠️ {label} Severity
                </b><br><br>
                🚗 Vehicles: <b>{row.get('Number of Vehicles Involved','—')}</b><br>
                👥 Casualties: <b>{row.get('Number of Casualties','—')}</b><br>
                💀 Fatalities: <b>{row.get('Number of Fatalities','—')}</b><br><br>
                🌧 Weather: {row.get('Weather Conditions','—')}<br>
                🛣 Road: {row.get('Road Type','—')} · {row.get('Road Condition','—')}<br>
                💡 Lighting: {row.get('Lighting Conditions','—')}<br>
                🚦 Traffic Control: {row.get('Traffic Control Presence','—')}
            </div>
        </div>
        """

        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=8,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{label} — {row.get('City Name','—')}",
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            weight=2,
        ).add_to(m)

    
    if route_points:
        for i, (city, lat, lon) in enumerate(route_points):
            is_start = (i == 0)
            is_end   = (i == len(route_points) - 1)
            icon_color = "red" if is_start else ("green" if is_end else "blue")
            icon_icon  = "home" if is_start else ("flag" if is_end else "circle")

            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(f"<b>{city}</b>", max_width=150),
                tooltip=city,
                icon=folium.Icon(color=icon_color, icon=icon_icon, prefix="fa"),
            ).add_to(m)

    
    if route_coords:
        lats = [c[0] for c in route_coords]
        lons = [c[1] for c in route_coords]
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])

    
    st.markdown("#### 🗺️ Interactive Route Map")
    folium_static(m, width=1100, height=560)

    
    with st.expander("📋 View accident data table"):
        display_cols = [
            'City Name', 'State Name', 'Predicted Severity',
            'Number of Vehicles Involved', 'Number of Casualties',
            'Number of Fatalities', 'Weather Conditions',
            'Road Type', 'Road Condition', 'Lighting Conditions'
        ]
        show_cols = [c for c in display_cols if c in filtered_df.columns]
        sev_label = {2: "🔴 High", 1: "🟠 Medium", 0: "🟢 Low"}
        display_df = filtered_df[show_cols].copy()
        display_df['Predicted Severity'] = display_df['Predicted Severity'].map(sev_label)
        st.dataframe(display_df.reset_index(drop=True), use_container_width=True)

else:
    
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#3a4258">
        <div style="font-size:4rem;margin-bottom:1rem">🛣️</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:#4a5570;margin-bottom:0.5rem">
            Select a route to begin
        </div>
        <div style="font-size:0.9rem;max-width:400px;margin:0 auto;line-height:1.7">
            Choose your starting and destination states in the sidebar,
            then click <b style="color:#5b9cf6">Analyse Route</b> to see predicted
            accident hotspots along your journey.
        </div>
    </div>
    """, unsafe_allow_html=True)