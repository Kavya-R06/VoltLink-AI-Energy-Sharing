import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import radians, sin, cos, asin, sqrt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from streamlit_geolocation import streamlit_geolocation
import tempfile
import os

st.set_page_config(page_title="VoltLink AI", page_icon="⚡", layout="wide")

# -------------------- Synthetic training data --------------------
rng = np.random.default_rng(42)
n = 3000
cap = rng.choice([24, 30, 40, 50, 60, 75], n)
soc = rng.uniform(15, 100, n)
dist = rng.uniform(5, 180, n)
speed_data = rng.uniform(20, 90, n)
temp_data = rng.uniform(10, 45, n)
health = rng.uniform(65, 100, n)
traffic_data = rng.choice([0, 1, 2], n)
age = rng.integers(0, 9, n)
rate = .15 + .001 * (speed_data - 45) + .0009 * abs(temp_data - 24) + .012 * traffic_data + rng.normal(0, .008, n)

training = pd.DataFrame({
    "capacity_kwh": cap, "soc_pct": soc, "distance_km": dist,
    "avg_speed_kmh": speed_data, "temperature_c": temp_data,
    "health_pct": health, "traffic_level": traffic_data,
    "vehicle_age_years": age
})
training["trip_energy_kwh"] = np.round(np.maximum(.1, dist * rate), 3)
features = ["capacity_kwh", "soc_pct", "distance_km", "avg_speed_kmh",
            "temperature_c", "health_pct", "traffic_level", "vehicle_age_years"]
X_train, X_test, y_train, y_test = train_test_split(
    training[features], training.trip_energy_kwh, test_size=.2, random_state=42
)
model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1, min_samples_leaf=2)
model.fit(X_train, y_train)
test_pred = model.predict(X_test)

# -------------------- Sample fleet --------------------
vehicles = pd.DataFrame({
    "vehicle_id": ["EV01", "EV02", "EV03", "EV04", "EV05", "EV06", "EV07", "EV08"],
    "latitude": [12.9716, 12.9352, 12.9250, 13.0067, 12.9980, 12.9121, 13.0358, 12.9553],
    "longitude": [77.5946, 77.6245, 77.5938, 77.5690, 77.6070, 77.6446, 77.5970, 77.5850],
    "capacity_kwh": [40, 60, 30, 50, 75, 40, 60, 30],
    "soc_pct": [85, 42, 92, 65, 30, 78, 95, 55],
    "health_pct": [94, 87, 96, 91, 72, 90, 98, 84],
    "available": [1, 1, 1, 1, 1, 0, 1, 1]
})

def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = radians(lat1), radians(lat2)
    dp = p2 - p1
    dl = radians(lon2 - lon1)
    value = sin(dp / 2) ** 2 + cos(p1) * cos(p2) * sin(dl / 2) ** 2
    return 6371 * 2 * asin(min(1, sqrt(value))) * 1.3

def make_chart(title):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#101827")
    ax.set_facecolor("#101827")
    ax.set_title(title, loc="left", color="#e6edf7", fontsize=13)
    ax.tick_params(colors="#a9b8d0")
    ax.xaxis.label.set_color("#e6edf7")
    ax.yaxis.label.set_color("#e6edf7")
    for spine in ax.spines.values():
        spine.set_color("#53617a")
    ax.grid(alpha=.16)
    return fig, ax

def predict_trip_energy(vehicle_row, trip_km, speed, temperature, traffic):
    values = pd.DataFrame([[
        vehicle_row.capacity_kwh, vehicle_row.soc_pct, trip_km, speed,
        temperature, vehicle_row.health_pct, traffic, 2
    ]], columns=features)
    return float(model.predict(values)[0])

def create_pdf(vehicle_id, trip, predicted, start_soc, final_soc, shared, donor_rows):
    fd, path = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    pdf = canvas.Canvas(path, pagesize=A4)
    y = 800
    lines = [
        "VOLTLINK AI - EV ENERGY SHARING REPORT",
        f"Receiver vehicle: {vehicle_id}",
        f"Trip distance: {trip:.1f} km",
        f"Predicted trip energy: {predicted:.2f} kWh",
        f"Initial battery: {start_soc:.1f}%",
        f"Simulated energy received: {shared:.2f} kWh",
        f"Estimated final battery: {final_soc:.1f}%",
        "Note: Synthetic sample data and simulated transfer; no physical energy transfer."
    ]
    for line in lines:
        pdf.drawString(40, y, line)
        y -= 25
    y -= 10
    pdf.drawString(40, y, "Donor details:")
    y -= 25
    for item in donor_rows:
        pdf.drawString(50, y, item)
        y -= 20
    pdf.save()
    return path

# -------------------- Page header and inputs --------------------
st.title("⚡ VoltLink AI")
st.subheader("Intelligent EV energy-sharing command center")
st.caption("VoltLink AI · ML-based energy estimates · browser GPS tracking for your device · simulated sample fleet and energy sharing.")

with st.sidebar:
    st.header("Trip analysis inputs")
    receiver_for_analysis = st.selectbox("Select receiver vehicle", vehicles.vehicle_id.tolist(), index=4)
    trip = st.slider("Trip distance (km)", 5, 180, 150)
    speed = st.slider("Average speed (km/h)", 20, 90, 50)
    temperature = st.slider("Temperature (°C)", 10, 45, 28)
    traffic = st.selectbox("Traffic level", [0, 1, 2], index=1, format_func=lambda x: ["Low", "Medium", "High"][x])
    run_analysis = st.button("⚡ Analyze fleet", type="primary", use_container_width=True)

receiver = vehicles[vehicles.vehicle_id == receiver_for_analysis].iloc[0]
predicted_energy = predict_trip_energy(receiver, trip, speed, temperature, traffic)
initial_energy = receiver.capacity_kwh * receiver.soc_pct / 100
reserve_energy = receiver.capacity_kwh * .10
energy_deficit = max(0.0, predicted_energy + reserve_energy - initial_energy)

# Existing automatic donor recommendation logic
automatic_candidates = []
for _, donor in vehicles.iterrows():
    if donor.vehicle_id == receiver_for_analysis or not donor.available:
        continue
    if donor.soc_pct < 75 or donor.health_pct < 80:
        continue
    km = distance_km(receiver.latitude, receiver.longitude, donor.latitude, donor.longitude)
    if km <= 30:
        available_kwh = max(0.0, donor.capacity_kwh * (donor.soc_pct - 50) / 100)
        offer = min(10.0, available_kwh)
        if offer > 0:
            automatic_candidates.append((km, donor, offer))
automatic_candidates.sort(key=lambda x: x[0])

if run_analysis or "analysis_receiver" not in st.session_state or st.session_state.analysis_receiver != receiver_for_analysis:
    st.session_state.analysis_receiver = receiver_for_analysis
    st.session_state.transfer_done = False
    st.session_state.transfer_result = None

tabs = st.tabs([
    "AI battery prediction", "Vehicle matching", "Route intelligence",
    "Battery health & security", "Energy report", "EV-to-EV energy sharing",
    "Live EV location tracking"
])

# -------------------- Tab 1: Prediction --------------------
with tabs[0]:
    st.markdown(f"## {receiver_for_analysis} · Battery prediction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Current battery", f"{receiver.soc_pct:.0f}%")
    c2.metric("Predicted trip energy", f"{predicted_energy:.1f} kWh")
    c3.metric("Battery health", f"{receiver.health_pct:.0f}%")
    distances = np.linspace(0, trip, 25)
    energy_curve = np.array([predict_trip_energy(receiver, d, speed, temperature, traffic) if d > 0 else 0 for d in distances])
    fig, ax = make_chart("Predicted battery level vs trip distance")
    ax.plot(distances, 100 * (initial_energy - energy_curve) / receiver.capacity_kwh, color="#45d9ff", lw=3)
    ax.axhline(10, color="#ffb65b", ls=":", label="10% reserve")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Estimated battery (%)")
    ax.legend()
    st.pyplot(fig)
    st.caption(f"Model test MAE: {mean_absolute_error(y_test, test_pred):.2f} kWh · R²: {r2_score(y_test, test_pred):.3f}")

# -------------------- Tab 2: Automatic matching --------------------
with tabs[1]:
    st.markdown("## Automatic nearby donor recommendations")
    st.caption("Donors are filtered using sample availability, battery level, battery health and estimated proximity.")
    if automatic_candidates:
        match_df = pd.DataFrame([{
            "Donor EV": d.vehicle_id, "Estimated distance (km)": round(km, 2),
            "Estimated offer (kWh)": round(offer, 2), "Battery (%)": d.soc_pct,
            "Health (%)": d.health_pct
        } for km, d, offer in automatic_candidates])
        st.dataframe(match_df, use_container_width=True, hide_index=True)
    else:
        st.info("No eligible donor found within the sample matching limits.")
    st.metric("Estimated energy deficit to maintain 10% reserve", f"{energy_deficit:.2f} kWh")

# -------------------- Tab 3: Route schematic --------------------
with tabs[2]:
    st.markdown("## Route proximity intelligence")
    fig, ax = make_chart("Schematic vehicle locations (not live navigation)")
    ax.scatter(receiver.longitude, receiver.latitude, s=180, color="#45d9ff", label=f"Receiver {receiver_for_analysis}")
    for km, donor, offer in automatic_candidates:
        ax.plot([receiver.longitude, donor.longitude], [receiver.latitude, donor.latitude], color="#8b7cff", ls="--", alpha=.8)
        ax.scatter(donor.longitude, donor.latitude, s=100, color="#5de2a2")
        ax.annotate(donor.vehicle_id, (donor.longitude, donor.latitude), color="white")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    st.pyplot(fig)
    st.caption("Coordinates are illustrative sample coordinates. Dashed lines are not driving routes.")

# -------------------- Tab 4: Health/security --------------------
with tabs[3]:
    st.markdown("## Battery health & security")
    fig, ax = make_chart("Sample battery state of health")
    ax.barh([receiver_for_analysis], [receiver.health_pct], color="#5de2a2" if receiver.health_pct >= 80 else "#ffb65b")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Battery health (%)")
    st.pyplot(fig)
    st.markdown("**Sample eligibility checks**")
    st.write(f"- Vehicle marked available: {'Yes' if receiver.available else 'No'}")
    st.write(f"- Battery health at least 80%: {'Yes' if receiver.health_pct >= 80 else 'No'}")
    st.write("- This prototype does not implement real login, vehicle identity verification, sensor validation or transfer authorization.")

# -------------------- Tab 5: PDF report --------------------
with tabs[4]:
    st.markdown("## Energy report")
    final_soc_auto = max(0, min(100, (initial_energy - predicted_energy) / receiver.capacity_kwh * 100))
    report_path = create_pdf(receiver_for_analysis, trip, predicted_energy, receiver.soc_pct, final_soc_auto, 0, [])
    with open(report_path, "rb") as report_file:
        st.download_button("Download energy report (PDF)", report_file, "voltlink_energy_report.pdf", "application/pdf")
    st.write("The report contains trip estimates and sample battery information.")

# -------------------- Tab 6: Manual EV-to-EV sharing --------------------
with tabs[5]:
    st.markdown("## ⚡ EV-to-EV energy sharing")
    st.write("Choose a donor and receiver, review the calculated energy, then run a simulated transfer.")
    donor_options = vehicles[
        (vehicles.vehicle_id != receiver_for_analysis) &
        (vehicles.available == 1) &
        (vehicles.soc_pct >= 55) &
        (vehicles.health_pct >= 80)
    ].vehicle_id.tolist()

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Receiver EV")
        st.metric("Selected receiver", receiver_for_analysis)
        st.metric("Receiver battery", f"{receiver.soc_pct:.0f}%")
        st.metric("Receiver capacity", f"{receiver.capacity_kwh:.0f} kWh")
    with col_b:
        st.markdown("### Donor EV")
        if donor_options:
            donor_id = st.selectbox("Select donor vehicle", donor_options, key="manual_donor")
            donor = vehicles[vehicles.vehicle_id == donor_id].iloc[0]
            donor_distance = distance_km(receiver.latitude, receiver.longitude, donor.latitude, donor.longitude)
            donor_safe_energy = max(0.0, donor.capacity_kwh * (donor.soc_pct - 50) / 100)
            donor_max_transfer = min(10.0, donor_safe_energy)
            st.metric("Donor battery", f"{donor.soc_pct:.0f}%")
            st.metric("Estimated distance", f"{donor_distance:.1f} km")
            st.caption(f"Estimated maximum shareable energy while keeping a 50% donor reserve: {donor_max_transfer:.2f} kWh")
        else:
            donor = None
            donor_id = None
            donor_distance = 0
            donor_max_transfer = 0
            st.warning("No sample donor currently meets the eligibility rules.")

    if donor is not None:
        requested_max = max(0.1, min(float(donor_max_transfer), 10.0))
        transfer_amount = st.slider(
            "Energy to share (kWh)", min_value=0.1, max_value=float(requested_max),
            value=float(requested_max), step=0.1, key=f"transfer_amount_{donor_id}_{receiver_for_analysis}"
        )
        donor_after_kwh = donor.capacity_kwh * donor.soc_pct / 100 - transfer_amount
        receiver_after_kwh = initial_energy + transfer_amount
        donor_after_soc = donor_after_kwh / donor.capacity_kwh * 100
        receiver_after_soc = min(100, receiver_after_kwh / receiver.capacity_kwh * 100)
        receiver_gain = receiver_after_soc - receiver.soc_pct
        st.markdown("### Transfer preview")
        p1, p2, p3 = st.columns(3)
        p1.metric("Energy transfer", f"{transfer_amount:.1f} kWh")
        p2.metric("Donor battery after", f"{donor_after_soc:.1f}%", delta=f"{donor_after_soc-donor.soc_pct:.1f}%")
        p3.metric("Receiver battery after", f"{receiver_after_soc:.1f}%", delta=f"+{receiver_gain:.1f}%")
        if donor_after_soc < 50:
            st.error("This transfer would take the donor below the sample 50% reserve. Reduce the transfer amount.")
        elif receiver_after_kwh > receiver.capacity_kwh:
            st.error("This transfer exceeds the receiver battery capacity. Reduce the transfer amount.")
        else:
            if st.button("Confirm simulated energy transfer", type="primary", key="confirm_transfer"):
                st.session_state.transfer_done = True
                st.session_state.transfer_result = {
                    "donor": donor_id, "receiver": receiver_for_analysis,
                    "kwh": transfer_amount, "donor_soc": donor_after_soc,
                    "receiver_soc": receiver_after_soc, "distance": donor_distance
                }
            if st.session_state.get("transfer_done") and st.session_state.get("transfer_result"):
                result = st.session_state.transfer_result
                if result["donor"] == donor_id and result["receiver"] == receiver_for_analysis:
                    st.success("Simulated energy transfer completed successfully.")
                    st.write(f"**{result['donor']} → {result['receiver']}**")
                    st.write(f"Transferred energy: **{result['kwh']:.1f} kWh**")
                    st.write(f"Donor estimated battery: **{result['donor_soc']:.1f}%**")
                    st.write(f"Receiver estimated battery: **{result['receiver_soc']:.1f}%**")
                    st.caption("This is a software simulation using sample data. It does not control chargers or physically transfer electricity.")
                    receipt_path = create_pdf(
                        receiver_for_analysis, trip, predicted_energy, receiver.soc_pct,
                        result["receiver_soc"], result["kwh"],
                        [f"{result['donor']} → {result['receiver']}: {result['kwh']:.1f} kWh; estimated distance {result['distance']:.1f} km"]
                    )
                    with open(receipt_path, "rb") as receipt:
                        st.download_button("Download transfer receipt (PDF)", receipt, "voltlink_transfer_receipt.pdf", "application/pdf")


# -------------------- Tab 7: Live GPS tracking --------------------
with tabs[6]:
    st.markdown("## Live EV location tracking")
    st.write(
        "Use the GPS-enabled phone or computer connected to the EV to share its current "
        "location with this dashboard. Allow location permission when your browser asks."
    )
    st.info(
        "This feature reads the location of the device running the browser. The eight EVs "
        "already in this prototype remain sample vehicles with fixed illustrative coordinates. "
        "To track multiple real EVs simultaneously, each vehicle must send GPS data to a shared backend."
    )

    tracked_status = st.selectbox(
        "Status of the device you are tracking",
        ["Moving", "Available", "Charging", "Stopped"],
        index=0,
        key="live_gps_vehicle_status"
    )

    gps_result = streamlit_geolocation()

    gps_valid = (
        isinstance(gps_result, dict)
        and gps_result.get("latitude") is not None
        and gps_result.get("longitude") is not None
    )

    if gps_valid:
        live_lat = float(gps_result["latitude"])
        live_lon = float(gps_result["longitude"])
        accuracy = gps_result.get("accuracy")
        speed_mps = gps_result.get("speed")
        heading = gps_result.get("heading")

        st.success("GPS location received from this device.")
        gps_col1, gps_col2, gps_col3 = st.columns(3)
        gps_col1.metric("Latitude", f"{live_lat:.6f}")
        gps_col2.metric("Longitude", f"{live_lon:.6f}")
        gps_col3.metric("Tracking status", tracked_status)

        if accuracy is not None:
            st.caption(f"Reported GPS accuracy: approximately {float(accuracy):.1f} metres.")
        if speed_mps is not None:
            st.caption(f"Device speed: {float(speed_mps) * 3.6:.1f} km/h (when provided by the device).")
        if heading is not None:
            st.caption(f"Heading: {float(heading):.0f}°.")

        live_vehicle = pd.DataFrame([{
            "Vehicle": "Your device / tracked EV",
            "latitude": live_lat,
            "longitude": live_lon,
            "Status": tracked_status
        }])
        sample_map = vehicles[["vehicle_id", "latitude", "longitude", "available"]].copy()
        sample_map = sample_map.rename(columns={"vehicle_id": "Vehicle"})
        sample_map["Status"] = np.where(sample_map["available"] == 1, "Sample - available", "Sample - unavailable")
        map_data = pd.concat(
            [live_vehicle, sample_map[["Vehicle", "latitude", "longitude", "Status"]]],
            ignore_index=True
        )

        st.markdown("### Live device and sample fleet map")
        st.map(map_data, latitude="latitude", longitude="longitude", size=80, zoom=11)
        st.caption("The live point is your browser device. Other points are fixed sample EV coordinates, not live vehicle feeds.")

        st.markdown("### Nearest sample EVs")
        nearby_rows = []
        for _, sample_ev in vehicles.iterrows():
            km = distance_km(live_lat, live_lon, sample_ev.latitude, sample_ev.longitude)
            nearby_rows.append({
                "EV ID": sample_ev.vehicle_id,
                "Distance from your device (km)": round(km, 2),
                "Battery (%)": int(sample_ev.soc_pct),
                "Availability": "Available" if sample_ev.available else "Unavailable"
            })
        nearby_df = pd.DataFrame(nearby_rows).sort_values("Distance from your device (km)")
        st.dataframe(nearby_df.head(5), use_container_width=True, hide_index=True)
        st.caption(
            "To refresh the GPS reading, press the location button above again and allow the browser "
            "to provide an updated position. This prototype does not run background tracking when the tab is closed."
        )
    else:
        st.warning(
            "No GPS location has been received yet. Press the location button above, allow location access, "
            "and try again. GPS access generally requires HTTPS (or localhost) and a supported browser/device."
        )
        st.markdown("### Sample EV fleet locations")
        st.map(vehicles, latitude="latitude", longitude="longitude", zoom=11)
        st.caption("These are the original illustrative sample coordinates from the project.")
