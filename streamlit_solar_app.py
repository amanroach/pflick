# streamlit_solar_app.py
import streamlit as st
import pandas as pd
import joblib
import os
import sqlite3
import hashlib
import binascii
from datetime import datetime
from typing import Tuple

st.set_page_config(page_title="Solar Predictor – Simple", layout="wide")

# ------------------------------------------
# PASSWORD UTILS (PBKDF2)
# ------------------------------------------
def hash_password(password: str, salt: bytes = None) -> Tuple[str, str]:
    if salt is None:
        salt = os.urandom(16)
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000)
    return binascii.hexlify(salt).decode(), binascii.hexlify(hashed).decode()

def verify_password(salt_hex: str, hash_hex: str, provided_pw: str) -> bool:
    salt = binascii.unhexlify(salt_hex.encode())
    _, new_hash_hex = hash_password(provided_pw, salt)
    return new_hash_hex == hash_hex

# ------------------------------------------
# SQLITE USER STORE
# ------------------------------------------
DB_PATH = "users.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            salt TEXT NOT NULL,
            pw_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def create_user(username, password):
    try:
        salt, pw_hash = hash_password(password)
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("INSERT INTO users (username, salt, pw_hash, created_at) VALUES(?,?,?,?)",
                    (username, salt, pw_hash, datetime.now().isoformat()))
        conn.commit()
        conn.close()
        return True, "User created successfully!"
    except sqlite3.IntegrityError:
        return False, "Username already exists."

def authenticate(username, password):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT salt, pw_hash FROM users WHERE username=?", (username,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return False
    return verify_password(row[0], row[1], password)

# ------------------------------------------
# LOAD MODEL (Optional)
# ------------------------------------------
def load_model():
    if os.path.exists("solar_model_top5.joblib"):
        try:
            return joblib.load("solar_model_top5.joblib")
        except Exception:
            return None
    return None

bundle = load_model()

# ------------------------------------------
# APPLIANCE LIST (simple)
# ------------------------------------------
APPLIANCES = [
    ("LED Bulb (5W)", 0.005, 5),
    ("Ceiling Fan", 0.075, 8),
    ("TV", 0.10, 3),
    ("Laptop", 0.065, 4),
    ("Refrigerator (avg)", 0.15, 10),
    ("Washing Machine (running)", 0.50, 1),
    ("Water Pump (small)", 0.75, 1),
    ("Window AC (small)", 1.0, 2),
    ("Split AC (small-medium)", 1.5, 2),
]

# ------------------------------------------
# SESSION DEFAULTS
# ------------------------------------------
init_db()
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------------------------
# SIDEBAR / NAV
# ------------------------------------------
st.sidebar.title("Navigation")
if st.session_state.logged_in:
    page = st.sidebar.radio("Go to", ["Home", "Predict", "Dashboard", "About Us", "Logout"])
else:
    page = st.sidebar.radio("Go to", ["Home", "Login / Signup", "About Us"])

# ------------------------------------------
# HOME
# ------------------------------------------
if page == "Home":
    st.title("🌞 Solar Power Predictor (Simple Version)")
    st.markdown(
        """
        This app predicts solar power (kW) and — using a simple sunlight-hours assumption — shows
        how much energy (kWh) is available and which common appliances can run on that energy.
        """
    )
    st.markdown("**Notes:**\n- If you have a model bundle named `solar_model_top5.joblib` (joblib dump of a dict with keys `model`, `scaler` (optional), `features`), place it in the app folder to enable model predictions.\n- Otherwise use manual kW input on the Predict page.")
    st.markdown("---")
    st.write("Use the sidebar to navigate to Predict, Dashboard, or About Us.")

# ------------------------------------------
# LOGIN / SIGNUP
# ------------------------------------------
elif page == "Login / Signup":
    st.title("Login or Create Account")
    tab_login, tab_signup = st.tabs(["Login", "Signup"])

    with tab_login:
        st.subheader("Login")
        login_user = st.text_input("Username (login)", key="login_user")
        login_pw = st.text_input("Password", type="password", key="login_pw")
        if st.button("Login", key="login_btn"):
            if not login_user or not login_pw:
                st.error("Please enter both username and password.")
            else:
                if authenticate(login_user, login_pw):
                    st.session_state.logged_in = True
                    st.session_state.username = login_user
                    st.success(f"Logged in as {login_user}")
                else:
                    st.error("Login failed — check username/password")

    with tab_signup:
        st.subheader("Signup")
        new_user = st.text_input("Choose username", key="signup_user")
        new_pw = st.text_input("Choose password", type="password", key="signup_pw")
        new_pw_confirm = st.text_input("Confirm password", type="password", key="signup_pw_confirm")
        if st.button("Create account", key="signup_btn"):
            if not new_user or not new_pw:
                st.error("Provide both username and password")
            elif new_pw != new_pw_confirm:
                st.error("Passwords do not match")
            else:
                ok, msg = create_user(new_user, new_pw)
                if ok:
                    st.success(msg + " You can now log in.")
                else:
                    st.error(msg)

# ------------------------------------------
# LOGOUT
# ------------------------------------------
elif page == "Logout":
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.success("You have been logged out.")

# ------------------------------------------
# PREDICT
# ------------------------------------------
elif page == "Predict":
    if not st.session_state.logged_in:
        st.warning("Please login to use the Predict page.")
        st.stop()

    st.title("⚡ Predict Solar Power (Simple)")

    pred_kw = None
    used_source = "Manual"

    # If bundle present, show model inputs and a Predict button
    if bundle is not None:
        st.info("Model bundle found. Enter model inputs and press Predict.")
        features = bundle.get("features", [])
        with st.form(key="predict_form"):
            inputs = {}
            if features:
                cols = st.columns(len(features))
                for i, feat in enumerate(features):
                    with cols[i]:
                        inputs[feat] = st.number_input(feat, value=0.0, format="%.3f", key=f"input_{feat}")
            else:
                # fallback simple numeric input if features unknown
                inputs['x'] = st.number_input("Model input (single)", value=0.0, format="%.3f")
            submitted = st.form_submit_button("Predict")
        if submitted:
            try:
                df_in = pd.DataFrame([inputs])
                scaler = bundle.get("scaler", None)
                if scaler is not None:
                    X = scaler.transform(df_in)
                else:
                    X = df_in
                pred_kw = float(bundle["model"].predict(X)[0])
                used_source = "Model"
                st.success(f"Predicted Generated Power: {pred_kw:.2f} kW")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()
        else:
            st.info("Fill inputs and press Predict.")
            st.stop()

    else:
        # No model: allow user to enter a manual kW value
        st.warning("No ML model found. Enter predicted instantaneous power manually and press 'Use Manual Prediction'.")
        manual_kw = st.number_input("Manual predicted power (kW)", min_value=0.0, value=1.0, step=0.1)
        if st.button("Use Manual Prediction"):
            pred_kw = float(manual_kw)
            used_source = "Manual"
            st.success(f"Using manual predicted power: {pred_kw:.2f} kW")
        else:
            st.stop()

    # At this point we have pred_kw
    # Save to session history
    st.session_state.history.append({
        "timestamp": datetime.now().isoformat(),
        "user": st.session_state.username,
        "source": used_source,
        "pred_kw": pred_kw
    })

    # -------------------------
    # SIMPLE ENERGY TABLE + SLIDER
    # -------------------------
    st.markdown("---")
    st.markdown("### 🔋 Energy Needed by Common Appliances")

    data = []
    for name, kw, hrs in APPLIANCES:
        energy = kw * hrs
        data.append([name, kw, hrs, energy])

    df = pd.DataFrame(data, columns=["Appliance", "Power (kW)", "Hours Used", "Energy Required (kWh)"])
    st.dataframe(df, use_container_width=True)

    st.markdown("---")
    st.markdown("### ☀️ Select Sunlight Hours (to convert kW → kWh)")

    sun_hours = st.slider("Useful sunlight hours", min_value=0.5, max_value=12.0, value=4.0, step=0.25)
    predicted_kwh = pred_kw * sun_hours

    st.info(f"Estimated available energy: **{predicted_kwh:.2f} kWh** ({pred_kw:.2f} kW × {sun_hours:.2f} h)")

    # Which appliances can run?
    st.markdown("### 🟢 Appliances That CAN Run")
    can = df[df["Energy Required (kWh)"] <= predicted_kwh]
    if can.empty:
        st.write("None of the listed appliances fit within the predicted energy.")
    else:
        st.table(can[["Appliance", "Energy Required (kWh)"]].reset_index(drop=True))

    st.markdown("### 🔴 Appliances That CANNOT Run")
    cannot = df[df["Energy Required (kWh)"] > predicted_kwh]
    if cannot.empty:
        st.write("All listed appliances can run with the predicted energy.")
    else:
        st.table(cannot[["Appliance", "Energy Required (kWh)"]].reset_index(drop=True))

    st.markdown("---")
    st.write(f"**Summary:** {len(can)} appliance(s) can run, {len(cannot)} cannot run. (Prediction source: {used_source})")

# ------------------------------------------
# DASHBOARD
# ------------------------------------------
elif page == "Dashboard":
    if not st.session_state.logged_in:
        st.warning("Please login to view the Dashboard.")
        st.stop()

    st.title("📊 Dashboard — Your Recent Predictions")
    hist = pd.DataFrame(st.session_state.history)
    if hist.empty:
        st.info("No predictions yet in this session. Make a prediction on the Predict page.")
    else:
        user_hist = hist[hist["user"] == st.session_state.username]
        if user_hist.empty:
            st.info("You have no predictions recorded in this session yet.")
        else:
            user_hist = user_hist.sort_values("timestamp", ascending=True)
            st.subheader("Your prediction history (this session)")
            st.dataframe(user_hist.reset_index(drop=True).style.format({"pred_kw":"{:.3f}"}))
            st.subheader("Predicted power over time")
            try:
                chart_df = user_hist.set_index("timestamp")["pred_kw"].astype(float)
                st.line_chart(chart_df)
            except Exception:
                st.write("Chart not available for this history format.")

# ------------------------------------------
# ABOUT US
# ------------------------------------------
elif page == "About Us":
    st.title("About Us")
    st.markdown(
        """
        **Solar Predictor — Simple Version**

        This app is a compact tool to help students and small system owners estimate available solar energy and
        check which common household appliances can be run on that energy.

        **Features**
        - Manual or model-based prediction (place `solar_model_top5.joblib` in folder to enable model)
        - Simple conversion from kW → kWh using a sunlight-hours slider
        - Pre-defined common-appliance energy table (editable in code)
        - Dashboard shows session history of predictions

        **Notes for teachers / graders**
        - The model bundle (if provided) should be a `joblib` dump containing: `{'model', 'scaler'(optional), 'features'}`.
        - This version intentionally stays simple and easy to grade.
        """
    )

# ------------------------------------------
# Footer
# ------------------------------------------
st.markdown("---")
st.caption("Built with ❤️ — keep the model bundle in the app folder to enable model predictions.")
