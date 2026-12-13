"""Web app. Run: streamlit run app.py"""
import json
import pandas as pd
import streamlit as st
from common import CITY_TIERS, DEPARTMENTS, EDUCATION, MODEL, REPORTS
from predict import predict

st.set_page_config(page_title="Salary forecaster", page_icon="💼")
st.title("Employee salary forecaster")
if not MODEL.exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()

single, batch, perf_tab = st.tabs(["One employee", "Many employees", "Model accuracy"])

with single:
    a, b = st.columns(2)
    age = a.number_input("Age", 18, 65, 28)
    exp = b.number_input("Years of experience", 0.0, 40.0, 5.0, 0.5)
    edu = a.selectbox("Education", EDUCATION, index=1)
    dept = b.selectbox("Department", DEPARTMENTS)
    level = a.slider("Job level", 1, 6, 2)
    city = b.selectbox("City tier", CITY_TIERS)
    rating = a.slider("Performance rating", 1, 5, 3)
    certs = b.slider("Certifications", 0, 8, 1)

    if exp > age - 18:
        st.warning("Experience is too high for this age. Check both values.")
    else:
        row = dict(age=age, years_experience=exp, education=edu, department=dept,
                   job_level=level, city_tier=city, performance_rating=rating,
                   certifications=certs)
        out = predict(pd.DataFrame([row])).iloc[0]
        st.metric("Predicted annual salary", f"₹{out.predicted_lpa:.2f} lakh")
        st.caption(f"Likely range: ₹{out.low_lpa:.2f} to ₹{out.high_lpa:.2f} lakh (about 80%)")

        st.subheader("What if experience grows?")
        future = pd.DataFrame([{**row, "age": age + i, "years_experience": exp + i}
                               for i in range(6)])
        chart = predict(future).assign(years_from_now=range(6))
        st.line_chart(chart, x="years_from_now", y="predicted_lpa")
        st.caption("Same job level and rating. Excludes inflation, raises policy and market changes.")

with batch:
    file = st.file_uploader("Upload a CSV with the same columns as the training data", type="csv")
    if file:
        try:
            result = predict(pd.read_csv(file))
            st.dataframe(result)
            st.download_button("Download predictions", result.to_csv(index=False), "predictions.csv")
        except ValueError as err:
            st.error(str(err))

with perf_tab:
    st.json(json.loads((REPORTS / "metrics.json").read_text()))
    st.dataframe(pd.read_csv(REPORTS / "model_comparison.csv"))
    for name in ["actual_vs_predicted", "feature_importance", "eda"]:
        if (REPORTS / f"{name}.png").exists():
            st.image(str(REPORTS / f"{name}.png"))
