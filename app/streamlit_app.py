"""Search UI and experiment browser."""
import json
import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Multilingual Product Search", page_icon="🔎", layout="wide")
st.title("Multilingual Product Search")
base = os.getenv("SEARCH_API", "http://127.0.0.1:8000").rstrip("/")
search_tab, experiments_tab = st.tabs(["Search", "Experiments"])


def render(response: dict) -> None:
    st.caption(f"{response['method']} · {response['latency_ms']:.2f} ms")
    if not response["results"]:
        st.info("No products matched this query.")
    for product in response["results"]:
        with st.container(border=True):
            st.text(product["title"])
            st.caption(f"{product['product_id']} · Score {product['score']:.4f}")
            if product["description"]:
                st.text(product["description"])


with search_tab:
    try:
        health = httpx.get(f"{base}/health", timeout=3)
        health.raise_for_status()
        methods = health.json()["methods"]
    except httpx.HTTPError:
        methods = []
        st.error("The search API is unavailable. Start the FastAPI service and reload this page.")
    if methods:
        compare = st.toggle("Compare two methods", value=True)
        with st.form("search"):
            query = st.text_input("Product query", placeholder="hiking ke liye laal backpack")
            left = st.selectbox("Retrieval method", methods, index=methods.index("bm25") if "bm25" in methods else 0)
            right = None
            if compare:
                preferred = "zero_shot" if "zero_shot" in methods else methods[-1]
                right = st.selectbox("Comparison method", methods, index=methods.index(preferred))
            k = st.slider("Results", 1, 30, 10)
            submit = st.form_submit_button("Search", type="primary")
        if submit:
            path = "compare" if compare else "search"
            payload = {"query": query, "k": k, **({"left": left, "right": right} if compare else {"method": left})}
            try:
                response = httpx.post(f"{base}/{path}", json=payload, timeout=120)
                if response.status_code == 422:
                    st.error("Enter a searchable query of up to 512 characters and choose available methods.")
                else:
                    response.raise_for_status()
                    result = response.json()
                    if compare:
                        cols = st.columns(2)
                        for col, side in zip(cols, ("left", "right")):
                            with col:
                                render(result[side])
                    else:
                        render(result)
            except httpx.HTTPError:
                st.error("Search failed. Check the API status and try again.")

with experiments_tab:
    path = Path(os.getenv("SEARCH_RESULTS", "results/local/smoke"))
    summary = path / "test_summary.json"
    if summary.exists():
        rows = json.loads(summary.read_text(encoding="utf-8"))
        origin = st.selectbox("Query origin", sorted({r["origin"] for r in rows}))
        subset = [r for r in rows if r["origin"] == origin]
        slice_name = st.selectbox("Query slice", sorted({r["slice"] for r in subset}))
        table = pd.DataFrame.from_records(r for r in subset if r["slice"] == slice_name)
        st.dataframe(table.drop(columns=["origin", "slice", "split"]), hide_index=True)
        chart = path / f"quality_latency_{origin}.png"
        if chart.exists() and slice_name == "all":
            st.image(str(chart))
    else:
        st.info("Run a configured experiment to populate the results browser.")
