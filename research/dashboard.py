"""Standalone non-biometric research dashboard."""
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
from distortion_severity import metrics

st.set_page_config(page_title="Image Quality Research Lab", layout="wide")
st.title("Image Quality Research Lab")
st.caption("Synthetic, non-biometric images | Full-reference quality metrics | Research demonstration")

def sample(seed, index):
    rng = np.random.default_rng(seed)
    for _ in range(index):
        a = cv2.resize(rng.integers(30,220,(16,16),dtype=np.uint8),(128,128),interpolation=cv2.INTER_CUBIC)
        for _ in range(8):
            x,y = map(int,rng.integers(0,128,2))
            cv2.circle(a,(x,y),int(rng.integers(4,25)),int(rng.integers(0,256)),-1)
        noise = rng.standard_normal(a.shape)
    return a, noise

def distort(a, noise, name, level):
    if level == 0 or name == "None":
        return a.copy()
    t = level / 10
    clip = lambda z: np.clip(z,0,255).astype(np.uint8)
    if name == "low_light": return clip(a*(1-.8*t))
    if name == "overexposure": return clip(a*(1+t))
    if name == "blur": return cv2.GaussianBlur(a,(0,0),4*t)
    if name == "noise": return clip(a+40*t*noise)
    size = round(128*(1-.875*t))
    return cv2.resize(cv2.resize(a,(size,size),interpolation=cv2.INTER_AREA),(128,128),interpolation=cv2.INTER_LINEAR)

def show_csv(name):
    p = ROOT / "results" / name
    if not p.exists():
        st.warning(f"Missing result: {name}")
        return
    df = pd.read_csv(p)
    st.caption(f"{len(df):,} recorded rows")
    st.dataframe(df.head(500), use_container_width=True)
    st.download_button("Download full CSV", p.read_bytes(), file_name=name, mime="text/csv", key=name)

live, results, resources = st.tabs(["Interactive image lab","Recorded experiments","Resource benchmark"])
with live:
    seed = st.number_input("Random seed", min_value=0,max_value=2147483647,value=42)
    index = st.slider("Synthetic image number",1,100,1)
    options = ["None","low_light","overexposure","blur","noise","low_resolution"]
    c1,c2 = st.columns(2)
    with c1:
        first = st.selectbox("First distortion",options,index=1)
        l1 = st.slider("First severity",0,10,5)
    with c2:
        second = st.selectbox("Second distortion",options)
        l2 = st.slider("Second severity",0,10,0)
    a,n = sample(int(seed),index)
    b = distort(distort(a,n,first,l1),n,second,l2)
    c1,c2 = st.columns(2)
    c1.image(a,caption="Reference",clamp=True,width=320)
    c2.image(b,caption="Distorted",clamp=True,width=320)
    mse,psnr,ssim = metrics(a,b)
    x,y = a.astype(float).ravel(),b.astype(float).ravel()
    nrmse = np.linalg.norm(x-y)/np.linalg.norm(x)
    pearson = np.corrcoef(x,y)[0,1] if x.std()>0 and y.std()>0 else float("nan")
    for col,(label,value) in zip(st.columns(5),[("MSE",mse),("PSNR (dB)",psnr),("SSIM",ssim),("NRMSE",nrmse),("Pearson r",pearson)]):
        col.metric(label,f"{value:.4f}")
    st.caption("Live demonstration uses the single-distortion severity protocol; sequential combinations are illustrative and not necessarily identical to the recorded combined-distortion protocol. Lower MSE/NRMSE and higher SSIM/PSNR generally indicate closer agreement with the reference.")
with results:
    groups = {
        "Environmental quality": ["environmental_quality.csv","environmental_statistical_summary.csv"],
        "Distortion severity": ["distortion_severity.csv","severity_summary.csv"],
        "Combined distortions": ["combined_distortion.csv","combined_cell_summary.csv","combined_pair_summary.csv"],
        "Metric comparison": ["metric_comparison.csv","metric_summary.csv","metric_sensitivity.csv","metric_correlation.csv"],
        "Reproducibility": ["reproducibility_analysis.csv","seed_level_summary.csv","seed_stability.csv","image_rank_consistency.csv"],
    }
    group = st.selectbox("Experiment",list(groups))
    for name in groups[group]:
        with st.expander(name):
            show_csv(name)
    graphs = sorted((ROOT / "graphs").glob("*.png"))
    if graphs:
        selected = st.selectbox("Recorded research figure",graphs,format_func=lambda p:p.stem.replace("_"," "))
        st.image(str(selected))
with resources:
    st.info("Recorded generic matrix multiplication benchmark; not facial recognition inference or a live hardware measurement.")
    show_csv("statistical_summary.csv")
    show_csv("synthetic_resource_metrics.csv")
    for name in ["latency","throughput","cpu","memory"]:
        p = ROOT / "graphs" / (name+".png")
        if p.exists(): st.image(str(p))
