# -*- coding: utf-8 -*-
"""
สร้างกราฟและตัวเลขทั้งหมดที่ใช้ใน README

รันจากโฟลเดอร์หลักของโปรเจกต์ (ต้องมีไฟล์ใน dataset/ ก่อน):
    python src/find_insight/readme_figures.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

DATA = Path("dataset")
OUT = Path("docs/images")
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#c4c4c4"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DONE = "เสร็จสิ้น"

EN = {
    "ถนน": "Roads", "ทางเท้า": "Sidewalks", "ความปลอดภัย": "Safety",
    "แสงสว่าง": "Street lighting", "ความสะอาด": "Cleanliness",
    "กีดขวาง": "Obstructions", "ร้องเรียน": "General complaint",
    "จราจร": "Traffic", "ท่อระบายน้ำ": "Drains", "น้ำท่วม": "Flooding",
    "ป้าย": "Signs", "เสียงรบกวน": "Noise", "สะพาน": "Bridges",
    "ต้นไม้": "Trees", "คลอง": "Canals", "สายไฟ": "Overhead cables",
}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK, "axes.edgecolor": GRID, "savefig.facecolor": "white",
})


def frame(title, subtitle, size=(9, 5.2)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(top=0.84, left=0.17, right=0.96, bottom=0.12)
    fig.text(0.03, 0.945, title, fontsize=15, fontweight="bold")
    fig.text(0.03, 0.893, subtitle, fontsize=10.5, color=INK2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def hbar(ax, labels, values, colors, fmt):
    ax.barh(labels, values, height=0.56, color=colors)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, max(values) * 1.12)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.012, i, fmt(v), va="center", color=INK)


# ---------- โหลดข้อมูล ----------
df = pd.read_csv(DATA / "df_clean_organization.csv", low_memory=False)
df["opened"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["last"] = pd.to_datetime(df["last_activity"], errors="coerce")
df[["lon", "lat"]] = df["coords"].str.extract(
    r"(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)").astype(float)
# 1 เรื่องมีได้หลายประเภท จึงแยกเป็น 1 แถวต่อ 1 ประเภท
df["kind"] = df["type"].str.replace(r"[{}]", "", regex=True).str.split(",")
kinds = df.explode("kind")
kinds["kind"] = kinds["kind"].str.strip()
kinds = kinds[kinds["kind"] != ""]
print(f"reports {len(df):,}  {df.opened.min():%Y-%m-%d} to {df.opened.max():%Y-%m-%d}")

# ---------- 1) ประเภทที่ถูกแจ้งมากที่สุด ----------
top = kinds["kind"].value_counts()
share = top / len(df) * 100
print(share.head(10).round(1).to_string())
t10 = share.head(10)
fig, ax = frame("Roads come up in more than a third of all reports",
                f"Share of {len(df):,} reports tagged with each type. One report can have several types.")
hbar(ax, [EN[k] for k in t10.index], t10.values,
     [BLUE] + [MUTED] * 9, lambda v: f"{v:.0f}%")
save(fig, "top-types.png")

# ---------- 2) ปิดเรื่องได้ภายใน 30 วัน ----------
# ตัดเรื่องที่แจ้งใน 90 วันสุดท้ายออก เพราะยังมีเวลาไม่พอให้ปิด
cut = df["opened"].max() - pd.Timedelta(days=90)


def closed_30(d):
    days = (d["last"] - d["opened"]).dt.total_seconds() / 86400
    return (d["state"] == DONE) & (days <= 30)


old = df[df["opened"] <= cut]
overall = closed_30(old).mean() * 100
ok = kinds[kinds["opened"] <= cut].assign(c30=closed_30)
g = ok.groupby("kind")["c30"].agg(["mean", "size"])
g = g[g["size"] >= 20000].sort_values("mean")
print(f"closed in 30 days, all types {overall:.1f}%  n={len(old):,}")
print((g["mean"] * 100).round(1).to_string())
by_year = old.groupby(old["opened"].dt.year).apply(
    lambda d: closed_30(d).mean() * 100, include_groups=False)
print(by_year.round(1).to_string())
fig, ax = frame("Street lighting is the slowest problem to close",
                f"Reports closed within 30 days, for types with at least 20,000 reports. All types: {overall:.0f}%.",
                size=(9, 6.6))
fig.subplots_adjust(top=0.87, bottom=0.03)
hbar(ax, [EN[k] for k in g.index], g["mean"].values * 100,
     [ORANGE] + [MUTED] * (len(g) - 1), lambda v: f"{v:.0f}%")
save(fig, "closed-in-30-days.png")

# ---------- 3) PM2.5 กับเรื่องร้องเรียน PM2.5 ----------
pm = pd.read_csv(DATA / "bkk_pm25_daily_2023_all_fast.csv")
pm["date"] = pd.to_datetime(pm["date"])
print("distinct PM2.5 values per day:", pm.groupby("date")["pm2_5"].nunique().median())
daily = pm.groupby("date")["pm2_5"].mean()
asked = kinds[kinds["kind"] == "PM2.5"]
asked = asked.groupby(asked["opened"].dt.normalize()).size().rename("reports")
last_full_day = df["opened"].max().normalize() - pd.Timedelta(days=1)
j = pd.concat([daily, asked], axis=1).loc["2023-01-01":last_full_day]
j = j.fillna({"reports": 0}).dropna()
r = j["pm2_5"].corr(j["reports"])
slope, icept = np.polyfit(j["pm2_5"], j["reports"], 1)
print(f"PM2.5 vs reports: n={len(j)} r={r:.3f} R2={r*r:.3f} slope={slope:.3f}")
fig, ax = frame("Dustier days bring only slightly more PM2.5 complaints",
                f"Each dot is one day, {len(j)} days from Jan 2023 to Jan 2025. r = {r:.2f}, R² = {r*r:.2f}.")
fig.subplots_adjust(left=0.09, top=0.80, bottom=0.13)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.scatter(j["pm2_5"], j["reports"], s=34, color=BLUE, alpha=0.55,
           edgecolor="white", linewidth=0.8)
x = np.array([j["pm2_5"].min(), j["pm2_5"].max()])
ax.plot(x, slope * x + icept, color=ORANGE, lw=2)
ax.text(x[1], slope * x[1] + icept + 2.2, "linear fit", ha="right", color=INK2)
ax.set_xlabel("Average PM2.5 across Bangkok that day (µg/m³)")
ax.text(0, 1.015, "PM2.5 complaints that day", transform=ax.transAxes, color=INK2)
ax.set_ylim(bottom=-1)
save(fig, "pm25-vs-complaints.png")

# ---------- 4) DBSCAN ----------
# ค่าเดียวกับในแอป แต่ล็อก random_state ให้ได้ผลเดิมทุกครั้ง
s = df.dropna(subset=["lat", "lon"]).sample(30000, random_state=42)
s["c"] = DBSCAN(eps=0.002, min_samples=10).fit(s[["lat", "lon"]].to_numpy()).labels_
sizes = s.loc[s["c"] >= 0, "c"].value_counts()
noise = (s["c"] < 0).mean() * 100
big = sizes.iloc[0] / len(s) * 100
print(f"DBSCAN clusters={len(sizes)} noise={noise:.1f}% biggest={big:.1f}%")
fig, ax = frame("The centre of the city merges into one giant cluster",
                f"DBSCAN on 30,000 sampled reports: {len(sizes)} clusters, {noise:.0f}% noise. Points within about 220 m link up.",
                size=(9, 7.4))
fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.03)
for mask, color, size, label in [
    (s["c"] < 0, MUTED, 3, "Noise"),
    ((s["c"] >= 0) & (s["c"] != sizes.index[0]), BLUE, 4, "Other clusters"),
    (s["c"] == sizes.index[0], ORANGE, 4, f"Largest cluster ({big:.0f}% of points)"),
]:
    ax.scatter(s.loc[mask, "lon"], s.loc[mask, "lat"], s=size, color=color,
               linewidth=0, label=label)
ax.set_aspect(1 / np.cos(np.radians(13.75)))
ax.set_xlim(100.32, 100.94)
ax.set_ylim(13.49, 13.96)
ax.axis("off")
ax.legend(loc="lower right", frameon=False, markerscale=4, labelcolor=INK)
save(fig, "dbscan-clusters.png")
