import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="Edu Track", page_icon="🎓", layout="wide")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

SEMESTERS = ["Sem 1", "Sem 2", "Sem 3", "Sem 4"]
GRADE_BINS = [-1, 40, 50, 60, 70, 80, 100]
GRADE_LABELS = ["F", "D", "C", "B", "A", "A+"]
REQUIRED_COLS = ["Semester", "Subject", "Total_Marks", "Attendance_Percentage"]


# ---------------------------------------------------------------- data layer
@st.cache_data
def generate_dataset() -> pd.DataFrame:
    """Same simulated dataset as the notebook (seed 42)."""
    np.random.seed(42)
    subjects = ["Mathematics", "Physics", "Computer Science", "English", "Chemistry"]
    base = {"Mathematics": 68, "Physics": 66, "Computer Science": 75, "English": 60, "Chemistry": 58}
    growth = {"Mathematics": 4.5, "Physics": 4.0, "Computer Science": 5.5, "English": 3.0, "Chemistry": 3.2}

    rows = []
    for s_idx, sem in enumerate(SEMESTERS):
        for subj in subjects:
            marks = base[subj] + growth[subj] * s_idx + np.random.normal(0, 2.5)
            marks = float(np.clip(marks, 0, 100))
            total_classes = np.random.randint(55, 65)
            attend_rate = np.clip(0.7 + 0.05 * s_idx + np.random.normal(0, 0.05), 0.6, 1.0)
            attended = int(total_classes * attend_rate)
            rows.append({
                "Semester": sem,
                "Subject": subj,
                "Internal_Marks": round(marks * 0.3, 1),
                "External_Marks": round(marks * 0.7, 1),
                "Total_Marks": round(marks, 1),
                "Total_Classes": total_classes,
                "Classes_Attended": attended,
                "Attendance_Percentage": round(attended / total_classes * 100, 1),
            })
    return pd.DataFrame(rows)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Validation + derived columns (grade, at-risk flag, semester index)."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV me ye columns missing hain: {', '.join(missing)}")
    df = df.dropna(subset=REQUIRED_COLS).copy()
    if not df["Total_Marks"].between(0, 100).all():
        raise ValueError("Total_Marks 0 se 100 ke beech hone chahiye.")
    if df.duplicated(subset=["Semester", "Subject"]).any():
        raise ValueError("Duplicate (Semester, Subject) records mile.")
    df["Grade"] = pd.cut(df["Total_Marks"], bins=GRADE_BINS, labels=GRADE_LABELS)
    df["At_Risk"] = (df["Total_Marks"] < 40) | (df["Attendance_Percentage"] < 75)
    return df.reset_index(drop=True)


def ordered_semesters(df: pd.DataFrame):
    """Semesters in natural order (Sem 1, Sem 2, ...)."""
    sems = df["Semester"].unique().tolist()
    return sorted(sems, key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0))


@st.cache_data
def forecast(df: pd.DataFrame, semesters: tuple, subjects: tuple):
    sem_index = {s: i + 1 for i, s in enumerate(semesters)}
    d = df.assign(Sem_Index=df["Semester"].map(sem_index))
    preds, rows = {}, []
    for subj in subjects:
        sub = d[d["Subject"] == subj]
        X, y = sub[["Sem_Index"]].values, sub["Total_Marks"].values
        model = LinearRegression().fit(X, y)
        pred = float(np.clip(model.predict(np.array([[len(semesters) + 1]]))[0], 0, 100))
        preds[subj] = pred
        rows.append({
            "Subject": subj, "Slope": model.coef_[0], "Intercept": model.intercept_,
            "R2": r2_score(y, model.predict(X)), "MAE": mean_absolute_error(y, model.predict(X)),
            "Next_Sem_Forecast": pred,
        })
    pred_df = pd.DataFrame(preds.items(), columns=["Subject", "Predicted_Next_Sem_Marks"])
    return d, preds, pred_df, pd.DataFrame(rows).round(2)


def suggest(marks_latest, trend, att_latest, pred_next):
    tips = []
    if marks_latest < 65:
        tips.append("Marks lowest tier me hain — focused revision / remedial sessions rakhein.")
    if trend < 8:
        tips.append(f"Growth slow hai ({trend:+.1f} pts Sem 1 se) — study approach badlein, practice tests badhayein.")
    if att_latest < 75:
        tips.append(f"Attendance {att_latest:.1f}% hai, 75% se kam — regular attendance par dhyan dein.")
    if pred_next >= 95:
        tips.append("Forecast ceiling ke paas hai — pace banaye rakhein aur advanced work karein.")
    return tips or ["On track — current routine jaari rakhein."]


def show(fig):
    st.pyplot(fig, clear_figure=True)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🎓 Edu Track")
st.sidebar.caption("Student Result & Performance Analysis")

source = st.sidebar.radio("Data source", ["Sample dataset", "Upload CSV"])
raw = None
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV file", type="csv")
    st.sidebar.caption("Required columns: " + ", ".join(REQUIRED_COLS))
    if up is not None:
        raw = pd.read_csv(up)
    else:
        st.info("Sidebar se CSV upload karein, ya 'Sample dataset' chunein.")
        st.stop()
else:
    raw = generate_dataset()

try:
    df = prepare(raw)
except ValueError as e:
    st.error(str(e))
    st.stop()

semesters = ordered_semesters(df)
subjects = df["Subject"].unique().tolist()
if len(semesters) < 2:
    st.error("Analysis ke liye kam se kam 2 semesters ka data chahiye.")
    st.stop()

sel_subjects = st.sidebar.multiselect("Subjects", subjects, default=subjects)
if not sel_subjects:
    st.warning("Kam se kam ek subject select karein.")
    st.stop()
df = df[df["Subject"].isin(sel_subjects)].reset_index(drop=True)
subjects = sel_subjects

pivot = df.pivot(index="Semester", columns="Subject", values="Total_Marks").reindex(semesters)[subjects]
att_pivot = df.pivot_table(index="Semester", columns="Subject", values="Attendance_Percentage",
                           aggfunc="mean").reindex(semesters)[subjects]
subject_avg = df.groupby("Subject")["Total_Marks"].mean().sort_values(ascending=False)
latest_sem, first_sem = semesters[-1], semesters[0]
latest = df[df["Semester"] == latest_sem].sort_values("Total_Marks", ascending=False)
at_risk = df[df["At_Risk"]]
d_idx, predictions, pred_df, reg_df = forecast(df, tuple(semesters), tuple(subjects))
next_label = f"Sem {len(semesters) + 1}"

# ---------------------------------------------------------------- header + KPIs
st.title("Edu Track — Student Result & Performance Analysis")
st.caption("Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn  |  BRCM CET, Bahal — CSE Dept.")

growth_pts = pivot.iloc[-1].mean() - pivot.iloc[0].mean()
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Overall average", f"{df['Total_Marks'].mean():.1f}%")
k2.metric("Avg attendance", f"{df['Attendance_Percentage'].mean():.1f}%")
k3.metric(f"Growth ({first_sem}→{latest_sem})", f"{growth_pts:+.1f} pts")
k4.metric("At-risk records", f"{len(at_risk)} / {len(df)}")
k5.metric(f"Predicted {next_label} avg", f"{pred_df['Predicted_Next_Sem_Marks'].mean():.1f}%")

tabs = st.tabs(["📊 Overview", "📈 Trends", "🕒 Attendance", "⚠️ Risk", "🔮 Prediction", "💡 Suggestions", "📁 Data & Export"])

# ---------------------------------------------------------------- Overview
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average marks by subject")
        st.dataframe(subject_avg.round(1).rename("Avg Marks (%)"), width="stretch")
        st.success(f"Strongest: **{subject_avg.idxmax()}** ({subject_avg.max():.1f}%)")
        st.warning(f"Needs attention: **{subject_avg.idxmin()}** ({subject_avg.min():.1f}%)")
    with c2:
        st.subheader("Average marks by semester")
        st.dataframe(df.groupby("Semester")["Total_Marks"].mean().reindex(semesters).round(1)
                     .rename("Avg Marks (%)"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=latest, x="Subject", y="Total_Marks", hue="Subject", legend=False,
                    palette="viridis", ax=ax)
        ax.set(title=f"Subject-wise Marks in {latest_sem}", ylabel="Marks (%)", xlabel="", ylim=(0, 100))
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig.tight_layout(); show(fig)
    with c2:
        contribution = df.groupby("Subject")["Total_Marks"].sum()
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(contribution, labels=contribution.index, autopct="%1.1f%%",
               colors=sns.color_palette("viridis", len(contribution)))
        ax.set_title("Overall Contribution by Subject (All Semesters)")
        fig.tight_layout(); show(fig)

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=df, x="Subject", y="Total_Marks", hue="Subject", legend=False,
                    palette="viridis", ax=ax)
        ax.set(title="Marks Consistency / Spread by Subject", ylabel="Marks (%)", xlabel="")
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig.tight_layout(); show(fig)
    with c2:
        angles = np.linspace(0, 2 * np.pi, len(subjects), endpoint=False).tolist()
        vals = latest.groupby("Subject")["Total_Marks"].mean().reindex(subjects).tolist()
        vals += vals[:1]; angles += angles[:1]
        fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
        ax.plot(angles, vals, linewidth=2)
        ax.fill(angles, vals, alpha=0.3)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(subjects); ax.set_ylim(0, 100)
        ax.set_title(f"Subject Strength Radar — {latest_sem}", y=1.08)
        fig.tight_layout(); show(fig)

# ---------------------------------------------------------------- Trends
with tabs[1]:
    fig, ax = plt.subplots(figsize=(9, 5))
    for subj in subjects:
        ax.plot(pivot.index, pivot[subj], marker="o", label=subj)
    ax.set(title="Semester-wise Performance Trend (Total Marks %)", xlabel="Semester",
           ylabel="Marks (%)", ylim=(0, 100))
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout(); show(fig)

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.heatmap(pivot.T, annot=True, fmt=".1f", cmap="YlGnBu",
                    cbar_kws={"label": "Total marks (%)"}, ax=ax)
        ax.set(title="Heatmap of Total Marks by Subject and Semester", xlabel="", ylabel="")
        fig.tight_layout(); show(fig)
    with c2:
        g = (pivot.iloc[-1] - pivot.iloc[0])
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=g.index, y=g.values, hue=g.index, legend=False, palette="viridis", ax=ax)
        ax.set(title=f"Growth in Marks: {first_sem} → {latest_sem}",
               ylabel="Growth (percentage points)", xlabel="")
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig.tight_layout(); show(fig)

    if len(subjects) > 1:
        st.subheader("Inter-subject marks correlation")
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(pivot.corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True, ax=ax)
        fig.tight_layout(); show(fig)

# ---------------------------------------------------------------- Attendance
with tabs[2]:
    corr = df[["Attendance_Percentage", "Total_Marks"]].corr().iloc[0, 1]
    st.metric("Attendance ↔ Marks correlation", f"{corr:.2f}")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.regplot(data=df, x="Attendance_Percentage", y="Total_Marks", ax=ax,
                    scatter_kws={"color": "teal"}, line_kws={"color": "orange"})
        ax.set_title("Attendance vs Marks")
        fig.tight_layout(); show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(8, 5))
        for subj in subjects:
            ax.plot(att_pivot.index, att_pivot[subj], marker="s", label=subj)
        ax.set(title="Semester-wise Attendance Trend", xlabel="Semester",
               ylabel="Attendance (%)", ylim=(50, 100))
        ax.legend(fontsize=8)
        fig.tight_layout(); show(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=df, x="Semester", y="Attendance_Percentage", hue="Subject",
                order=semesters, palette="viridis", ax=ax)
    ax.axhline(75, color="red", linestyle="--", label="75% threshold")
    ax.set(title="Attendance by Subject and Semester vs 75% Threshold",
           ylabel="Attendance (%)", ylim=(0, 100))
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout(); show(fig)

    st.subheader("Average marks by attendance band")
    bands = pd.cut(df["Attendance_Percentage"], bins=[0, 70, 75, 80, 101], right=False,
                   labels=["Below 70 %", "70 - 74.9 %", "75 - 79.9 %", "80 % and above"])
    band_tbl = (df.groupby(bands, observed=True)
                  .agg(Records=("Total_Marks", "size"), Avg_Marks=("Total_Marks", "mean"),
                       Flagged=("At_Risk", "any")).round(1))
    st.dataframe(band_tbl, width="stretch")

# ---------------------------------------------------------------- Risk
with tabs[3]:
    st.write("Rule: **Total marks < 40** ya **attendance < 75%** → At risk.")
    st.metric("At-risk records", f"{len(at_risk)} / {len(df)}")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ok, bad = df[~df["At_Risk"]], df[df["At_Risk"]]
    ax.scatter(ok["Attendance_Percentage"], ok["Total_Marks"], color="seagreen",
               label=f"Not at risk ({len(ok)})")
    ax.scatter(bad["Attendance_Percentage"], bad["Total_Marks"], color="crimson", marker="x", s=60,
               label=f"At risk ({len(bad)})")
    ax.axvline(75, color="black", linestyle="--", linewidth=1)
    ax.axhline(40, color="black", linestyle=":", linewidth=1)
    ax.set(xlabel="Attendance (%)", ylabel="Total marks (%)",
           title="Records Flagged by the Rule-Based Risk Detector")
    ax.legend()
    fig.tight_layout(); show(fig)
    if len(at_risk):
        st.dataframe(at_risk[["Semester", "Subject", "Total_Marks", "Attendance_Percentage"]],
                     width="stretch")
    else:
        st.success("Koi at-risk record nahi mila 🎉")

# ---------------------------------------------------------------- Prediction
with tabs[4]:
    st.write(f"Linear Regression se har subject ke **{next_label}** marks ka forecast.")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(pred_df.round(1), width="stretch", hide_index=True)
    with c2:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=pred_df, x="Subject", y="Predicted_Next_Sem_Marks", hue="Subject",
                    legend=False, palette="viridis", ax=ax)
        ax.set(title=f"Predicted Marks — {next_label}", ylabel="Predicted Marks (%)",
               xlabel="", ylim=(0, 100))
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig.tight_layout(); show(fig)

    st.subheader("Regression details")
    st.dataframe(reg_df, width="stretch", hide_index=True)

    st.subheader("Observed marks, fitted line and forecast")
    n = len(subjects)
    cols = min(3, n)
    nrows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(4.3 * cols, 3.5 * nrows), sharey=True, squeeze=False)
    xs = np.arange(1, len(semesters) + 2)
    for ax, subj in zip(axes.ravel(), subjects):
        sub = d_idx[d_idx["Subject"] == subj]
        row = reg_df[reg_df["Subject"] == subj].iloc[0]
        ax.scatter(sub["Sem_Index"], sub["Total_Marks"], color="black", label="Observed")
        ax.plot(xs, row["Intercept"] + row["Slope"] * xs, color="gray", label="Fitted line")
        ax.scatter([len(semesters) + 1], [predictions[subj]], marker="*", s=150,
                   color="crimson", label=f"{next_label} forecast")
        ax.set_title(f"{subj} (R²={row['R2']:.2f})"); ax.set_xticks(xs); ax.set_ylim(40, 105)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.tight_layout(); show(fig)

# ---------------------------------------------------------------- Suggestions
with tabs[5]:
    for subj in subjects:
        m = pivot.loc[latest_sem, subj]
        t = m - pivot.loc[first_sem, subj]
        a = att_pivot.loc[latest_sem, subj]
        with st.expander(f"{subj} — {latest_sem}: {m:.1f}% | forecast {next_label}: {predictions[subj]:.1f}%",
                         expanded=True):
            for tip in suggest(m, t, a, predictions[subj]):
                st.markdown(f"- {tip}")

# ---------------------------------------------------------------- Data & Export
with tabs[6]:
    st.subheader("Cleaned dataset")
    st.dataframe(df, width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Marks dataset (CSV)", df.to_csv(index=False).encode(),
                       "edutrack_marks_dataset.csv", "text/csv")
    c2.download_button("⬇️ Predictions (CSV)", pred_df.to_csv(index=False).encode(),
                       "edutrack_predictions.csv", "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Marks_Data", index=False)
        pred_df.to_excel(writer, sheet_name="Predictions", index=False)
        at_risk.to_excel(writer, sheet_name="At_Risk_Students", index=False)
    c3.download_button("⬇️ Full report (Excel)", buf.getvalue(), "edutrack_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
