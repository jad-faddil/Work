import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_poisson_deviance, r2_score
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')

base = "Life_tables/Winter_predictions/"

# 1. Load predictions
glm_weekly = pd.read_parquet(base + "dep_glm_predictions.parquet")
glm_weekly["Departement"] = glm_weekly["Departement"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
comp = glm_weekly.rename(columns={"Expected_deps": "Pred_GLM","Expected_deps_normal": "Pred_GLM_Normal"})[["Departement", "Season_year", "Week", "Observed", "Pred_GLM", "Pred_GLM_Normal"]]

age_df = pd.read_parquet(base + "dep_glm_age_predictions.parquet")
age_df["Departement"] = age_df["Departement"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)

# 2. Metric calculation function
def compute_metrics(df, obs_col, pred_col, pred_normal_col):
    obs = df[obs_col].to_numpy(dtype=float)
    pred = np.clip(df[pred_col].to_numpy(dtype=float), 1e-6, None)
    pred_normal = df[pred_normal_col].to_numpy(dtype=float)
    obs_sum, pred_sum, pred_normal_sum = obs.sum(), pred.sum(), pred_normal.sum()
    abs_err = np.abs(pred - obs)

    model_dev = mean_poisson_deviance(obs, pred)
    null_dev = mean_poisson_deviance(obs, np.full_like(obs, max(obs.mean(), 1e-6)))

    return pd.Series({
        "Observed": obs_sum,
        "Predicted": pred_sum,
        "Predicted_normal" : pred_normal_sum,
        "Bias": pred_sum - obs_sum,
        "Cold_impact": pred_sum - pred_normal_sum,
        "Bias_pct": 100 * (pred_sum - obs_sum) / obs_sum if obs_sum > 0 else np.nan,
        "wMAPE_pct": 100 * abs_err.sum() / obs_sum if obs_sum > 0 else np.nan,
        "MAE_weekly": mean_absolute_error(obs, pred),
        "RMSE_weekly": np.sqrt(mean_squared_error(obs, pred)),
        "Poisson_dev": model_dev,
        "R2": r2_score(obs, pred) if len(obs) > 1 else np.nan,
        "Deviance_R2": 1.0 - (model_dev / null_dev) if null_dev > 0 else np.nan,
    })

def build_mortality_table(age_data, radix=100_000):
    tables = []
    for season_year, df_y in age_data.groupby("Season_year"):
        n_weeks = df_y["Week"].nunique()
        exposure_factor = n_weeks / 52.0  # 13/52 = 0.25 years

        # Aggregate deaths across all weeks & depts; average weekly population per age group
        grp = (
            df_y.groupby(["Season_year", "Week", "Age_group"], as_index=False, observed=True).agg(
            Population=("Population", "sum"), Observed=("Deaths", "sum"), Expected_weather=("Expected_weather", "sum"), Expected_normal=("Expected_normal", "sum")
            ).groupby(["Season_year", "Age_group"], as_index=False, observed=True).agg(
            Avg_Population=("Population", "mean"), Obs_Deaths=("Observed", "sum"), Pred_Deaths=("Expected_weather", "sum"), Norm_Deaths=("Expected_normal", "sum"))
        )

        # Parse exact interval width n_x from Age_group label (e.g., "20-24" -> 5, "45-47" -> 3)
        bounds = grp["Age_group"].astype(str).str.split("-", expand=True).astype(int)
        grp["x"] = bounds[0]
        grp["n"] = bounds[1] - bounds[0] + 1
        grp = grp.sort_values("x").reset_index(drop=True)

        # Compute annualized central rates m_x, annualized q_x, winter-period q_x, and survival l_x
        for prefix, d_col in [("Obs", "Obs_Deaths"), ("Pred", "Pred_Deaths"), ("Norm", "Norm_Deaths")]:
            # Annualized central death rate mx and interval death probability nqx (per 1,000)
            mx_ann = grp[d_col] / (grp["Avg_Population"] * exposure_factor)
            nqx_ann = 1.0 - np.exp(-grp["n"] * mx_ann)

            # 13-week winter death probability qx_winter (per 1,000)
            qx_win = 1.0 - np.exp(-grp[d_col] / grp["Avg_Population"])

            grp[f"{prefix}_mx_ann_1k"] = mx_ann * 1000.0
            grp[f"{prefix}_nqx_ann_1k"] = nqx_ann * 1000.0
            grp[f"{prefix}_qx_win_1k"] = qx_win * 1000.0

            # Cohort survivors lx and interval deaths ndx starting from radix = 100,000 at age 20
            lx = [float(radix)]
            for q in nqx_ann.iloc[:-1]:
                lx.append(lx[-1] * (1.0 - q))
            grp[f"{prefix}_lx"] = lx
            grp[f"{prefix}_ndx"] = grp[f"{prefix}_lx"] * nqx_ann

        grp["Season_year"] = int(season_year)
        tables.append(grp)

    return pd.concat(tables, ignore_index=True)

mortality_table = build_mortality_table(age_df)

# 3. National Weekly Evaluation (Macro Level)
nat_macro = comp.groupby(["Season_year", "Week"], as_index=False).agg(Observed=("Observed", "sum"), Pred_GLM_Sum=("Pred_GLM", "sum"), Pred_GLM_Normal_Sum=("Pred_GLM_Normal", "sum"))

nat_rows = []
for year, g in nat_macro.groupby("Season_year"):
    m = compute_metrics(g, "Observed", "Pred_GLM_Sum", "Pred_GLM_Normal_Sum")
    m["Season_year"] = year
    m["Model"] = "Dept GLM"
    nat_rows.append(m)

nat_summary = pd.DataFrame(nat_rows)[["Season_year", "Model", "Observed", "Predicted", "Predicted_normal", "Bias", "Cold_impact", "Bias_pct", "wMAPE_pct", "MAE_weekly", "RMSE_weekly", "Poisson_dev", "R2"]]
print("=== 1. NATIONAL-LEVEL WEEKLY TOTALS ===")
print(nat_summary.round(2).to_string(index=False))

# 4. Departmental Weekly Evaluation (Micro Level: Pooled across all 95 departments)
dep_rows = []
for year, g in comp.groupby("Season_year"):
    m = compute_metrics(g, "Observed", "Pred_GLM", "Pred_GLM_Normal")
    m["Season_year"] = year
    m["Model"] = "Dept GLM"
    dep_rows.append(m)

dep_summary = pd.DataFrame(dep_rows)[["Season_year", "Model", "Observed", "Predicted", "Predicted_normal", "Bias", "Cold_impact", "Bias_pct", "wMAPE_pct", "MAE_weekly", "RMSE_weekly", "Poisson_dev", "R2"]]

# 5. Visualizations
dep_glm_m = comp.groupby("Departement").apply(lambda g: compute_metrics(g, "Observed", "Pred_GLM", "Pred_GLM_Normal"), include_groups=False).reset_index()
h2h = dep_glm_m[["Departement", "Observed", "RMSE_weekly", "MAE_weekly", "Bias_pct"]].rename(
    columns={"RMSE_weekly": "RMSE_GLM", "MAE_weekly": "MAE_GLM", "Bias_pct": "Bias_pct_GLM"})
dep_abs_err = comp.assign(ae=(comp["Pred_GLM"] - comp["Observed"]).abs()).groupby("Departement")["ae"].sum()
nat_obs_total = comp["Observed"].sum()
nat_ae_total = dep_abs_err.sum()
dep_glm_m["Abs_err_sum"] = dep_glm_m["Departement"].map(dep_abs_err)
dep_glm_m["wMAPE_dep"] = 100 * dep_glm_m["Abs_err_sum"] / nat_obs_total

# Plot A: National Weekly Trajectory
figure = plt.figure(figsize=(10, 6))
nat_macro["Time"] = nat_macro["Season_year"].astype(str) + "-W" + nat_macro["Week"].astype(str).str.zfill(2)
nat_macro["week_order"] = np.where(nat_macro["Week"] >= 49, nat_macro["Week"] - 53, nat_macro["Week"])
nat_macro = nat_macro.sort_values(["Season_year", "week_order"]).reset_index(drop=True)
plt.plot(nat_macro["Time"], nat_macro["Observed"], "k-o", label="Observed", markersize=4)
plt.plot(nat_macro["Time"], nat_macro["Pred_GLM_Sum"], "b--", label="Dept GLM (Aggregated)")
plt.title("Aggregated Weekly Deaths in France (2025–2026)")
plt.ylabel("Weekly Deaths")
plt.tick_params(axis="x", rotation=45)
plt.xticks()
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("Life_tables/Life_tables_figures/Winter_figures/Winter_predictions.png")
plt.show()

# Plot B: Bias % Distribution across 95 Departments
figure = plt.figure(figsize=(10, 6))
bins = np.linspace(-30, 30, 25)
plt.hist(h2h["Bias_pct_GLM"], bins=bins, alpha=0.5, label="Dept GLM", color="blue")
plt.axvline(0, color="k", linestyle="--", alpha=0.7)
plt.title("Distribution of Departmental Bias (%)")
plt.xlabel("Bias (%) = 100 * (Predicted - Observed) / Observed")
plt.ylabel("Number of Departments")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("Life_tables/Life_tables_figures/Winter_figures/Winter_bias.png")
plt.show()

excel_path = base + "winter_model_results.xlsx"

def style_worksheet(ws, df, int_cols=(), float_cols=(), pct_cols=()):
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    zebra_fill = PatternFill(start_color="F4F7FA", end_color="F4F7FA", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1A1A1A")
    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for col_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
    ws.row_dimensions[1].height = 26

    for row_idx in range(2, len(df) + 2):
        ws.row_dimensions[row_idx].height = 20
        for col_idx, col_name in enumerate(df.columns, start=1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = body_font
            cell.border = thin_border
            if row_idx % 2 == 1:
                cell.fill = zebra_fill

            if col_name in int_cols:
                cell.number_format = "#,##0"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in pct_cols:
                cell.number_format = '+0.00"%";-0.00"%";0.00"%"'
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in float_cols:
                cell.number_format = "#,##0.00"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center")

    for col_idx, col_name in enumerate(df.columns, start=1):
        max_len = max(
            len(str(col_name)),
            *(len(f"{v:,.2f}" if isinstance(v, float) else str(v)) for v in df[col_name]),
        )
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 5, 28)

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    nat_summary.to_excel(writer, sheet_name="National_Summary", index=False)
    mortality_table.to_excel(writer, sheet_name="Winter_Life_Table", index=False)
    dep_glm_m.to_excel(writer, sheet_name="By_Departement", index=False)

    wb = writer.book
    style_worksheet(
        wb["National_Summary"], nat_summary,
        int_cols=("Season_year", "Observed"),
        float_cols=("Predicted", "Predicted_normal", "Bias", "Cold_impact", "MAE_weekly", "RMSE_weekly", "Poisson_dev", "R2"),
        pct_cols=("Bias_pct", "wMAPE_pct"),
    )
    style_worksheet(
        wb["Winter_Life_Table"], mortality_table,
        int_cols=("Season_year", "x", "n", "Avg_Population", "Obs_Deaths"),
        float_cols=(
            "Pred_Deaths", "Norm_Deaths",
            "Obs_mx_ann_1k", "Obs_nqx_ann_1k", "Obs_qx_win_1k", "Obs_lx", "Obs_ndx",
            "Pred_mx_ann_1k", "Pred_nqx_ann_1k", "Pred_qx_win_1k", "Pred_lx", "Pred_ndx",
            "Norm_mx_ann_1k", "Norm_nqx_ann_1k", "Norm_qx_win_1k", "Norm_lx", "Norm_ndx"),
    )
    style_worksheet(
        wb["By_Departement"], dep_glm_m,
        int_cols=("Observed",),
        float_cols=("Predicted", "Predicted_normal", "Bias", "Cold_impact", "MAE_weekly", "RMSE_weekly", "Poisson_dev", "R2", "Deviance_R2"),
        pct_cols=("Bias_pct", "wMAPE_pct", "wMAPE_dep"),
    )
    
print(f"Saved Excel workbook to: {excel_path}")

# 7. Render Publication-Ready Table Images (300 DPI PNG)
def save_table_image(df, title, filename, col_formats=None, figsize=(13, 4.5)):
    disp = df.copy()
    if col_formats:
        for col, fmt in col_formats.items():
            if col in disp.columns:
                disp[col] = disp[col].map(lambda x: fmt.format(x) if pd.notnull(x) else "")

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1F4E78", pad=14)

    tbl = ax.table(cellText=disp.values, colLabels=disp.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.45)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D0D7DE")
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F4F7FA")
        else:
            cell.set_facecolor("#FFFFFF")

    plt.tight_layout()
    plt.savefig(base + filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

save_table_image(nat_summary, "National Winter Mortality Evaluation (France, Ages 20–65)", "table_national_summary.png",
    col_formats={
        "Season_year": "{:.0f}",
        "Observed": "{:,.0f}",
        "Predicted": "{:,.1f}",
        "Predicted_normal": "{:,.1f}",
        "Bias": "{:+,.1f}",
        "Cold_impact": "{:+,.1f}",
        "Bias_pct": "{:+.2f}%",
        "wMAPE_pct": "{:.2f}%",
        "MAE_weekly": "{:.2f}",
        "RMSE_weekly": "{:.2f}",
        "Poisson_dev": "{:.2f}",
        "R2": "{:.3f}",
    },
    figsize=(13, max(2.6, 0.45 * len(nat_summary) + 1.5)),
)

for yr, df_lt in mortality_table.groupby("Season_year"):
    yr_int = int(yr)
    lt_disp = df_lt[["Age_group", "Avg_Population", "Obs_Deaths", "Pred_Deaths", "Obs_qx_win_1k", "Pred_qx_win_1k", "Norm_qx_win_1k", "Obs_lx", "Pred_lx", "Norm_lx"]].rename(
        columns={
        "Age_group": "Age Group",
        "Avg_Population": "Population",
        "Obs_Deaths": "Obs Deaths",
        "Pred_Deaths": "Pred Deaths",
        "Obs_qx_win_1k": "Obs q_x (‰)",
        "Pred_qx_win_1k": "Pred q_x (‰)",
        "Norm_qx_win_1k": "Norm q_x (‰)",
        "Obs_lx": "Obs l_x",
        "Pred_lx": "Pred l_x",
        "Norm_lx": "Norm l_x",
    })

    save_table_image(lt_disp, f"Winter Mortality Table — Season {yr_int} (13-Week Window, Ages 20–65)", f"table_life_table_{yr_int}.png",
        col_formats={
            "Population": "{:,.0f}",
            "Obs Deaths": "{:,.0f}",
            "Pred Deaths": "{:,.1f}",
            "Obs q_x (‰)": "{:.3f}",
            "Pred q_x (‰)": "{:.3f}",
            "Norm q_x (‰)": "{:.3f}",
            "Obs l_x": "{:,.1f}",
            "Pred l_x": "{:,.1f}",
            "Norm l_x": "{:,.1f}",
        },
        figsize=(14, 5.4),
    )

print("Saved PNG table images.")