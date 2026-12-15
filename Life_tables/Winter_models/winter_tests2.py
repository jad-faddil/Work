import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

training_years_94 = range(1994, 2025)
training_years_17 = range(2017, 2025)
training_weeks = [*range(49, 53), *range(1, 10)]
training_ages = range(20, 100)
test_years = range(2025, 2027)
weather_cols = ["TX", "TN", "UX", "UN"]
diff_cols = [f"{c}_diff" for c in weather_cols]
year_center_94 = np.mean(list(training_years_94))
year_center_17 = np.mean(list(training_years_17))
model_years = [*training_years_94, *test_years]

def add_season_year(df):
    df["Season_year"] = np.where(df["Week"] >= 49, df["Year"] + 1, df["Year"])
    return df

REG_TO_DEPS = {
    "11": ["75", "77", "78", "91", "92", "93", "94", "95"],  # Île-de-France
    "24": ["18", "28", "36", "37", "41", "45"],  # Centre-Val de Loire
    "27": ["21", "25", "39", "58", "70", "71", "89", "90"],  # Bourgogne-Franche-Comté
    "28": ["14", "27", "50", "61", "76"],  # Normandie
    "32": ["02", "59", "60", "62", "80"],  # Hauts-de-France
    "44": ["08", "10", "51", "52", "54", "55", "57", "67", "68", "88"],  # Grand Est
    "52": ["44", "49", "53", "72", "85"],  # Pays de la Loire
    "53": ["22", "29", "35", "56"],  # Bretagne
    "75": ["16", "17", "19", "23", "24", "33", "40", "47", "64", "79", "86", "87"],  # Nouvelle-Aquitaine
    "76": ["09", "11", "12", "30", "31", "32", "34", "46", "48", "65", "66", "81", "82"],  # Occitanie
    "84": ["01", "03", "07", "15", "26", "38", "42", "43", "63", "69", "73", "74"],  # Auvergne-Rhône-Alpes
    "93": ["04", "05", "06", "13", "83", "84"],  # Provence-Alpes-Côte d'Azur
    "94": ["20"]  # Corse
}

DEP_TO_REG = {dep: reg for reg, deps in REG_TO_DEPS.items() for dep in deps}

population = pd.read_parquet("Life_tables/Life_tables_data/weekly_population_departements.parquet")
deaths = pd.read_parquet("Life_tables/Life_tables_data/deaths_weekly.parquet")
weather = pd.read_parquet("Life_tables/Life_tables_data/weekly_weather.parquet")
ira = pd.read_csv("Life_tables/Life_tables_data/infections2.csv")

# 1. IRA: sort & compute lag1 BEFORE filtering, and assign Season_year
ira["geo_insee"] = ira["geo_insee"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
ira = ira.sort_values(["geo_insee", "Year", "Week"]).reset_index(drop=True)
ira["inc100_lag1"] = ira.groupby("geo_insee")["inc100"].shift(1)
ira = add_season_year(ira)

train_ira_mask = ira["Season_year"].isin(training_years_94) & ira["Week"].isin(training_weeks)
ira_floor = ira.loc[train_ira_mask].groupby("geo_insee")["inc100_lag1"].quantile(0.2)
ira["IRA_excess_lag1"] = (ira["inc100_lag1"] - ira["geo_insee"].map(ira_floor)).clip(lower=0)

for df in (population, deaths, weather):
    df["Departement"] = df["Departement"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)

# 2. Weather: aggregate, sort, assign Season_year, and compute lags BEFORE filtering
weather = weather.groupby(["Departement", "Year", "Week"], as_index=False)[weather_cols].mean()
weather = weather.sort_values(["Departement", "Year", "Week"]).reset_index(drop=True)
weather = add_season_year(weather)

train_w_mask = weather["Season_year"].isin(training_years_94) & weather["Week"].isin(training_weeks)
tx_thresh = weather.loc[train_w_mask].groupby("Departement")["TX"].quantile(0.10)
tn_thresh = weather.loc[train_w_mask].groupby("Departement")["TN"].quantile(0.10)

weather["TX_cold"] = (weather["Departement"].map(tx_thresh) - weather["TX"]).clip(lower=0)
weather["TN_cold"] = (weather["Departement"].map(tn_thresh) - weather["TN"]).clip(lower=0)

lags = []
for lag in [1, 2, 3]:
    weather[f"TN_cold_lag{lag}"] = weather.groupby("Departement")["TN_cold"].shift(lag).fillna(0.0)
    weather[f"TX_cold_lag{lag}"] = weather.groupby("Departement")["TX_cold"].shift(lag).fillna(0.0)
    lags.extend([f"TN_cold_lag{lag}", f"TX_cold_lag{lag}"])

# 3. Filter all tables on Season_year and keep Season_year through merges
population = add_season_year(population)
deaths = add_season_year(deaths)

population = population[population["Season_year"].isin(model_years) & population["Week"].isin(training_weeks) & population["Age"].isin(training_ages)].copy()
deaths = deaths[deaths["Season_year"].isin(model_years) & deaths["Week"].isin(training_weeks) & deaths["Age"].isin(training_ages)]
deaths = deaths.groupby(["Season_year", "Year", "Week", "Age", "Departement"], as_index=False)["Deaths"].sum()
weather = weather[weather["Season_year"].isin(model_years) & weather["Week"].isin(training_weeks)].copy()

data = population.merge(deaths, on=["Year", "Season_year", "Week", "Age", "Departement"], how="left")
data = data.merge(weather, on=["Departement", "Season_year", "Year", "Week"], how="left")
data["geo_insee"] = data["Departement"].map(DEP_TO_REG)
data = data.merge(ira[["geo_insee", "Season_year", "Year", "Week", "inc100", "IRA_excess_lag1"]], on=["geo_insee", "Season_year", "Year", "Week"], how="left", validate="many_to_one")

data["Deaths"] = data["Deaths"].fillna(0)
data["Population"] = data["Total"].round().astype(int)
data = data[data["Population"] > 0].copy()
data["IRA_excess_lag1"] = np.where(data["Season_year"] < 2017, 0.0, data["IRA_excess_lag1"])
data["inc100"] = np.where(data["Season_year"] < 2017, 0.0, data["inc100"])

age_bins = [*range(min(training_ages), 66, 5)] + [75, 85, 101]
age_labels = [f"{a}-{b - 1}" for a, b in zip(age_bins[:-1], age_bins[1:])]

data["Age_group"] = pd.cut(data["Age"], bins=age_bins, labels=age_labels, right=False)
passthrough_cols = ["geo_insee", "inc100", "IRA_excess_lag1", "TX_cold", "TN_cold", *weather_cols, *(c for c in (diff_cols + lags) if c in data.columns)]
data = (data.groupby(["Departement", "Season_year", "Year", "Week", "Age_group"], as_index=False, observed=True).agg(
    Deaths=("Deaths", "sum"), Population=("Population", "sum"), **{col: (col, "first") for col in passthrough_cols}))

# 4. Formulas for Model 1994 (long baseline) and Model 2017 (sharp spike sensitivity)
weather_terms = "TN_diff:Age_group + TX_cold + TN_cold + inc100 + " + " + ".join(diff_cols + lags)
formula_94 = f"Deaths ~ 0 + C(Age_group) + C(Week) + I(Season_year - {year_center_94:g}) + {weather_terms}"
formula_17 = f"Deaths ~ 0 + C(Age_group) + C(Week) + I(Season_year - {year_center_17:g}) + {weather_terms}"

summary, weekly_results, age_results = [], [], []
cold_zero_cols = [*diff_cols, "TX_cold", "TN_cold", *lags]

for dep, d in data.groupby("Departement"):
    train_94 = d[d["Season_year"].isin(training_years_94)].copy()
    train_17 = d[d["Season_year"].isin(training_years_17)].copy()
    test = d[d["Season_year"].isin(test_years)].copy()

    # Standardize weather against each model's own training window
    means_94 = train_94[["Season_year", "Week", *weather_cols]].drop_duplicates(["Season_year", "Week"]).groupby("Week")[weather_cols].mean()
    means_17 = train_17[["Season_year", "Week", *weather_cols]].drop_duplicates(["Season_year", "Week"]).groupby("Week")[weather_cols].mean()

    test_94, test_17 = test.copy(), test.copy()
    for c in weather_cols:
        train_94[f"{c}_diff"] = train_94[c] - train_94["Week"].map(means_94[c])
        test_94[f"{c}_diff"] = test_94[c] - test_94["Week"].map(means_94[c])

        train_17[f"{c}_diff"] = train_17[c] - train_17["Week"].map(means_17[c])
        test_17[f"{c}_diff"] = test_17[c] - test_17["Week"].map(means_17[c])

    # Fit both models
    model_94 = smf.glm(formula_94, data=train_94, family=sm.families.Poisson(), offset=np.log(train_94["Population"])).fit()
    model_17 = smf.glm(formula_17, data=train_17, family=sm.families.Poisson(), offset=np.log(train_17["Population"])).fit()

    # Predictions from Model 1994 (baseline level)
    normal_test_94 = test_94.copy()
    normal_test_94[cold_zero_cols] = 0.0
    pred_normal_94 = model_94.predict(normal_test_94, offset=np.log(normal_test_94["Population"]))
    pred_weather_94 = model_94.predict(test_94, offset=np.log(test_94["Population"]))

    # Predictions from Model 2017 (weekly spike trajectory)
    pred_weather_17 = model_17.predict(test_17, offset=np.log(test_17["Population"]))

    spike_thresh = train_17["inc100"].quantile(0.75)
    is_spike = test["inc100"] > spike_thresh

    test["Expected_normal"] = pred_normal_94
    test["Expected_weather"] = np.where(is_spike, pred_weather_17, pred_weather_94)

    age_results.append(test[["Departement", "Season_year", "Year", "Week", "Age_group", "Population", "Deaths", "Expected_normal", "Expected_weather"]].copy())

    for season_year, t in test.groupby("Season_year"):
        obs, normal, actual = t["Deaths"].sum(), t["Expected_normal"].sum(), t["Expected_weather"].sum()
        summary.append({
            "Departement": dep, "Season_year": season_year, "Observed": obs,
            "Normal_weather": normal, "Observed_weather": actual,
            "Bias_normal_pct": 100 * (obs / normal - 1),
            "Bias_weather_pct": 100 * (obs / actual - 1),
            "Weather_multiplier": actual / normal,
        })

    weekly = test.groupby(["Season_year", "Year", "Week"], as_index=False).agg(Observed=("Deaths", "sum"), Expected_deps_normal=("Expected_normal", "sum"), Expected_deps=("Expected_weather", "sum"))
    weekly["Departement"] = dep
    weekly["Weather_multiplier"] = weekly["Expected_deps"] / weekly["Expected_deps_normal"]
    weekly_results.append(weekly)

age_results = pd.concat(age_results, ignore_index=True)
age_results.to_parquet("Life_tables/Winter_predictions/dep_glm_age_predictions.parquet", index=False)

weekly_results = pd.concat(weekly_results, ignore_index=True)
weekly_results.to_parquet("Life_tables/Winter_predictions/dep_glm_predictions.parquet", index=False)

print("Saved hybrid ensemble files")