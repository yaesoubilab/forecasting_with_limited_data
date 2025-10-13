import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt



highlight_df = pd.DataFrame(highlight_counties, columns=["county", "state"])
highlight_df["county"] = highlight_df["county"].str.lower().str.strip()
highlight_df["state"] = highlight_df["state"].str.lower().str.strip()

# --- Load US counties shapefile ---
url = "https://www2.census.gov/geo/tiger/GENZ2018/shp/cb_2018_us_county_5m.zip"
counties = gpd.read_file(f"zip://{url}")

# --- Normalize names for matching ---
counties["county_name"] = counties["NAME"].str.lower().str.strip()
counties["state_name"] = counties["STATE_NAME"].str.lower().str.strip()

# --- Filter to continental US ---
exclude = {"02","15","60","66","69","72","78"}  # AK, HI, PR, territories
lower48 = counties[~counties["STATEFP"].isin(exclude)].copy()

# --- Mark matches ---
merged = lower48.merge(highlight_df,
                       left_on=["county_name", "state_name"],
                       right_on=["county", "state"],
                       how="left",
                       indicator=True)
merged["highlight"] = merged["_merge"] == "both"

# --- Reproject to a nice U.S. projection ---
aea = "EPSG:5070"
merged = merged.to_crs(aea)

# --- Plot ---
fig, ax = plt.subplots(figsize=(10, 7))
merged.plot(ax=ax, color="#f0f0f0", edgecolor="grey", linewidth=0.2)
merged.loc[merged["highlight"]].plot(ax=ax, color="C0", edgecolor="black", linewidth=0.3)

ax.set_title("Highlighted U.S. Counties by Name", fontsize=14)
ax.set_axis_off()

plt.tight_layout()
plt.show()