import os
import re
import pandas as pd
from num2words import num2words

# The goal is to convert the long simulation data into a wide format
def build_trajectory_dataset(sim_folder='sim_data/', start_week=1, weeks=52, bed_threshold=15):
    all_trajectory_rows = []

    csv_files = [f for f in os.listdir(sim_folder) if f.endswith('.csv') and f.startswith('trajectory')]

    for file in csv_files:
        try:
            # Extract trajectory number ("trajectory *15* ...")
            match = re.search(r'trajectory (\d+)', file)
            if not match:
                print(f"Skipping {file}: trajectory number not found")
                continue
            traj_id = int(match.group(1))

            df = pd.read_csv(os.path.join(sim_folder, file))
            df.columns = df.columns.str.strip()

            # Validate expected columns
            if 'New hospitalization rate' not in df.columns or 'Hospital occupancy rate' not in df.columns:
                print(f"Skipping {file}: required columns missing")
                continue

            df = df[df['Observation Period'] >= start_week]
            df = df.sort_values('Observation Period')

            # Keep only the first `weeks` rows (weeks 1–52)
            df = df.head(weeks)

            # Now create row
            row_data = {'trajectory_id': traj_id}
            for i, (_, row) in enumerate(df.iterrows(), start=1):
                week_str = num2words(i)

                admit = row.get('New hospitalization rate', None)
                bed = row.get('Hospital occupancy rate', None)

                #  Here we amplify
                admit = admit * 100000
                bed = bed * 100000
                ################################

                row_data[f"week_{week_str}_admits"] = admit
                row_data[f"week_{week_str}_beds"] = bed
                row_data[f"week_{week_str}_beds_over_15_100k"] = int(bed > bed_threshold) if pd.notnull(bed) else None

            all_trajectory_rows.append(row_data)

        except Exception as e:
            print(f"Error processing {file}: {e}")
            continue

    return pd.DataFrame(all_trajectory_rows)



if __name__ == "__main__":
    df_trajectories = build_trajectory_dataset(start_week=1, weeks=120, bed_threshold=15)
    df_trajectories.to_csv("processed_trajectories_1000.csv", index=False)