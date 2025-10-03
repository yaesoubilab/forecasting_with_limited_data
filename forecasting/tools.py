from word2number import w2n
from num2words import num2words
import re
import pandas as pd
import numpy as np
from num2words import num2words
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, average_precision_score
import regex as re
import pickle
import glob
import os
import math
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

################# These are the training functions #######################
def hyperparameter_train_DT(X_train, y_train, decision_tree):
    # Here are the hyperparamters
    param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': np.arange(2, 10, 1),
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 3, 5],
    'max_features': ['sqrt', 'log2', None]
}

    # Now we construct the grid of hyperparamters to train
    grid_search = GridSearchCV(estimator=decision_tree,
                               param_grid=param_grid,
                               scoring='f1',  # Optimize for F1-score
                               cv=5,
                               n_jobs=-1,  # This utilizes all cores in the CPU
                               verbose=1)
    # Now evaluate
    grid_search.fit(X_train, y_train)

    # Now we return the best model for usage
    best_model = grid_search.best_estimator_

    return best_model


def hyperparameter_train_model_NN(X_train, y_train, mlp):
    # Here are the hyperparameters
    param_grid = {
        # --- CORRECT SYNTAX: 'step_name__parameter_name' ---
        'mlp__hidden_layer_sizes': [(64,), (128,), (256,)],
        'mlp__learning_rate_init': [0.001, 0.01, 0.0001],
        'mlp__learning_rate': ['adaptive']  # For MLPClassifier's learning rate schedule
    }

    # Now we construct the grid of hyperparameters to train
    grid_search = GridSearchCV(
        estimator=mlp,  # Pass the pipeline as the estimator
        param_grid=param_grid,
        cv=5,  # 5-fold cross-validation
        scoring='f1_weighted',  # F1-score is good for imbalanced data, weighted for multi-class
        n_jobs=-1,  # Use all available CPU cores
        verbose=2
    )

    # Now evaluate
    # GridSearchCV will automatically apply the pipeline steps within each CV fold
    grid_search.fit(X_train, y_train)

    # Now we return the best model for usage
    best_model = grid_search.best_estimator_
    return best_model


def hyperparameter_train_LR(X_train, y_train, logistic):
    # Here are the hyperparamters
    param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],  # Inverse of regularization strength
        'penalty': ['l1', 'l2'],  # Type of regularization
        'solver': ['liblinear', 'saga'],  # Solvers that support both l1 and l2
        'class_weight': [None, 'balanced']  # Handle imbalanced data
    }
    # Now we construct the grid of hyperparamters to train
    grid_search = GridSearchCV(estimator=logistic,
                               param_grid=param_grid,
                               scoring='f1',  # Optimize for F1-score
                               cv=5,
                               n_jobs=-1,  # This utilizes all cores in the CPU
                               verbose=1)
    # Now evaluate
    grid_search.fit(X_train, y_train)

    # Now we return the best model for usage
    best_model = grid_search.best_estimator_

    return best_model

def hyperparameter_train_RF(X_train, y_train):
    # Here are the hyperparameters for a Random Forest
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [2, 4, 6],
        'min_samples_split': [2, 5, 10]
    }

    # Construct the grid search
    grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
                               param_grid=param_grid,
                               scoring='f1',
                               cv=5,
                               n_jobs=-1,
                               verbose=1)

    # Evaluate and fit the model
    grid_search.fit(X_train, y_train)

    # Return the best model
    return grid_search.best_estimator_

def hyperparameter_train_XGB(X_train, y_train):
    # Here are the hyperparameters for an XGBoost model
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }

    # Construct the grid search
    grid_search = GridSearchCV(estimator=XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
                               param_grid=param_grid,
                               scoring='f1',
                               cv=5,
                               n_jobs=-1,
                               verbose=1)

    # Evaluate and fit the model
    grid_search.fit(X_train, y_train)

    # Return the best model
    return grid_search.best_estimator_



################# These are the data aggregation funtions ##############################
def split_test_train(df, n_test_rows=100):
    test_rows = df.sample(n=n_test_rows, random_state=42)  # random_state for reproducibility

    # Get the indices of the randomly selected rows
    test_ind = test_rows.index

    # Remove the selected rows from the original DataFrame
    train_set = df.drop(test_ind)

    return train_set, test_rows


def get_feature_values(df, week):
    curr_week_str = num2words(week)

    admit_column = f'week_{curr_week_str}_admits'
    beds_column = f'week_{curr_week_str}_beds'
    beds_over_column = f'week_{curr_week_str}_beds_over_15_100k'


    c1 = df[admit_column]
    c2 = df[beds_column]
    c3 = df[beds_over_column]

    X_rows = []
    for features in zip(c1, c2, c3):
        X_rows.append([features[0], features[1], features[2]])

    return X_rows

def get_feature_values_delta(df, week):
    curr_week_str = num2words(week)

    admit_column = f'week_{curr_week_str}_admits'
    beds_column = f'week_{curr_week_str}_beds'
    admits_delta_column = f'week_{curr_week_str}_delta_admits'
    beds_delta_column = f'week_{curr_week_str}_delta_admits'
    beds_over_column = f'week_{curr_week_str}_beds_over_15_100k'


    c1 = df[admit_column]
    c2 = df[beds_column]
    c3 = df[admits_delta_column]
    c4 = df[beds_delta_column]
    c5 = df[beds_over_column]

    X_rows = []
    for features in zip(c1, c2, c3, c4, c5):
        X_rows.append([features[0], features[1], features[2], features[3], features[4]])
    return X_rows

def get_target_column(df, week, how_far):
    future_week_str = num2words(week + how_far)

    target_column = f'week_{future_week_str}_beds_over_15_100k'

    y_test = []
    for elem in df[target_column]:
        y_test.append(elem)
    return y_test

def prep_training_data(data, weeks_ahead=3):
    pattern = re.compile(r'week_([a-z\s-]+)_')  # This captures the week number

    # Instantiate results
    X = []
    y = []

    # Map column names to their week number and type
    column_map = {}
    for column_name in data.columns:
        match = pattern.search(column_name)
        if match:
            try:
                week = w2n.word_to_num(match.group(1).replace('-', ' '))
                column_map.setdefault(week, {})

                # Check for the feature values we are looking for
                if "admits" in column_name:
                    column_map[week]['admits'] = column_name
                elif "beds_over_15_100k" in column_name:
                    column_map[week]['beds_over_15_100k'] = column_name
                elif "beds" in column_name and "over" not in column_name:
                    column_map[week]['beds'] = column_name
            except ValueError:
                continue

    # Iterate through weeks and build the lists synchronously
    sorted_weeks = sorted(column_map.keys())
    for week in sorted_weeks:
        target_week = week + weeks_ahead

        # Check if the target week exists within the dataset
        if (all(metric in column_map.get(week, {}) for metric in ['admits', 'beds', 'beds_over_15_100k']) and
                'beds_over_15_100k' in column_map.get(target_week, {})):
            # Create a temporary DataFrame with the required columns
            temp_df = data[[
                column_map[week]['admits'],
                column_map[week]['beds'],
                column_map[week]['beds_over_15_100k'],
                column_map[target_week]['beds_over_15_100k']
            ]].copy()

            # Drop rows with any missing values
            temp_df.dropna(inplace=True)

            # Append the cleaned data to the final lists
            X.extend(temp_df[[
                column_map[week]['admits'],
                column_map[week]['beds'],
                column_map[week]['beds_over_15_100k']
            ]].values.tolist())

            y.extend(temp_df[column_map[target_week]['beds_over_15_100k']].values.tolist())
    return X, y


def prep_training_data_cumulative(dataset, week, weeks_ahead=3):

    # Columns to keep: all weeks up to `week` for features, plus `week + weeks_ahead` for target
    columns_to_keep = [dataset.columns[0]]  # trajectory/HSA ID
    for i in range(1, week + 1):
        week_str = num2words(i)
        columns_to_keep += [
            f'week_{week_str}_admits',
            f'week_{week_str}_beds',
            f'week_{week_str}_beds_over_15_100k'
        ]
    # Ensure target column exists
    target_week = week + weeks_ahead
    target_week_str = num2words(target_week)
    columns_to_keep.append(f'week_{target_week_str}_beds_over_15_100k')

    # Subset the dataset
    data = dataset[columns_to_keep]

    # Map columns to their week number and type
    pattern = re.compile(r'week_([a-z\s-]+)_')
    column_map = {}
    for col in data.columns:
        match = pattern.search(col)
        if match:
            try:
                wnum = w2n.word_to_num(match.group(1).replace('-', ' '))
                column_map.setdefault(wnum, {})
                if 'admits' in col:
                    column_map[wnum]['admits'] = col
                elif 'beds_over_15_100k' in col:
                    column_map[wnum]['beds_over_15_100k'] = col
                elif 'beds' in col and 'over' not in col:
                    column_map[wnum]['beds'] = col
            except ValueError:
                continue

    # Build X and y
    X = []
    y = []

    # Only include the current week in features
    for w in range(1, week + 1):
        # Skip if feature columns or target are missing
        if (all(metric in column_map.get(w, {}) for metric in ['admits', 'beds', 'beds_over_15_100k']) and
                'beds_over_15_100k' in column_map.get(target_week, {})):
            temp_df = data[[
                column_map[w]['admits'],
                column_map[w]['beds'],
                column_map[w]['beds_over_15_100k'],
                column_map[target_week]['beds_over_15_100k']
            ]].dropna()

            # Append features (X) and target (y)
            X.extend(temp_df[[
                column_map[w]['admits'],
                column_map[w]['beds'],
                column_map[w]['beds_over_15_100k']
            ]].values.tolist())

            y.extend(temp_df[column_map[target_week]['beds_over_15_100k']].values.tolist())

    return X, y

def week_to_word(week_num):
    """Converts a number to its ordinal word representation."""
    return num2words(week_num)

def add_exceeds_threshold(df, beds_col_name, new_col_name, threshold):
    """Adds a new binary column indicating if beds exceed a threshold."""
    df[new_col_name] = (df[beds_col_name] > threshold).astype(int)
    return df

def add_delta_columns(df_wide, num_weeks):
    id_column = df_wide.columns[0]
    unique_weeks_num = df_wide[id_column].nunique()
    unique_weeks_word = [week_to_word(w) for w in range(1, num_weeks + 1)]

    # Loop through each week starting from the second one to calculate deltas
    for i in range(1, num_weeks):
        current_week_word = unique_weeks_word[i]
        previous_week_word = unique_weeks_word[i - 1]

        # Calculate the change for admits
        current_admits_col = f'week_{current_week_word}_admits'
        previous_admits_col = f'week_{previous_week_word}_admits'
        delta_admits_col_name = f'week_{current_week_word}_delta_admits'
        df_wide[delta_admits_col_name] = df_wide[current_admits_col] - df_wide[previous_admits_col]

        # Calculate the change for beds
        current_beds_col = f'week_{current_week_word}_beds'
        previous_beds_col = f'week_{previous_week_word}_beds'
        delta_beds_col_name = f'week_{current_week_word}_delta_beds'
        df_wide[delta_beds_col_name] = df_wide[current_beds_col] - df_wide[previous_beds_col]

    # --- Step 3: Reorder the columns to the final, desired pattern ---
    desired_order = [id_column]

    for week_word in unique_weeks_word:
        desired_order.append(f'week_{week_word}_admits')
        desired_order.append(f'week_{week_word}_beds')

        # Add delta columns if they exist for this week
        delta_admits_col_name = f'week_{week_word}_delta_admits'
        if delta_admits_col_name in df_wide.columns:
            desired_order.append(delta_admits_col_name)

        delta_beds_col_name = f'week_{week_word}_delta_beds'
        if delta_beds_col_name in df_wide.columns:
            desired_order.append(delta_beds_col_name)

        desired_order.append(f'week_{week_word}_beds_over_15_100k')

    # Reindex the DataFrame using the desired order
    df_final = df_wide.reindex(columns=desired_order)

    print("Final DataFrame with all columns in the correct order:")
    print(df_final.head())
    return df_final

def create_directory_if_not_exists(directory_path):
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Created directory: {directory_path}")
    else:
        print(f"Directory already exists: {directory_path}")

def load_performance_stats_from_folder(directory_path):
    all_loaded_stats = {}
    # Construct the full path pattern to find all .pkl files
    search_pattern = os.path.join(directory_path, "*.pkl")

    # All matching filenames via glob
    file_paths = glob.glob(search_pattern)

    if not file_paths:
        print(f"No .pkl files found in directory: {directory_path}")
        return all_loaded_stats

    print(f"Loading files from: {directory_path}")
    for file_path in file_paths:
        try:
            # Extract just the filename without the directory path or extension
            file_name_with_ext = os.path.basename(file_path)
            file_name_without_ext = os.path.splitext(file_name_with_ext)[0]

            with open(file_path, 'rb') as f:
                data = pickle.load(f)
                all_loaded_stats[file_name_without_ext] = data
                print(f"  Loaded: {file_name_without_ext}")
        except Exception as e:
            print(f"  Error loading {file_path}: {e}")
    return all_loaded_stats

# Below have been adjusted for the delta variables

def prep_training_data_delta(data, weeks_ahead=3, start_week=1):
    pattern = re.compile(r'week_([a-z\s-]+)_')

    X, y = [], []

    # Map column names to their week number and type
    column_map = {}
    for column_name in data.columns:
        match = pattern.search(column_name)
        if match:
            try:
                week = w2n.word_to_num(match.group(1).replace('-', ' '))
                column_map.setdefault(week, {})

                if "delta_admits" in column_name:
                    column_map[week]['delta_admits'] = column_name
                elif "delta_beds" in column_name:
                    column_map[week]['delta_beds'] = column_name
                elif "admits" in column_name and "delta" not in column_name:
                    column_map[week]['admits'] = column_name
                elif "beds_over_15_100k" in column_name:
                    column_map[week]['beds_over_15_100k'] = column_name
                elif "beds" in column_name and "over" not in column_name and "delta" not in column_name:
                    column_map[week]['beds'] = column_name
            except ValueError:
                continue

    # Iterate through weeks and build the lists synchronously
    sorted_weeks = sorted([w for w in column_map.keys() if w >= start_week])
    for week in sorted_weeks:
        target_week = week + weeks_ahead

        if (all(metric in column_map.get(week, {})
                for metric in ['admits', 'beds', 'beds_over_15_100k', 'delta_admits', 'delta_beds']) and
                'beds_over_15_100k' in column_map.get(target_week, {})):
            temp_df = data[[
                column_map[week]['admits'],
                column_map[week]['beds'],
                column_map[week]['delta_admits'],
                column_map[week]['delta_beds'],
                column_map[week]['beds_over_15_100k'],
                column_map[target_week]['beds_over_15_100k']
            ]].dropna()

            X.extend(temp_df[[
                column_map[week]['admits'],
                column_map[week]['beds'],
                column_map[week]['delta_admits'],
                column_map[week]['delta_beds'],
                column_map[week]['beds_over_15_100k']
            ]].values.tolist())

            y.extend(temp_df[column_map[target_week]['beds_over_15_100k']].values.tolist())

    return X, y

def prep_training_data_cumulative_delta(dataset, week, weeks_ahead=3, start_week=1):
    # Columns to keep: all weeks from `start_week` to `week` for features, plus `week + weeks_ahead` for target
    columns_to_keep = [dataset.columns[0]]  # trajectory/HSA ID
    for i in range(start_week, week + 1):
        week_str = num2words(i)
        columns_to_keep += [
            f'week_{week_str}_admits',
            f'week_{week_str}_beds',
            f'week_{week_str}_delta_admits',
            f'week_{week_str}_delta_beds',
            f'week_{week_str}_beds_over_15_100k'
        ]
    target_week = week + weeks_ahead
    target_week_str = num2words(target_week)
    columns_to_keep.append(f'week_{target_week_str}_beds_over_15_100k')

    data = dataset[columns_to_keep]

    # Map columns to their week number and type
    pattern = re.compile(r'week_([a-z\s-]+)_')
    column_map = {}
    for col in data.columns:
        match = pattern.search(col)
        if match:
            try:
                wnum = w2n.word_to_num(match.group(1).replace('-', ' '))
                column_map.setdefault(wnum, {})
                if 'delta_admits' in col:
                    column_map[wnum]['delta_admits'] = col
                elif 'delta_beds' in col:
                    column_map[wnum]['delta_beds'] = col
                elif 'admits' in col and 'delta' not in col:
                    column_map[wnum]['admits'] = col
                elif 'beds_over_15_100k' in col:
                    column_map[wnum]['beds_over_15_100k'] = col
                elif 'beds' in col and 'over' not in col and 'delta' not in col:
                    column_map[wnum]['beds'] = col
            except ValueError:
                continue

    X, y = [], []

    for w in range(start_week, week + 1):
        if (all(metric in column_map.get(w, {})
                for metric in ['admits', 'beds', 'beds_over_15_100k', 'delta_admits', 'delta_beds']) and
            'beds_over_15_100k' in column_map.get(target_week, {})):

            temp_df = data[[
                column_map[w]['admits'],
                column_map[w]['beds'],
                column_map[w]['delta_admits'],
                column_map[w]['delta_beds'],
                column_map[w]['beds_over_15_100k'],
                column_map[target_week]['beds_over_15_100k']
            ]].dropna()

            X.extend(temp_df[[
                column_map[w]['admits'],
                column_map[w]['beds'],
                column_map[w]['delta_admits'],
                column_map[w]['delta_beds'],
                column_map[w]['beds_over_15_100k']
            ]].values.tolist())

            y.extend(temp_df[column_map[target_week]['beds_over_15_100k']].values.tolist())

    return X, y


def get_feature_and_target_rows(df, week, how_far):
    # 1. Correctly define column names
    curr_week_str = num2words(week)
    future_week_str = num2words(week + how_far)

    # Corrected beds_delta_column name
    admit_column = f'week_{curr_week_str}_admits'
    beds_column = f'week_{curr_week_str}_beds'
    admits_delta_column = f'week_{curr_week_str}_delta_admits'
    beds_delta_column = f'week_{curr_week_str}_delta_beds'
    beds_over_column = f'week_{curr_week_str}_beds_over_15_100k'

    target_column = f'week_{future_week_str}_beds_over_15_100k'

    # 2. Select the columns from the DataFrame
    feature_columns = [admit_column, beds_column, admits_delta_column, beds_delta_column, beds_over_column]

    try:
        data = df[feature_columns + [target_column]]
    except KeyError as e:
        print(f"Error: Missing column in DataFrame: {e}")
        return [], []

    X_rows = []
    y_rows = []

    # 3. Iterate through rows and handle NA values
    for _, row in data.iterrows():
        # Check if any feature value is NaN
        is_nan_in_features = any(math.isnan(row[col]) for col in feature_columns)

        # Check if the target value is NaN
        is_nan_in_target = math.isnan(row[target_column])

        if not is_nan_in_features and not is_nan_in_target:
            # If no NA values are found, append the data
            X_rows.append(row[feature_columns].tolist())
            y_rows.append(row[target_column])

    return X_rows, y_rows

def check_if_na(df_new):
    columns_with_nan = df_new.columns[df_new.isna().any()]
    print(list(columns_with_nan))

    rows_with_nan = df_new[df_new.isna().any(axis=1)]
    print(rows_with_nan)
    return columns_with_nan, rows_with_nan

#################### These are for the data analysis ##########################
def find_percent_over(df):
    percent_exceed_capacity = []

    # Iterate through the columns of the DataFrame
    for column_name in df.columns:
        if 'beds_over_15_100k' in column_name:
            # Calculate the sum of the column and append it to the list
            column_sum = df[column_name].sum() / len(df[column_name])
            percent_exceed_capacity.append(column_sum)
    return percent_exceed_capacity

def calculate_metrics(confusion_matrix):
    # Extract values from the confusion matrix
    TP = confusion_matrix[1, 1]
    FP = confusion_matrix[0, 1]
    TN = confusion_matrix[0, 0]
    FN = confusion_matrix[1, 0]

    # Calculate Sensitivity (True Positive Rate), Specificity (True Negative Rate),
    # PPV (Precision), and NPV
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    ppv = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    npv = TN / (TN + FN) if (TN + FN) > 0 else 0.0

    return sensitivity, specificity, ppv, npv




################ HERE IS THE TRAINING LOOP FOR REAL DATA #################






################ HERE IS THE TRAINING LOOP FOR SYNTHETIC DATA ##############

