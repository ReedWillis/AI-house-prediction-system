import pandas as pd
import numpy as np
import cv2
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. SETUP PATHS
current_folder = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_folder, "house_data.csv")
image_folder = os.path.join(current_folder, "house_images")

# 2. LOAD DATA
if not os.path.exists(csv_path):
    print(f"Error: Could not find 'house_data.csv' in {current_folder}")
else:
    df = pd.read_csv(csv_path)
    
    features = []
    labels = []
    house_ids = [] 

    print("--- Alabama AI: Analyzing Test Results ---")

    # 3. LOOP THROUGH IMAGES 
    for i in range(2, 476):
        img_name = f"house_{i}.jpg"
        img_path = os.path.join(image_folder, img_name)
        
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            img = cv2.resize(img, (100, 100))
            brightness = np.mean(img)
            edges = np.mean(cv2.Canny(img, 100, 200))
            
            # Row 2 in Excel is Index 0 in Python
            row_index = i - 2
            row = df.iloc[row_index]

            beds = row['Bedroom']
            baths = row['Bathroom']
            zip_code = row['Zipcode']
            area = row['Area']
            price = row['ListedPrice']
            
            if pd.notnull(price) and pd.notnull(area):
                features.append([brightness, edges, zip_code, area, beds, baths])
                labels.append(price)
                house_ids.append(i)
        else:
            pass

    # 4. CONVERT & SPLIT
    X = np.array(features)
    y = np.array(labels)
    ids = np.array(house_ids)

    # Calculate where the split happens (Total minus 20 for testing)
    test_mask = (ids >= 82) & (ids <= 101)
    train_mask = ~test_mask
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    ids_test = ids[test_mask]


    # 5. TRAIN
    model = RandomForestRegressor(n_estimators=100, random_state=32)
    model.fit(X_train, y_train)

    # 6. GET PREDICTIONS
    predictions = model.predict(X_test)
    avg_error = mean_absolute_error(y_test, predictions)

    # 7. SHOW ALL 20 PREDICTIONS
    print(f"{'House ID':<10} | {'Actual Price':<15} | {'AI Prediction':<15} | {'Off By':<15}")
    print("-" * 65)

    for j in range(len(predictions)):
        house_num = ids_test[j]
        actual = y_test[j]
        guess = predictions[j]
        diff = abs(actual - guess)
        
        print(f"House {house_num:<5} | ${actual:>13,.0f} | ${guess:>13,.0f} | ${diff:>13,.0f}")

    print("-" * 65)
    print(f"OVERALL AVERAGE ERROR: ${avg_error:,.2f}")


    importances = model.feature_importances_
feature_names = ['Brightness', 'Edges', 'Zipcode', 'Area', 'Bedrooms', 'Bathrooms']
for name, weight in zip(feature_names, importances):
    print(f"{name}: {weight:.2%}")
