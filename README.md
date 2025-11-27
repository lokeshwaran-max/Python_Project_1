# Python_Project_1
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import openpyxl
import joblib
import os
import sklearn
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score


df = pd.read_excel(r'D:\Lokesh\Data Analytics _ Besant Tech\Python\crime_2014_2024.xlsx')

# Convert dates properly
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Create time features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['Hour'] = df['Date'].dt.hour
df['Weekday'] = df['Date'].dt.day_name()

print(df.head())
# Take only rows with valid coordinates
coords = df[['Latitude', 'Longitude']].dropna()

# (Optional) reduce data size if it's huge, to speed up
# coords = coords.sample(n=50000, random_state=42)

# Fit KMeans and add cluster labels
kmeans = KMeans(n_clusters=8, random_state=42)
coords['cluster'] = kmeans.fit_predict(coords)

# Convert boolean to readable labels
domestic_counts = df['Domestic'].value_counts()

labels = ['Non-Domestic', 'Domestic']  # False = non-domestic, True = domestic
sizes = [domestic_counts[False], domestic_counts[True]]

colors = ['#66b3ff', '#ff9999']  # light blue, light red

# Prepare ML features
df_ml = df.copy()

# Filter out missing values for selected columns
df_ml = df_ml.dropna(subset=['District', 'Community Area'])

# Select features
X = df_ml[['Hour', 'Month', 'District', 'Community Area']]

# Convert categorical targets
y_type = df_ml['Primary Type']
y_arrest = df_ml['Arrest'].astype(int)

# One-hot encode
X_encoded = pd.get_dummies(X, drop_first=True)

#Train-Test Split
X_train, X_test, y_train_type, y_test_type = train_test_split(
    X_encoded, y_type, test_size=0.2, random_state=42
)

_, _, y_train_arr, y_test_arr = train_test_split(
    X_encoded, y_arrest, test_size=0.2, random_state=42
)

#Train ML Model 1 – Predict Crime Type
model_type = RandomForestClassifier(
    n_estimators=150,
    max_depth=20,
    random_state=42
)

model_type.fit(X_train, y_train_type)
pred_type = model_type.predict(X_test)

print("=== Crime Type Prediction ===")
print(classification_report(y_test_type, pred_type))

#Train ML Model 2 – Predict Arrest Outcome
model_arrest = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    random_state=42
)

model_arrest.fit(X_encoded, y_arrest)
pred_arrest = model_arrest.predict(X_encoded)

print("=== Arrest Prediction Accuracy ===")
print(accuracy_score(y_arrest, pred_arrest))

#Saving Models for Later Use

# Create folders if they don't exist
os.makedirs("outputs/models", exist_ok=True)

joblib.dump(model_type, "outputs/models/crime_type_model.pkl")
joblib.dump(model_arrest, "outputs/models/arrest_model.pkl")

#Feature Importance based on crime data
importances = model_type.feature_importances_
feat_names = X_encoded.columns

plt.figure(figsize=(10,6))
plt.barh(feat_names, importances, color='#4C72B0')
plt.title("Feature Importance (Crime Type Model)")
plt.tight_layout()
plt.show()

#Predict Crime for a Given Location/Hour
sample = pd.DataFrame({
    'Hour': [22],
    'Month': [7],
    'District': [7],
    'Community Area': [24]
})

sample_encoded = pd.get_dummies(sample, drop_first=True).reindex(columns=X_encoded.columns, fill_value=0)

prediction = model_type.predict(sample_encoded)
print("Predicted Crime Type:", prediction[0])


#1.crime count by year
plt.figure(figsize=(10,6))
df['Year'].value_counts().sort_index().plot(
    kind='bar',
    color='#4C72B0',
    edgecolor='black'
)

plt.title('Crime Count by Year', fontsize=16)
plt.xlabel('Year', fontsize=13)
plt.ylabel('Number of Crimes', fontsize=13)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

#2.Crime Count by Hour of Day
plt.figure(figsize=(10,6))
df['Hour'].value_counts().sort_index().plot(
    kind='line',
    marker='o',
    markersize=5,
    linewidth=2,
    color='#DD8452'
)

plt.title('Crime Count by Hour of Day', fontsize=16)
plt.xlabel('Hour of Day', fontsize=13)
plt.ylabel('Crime Count', fontsize=13)
plt.grid(linestyle='--', alpha=0.5)
plt.xticks(range(0,24))
plt.tight_layout()
plt.show()

#3.Top 10 Crime Types
plt.figure(figsize=(12,6))
df['Primary Type'].value_counts().head(10).plot(
    kind='bar',
    color='#C44E52',
    edgecolor='black'
)

plt.title('Top 10 Crime Types (2014–2024)', fontsize=16)
plt.xlabel('Crime Type', fontsize=13)
plt.ylabel('Count', fontsize=13)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

#4.Hotspot Detection Using Latitude & Longitude
plt.figure(figsize=(8,8))
plt.scatter(
    coords['Longitude'], 
    coords['Latitude'], 
    c=coords['cluster'], 
    s=5, 
    cmap='tab10'
)

plt.title('Crime Hotspots (KMeans Clusters)', fontsize=16)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()


#5.Crimes by weekday
df['Weekday'].value_counts().plot(kind='bar')
plt.title("Crime by Weekday")
plt.show()

#6.Crimes by district
plt.figure(figsize=(12,6))
df['District'].value_counts().sort_index().plot(
    kind='bar',
    color='#55A868',
    edgecolor='black'
)

plt.title('Crime Count by Police District', fontsize=16)
plt.xlabel('District', fontsize=13)
plt.ylabel('Number of Crimes', fontsize=13)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


#7. Domestic vs Non-Domestic crimes
plt.figure(figsize=(6,6))
plt.pie(
    sizes,
    labels=labels,
    colors=colors,
    autopct='%1.1f%%',
    startangle=90,
    pctdistance=0.85,     # moves text outward
    explode=(0,0.05)      # slightly pull out "Domestic" slice
)

#Draw circle for donut-style
centre_circle = plt.Circle((0,0),0.70,fc='white')
fig = plt.gcf()
fig.gca().add_artist(centre_circle)

plt.title("Domestic vs Non-Domestic Crimes")
plt.tight_layout()
plt.show()

#7. Arrest Rate Pie Chart
arrest_counts = df['Arrest'].value_counts()

labels = ['Not Arrested', 'Arrested']
sizes = [arrest_counts[False], arrest_counts[True]]
colors = ['#6BAED6', '#FD8D3C']

plt.figure(figsize=(6,6))
plt.pie(
    sizes, 
    labels=labels, 
    colors=colors, 
    autopct='%1.1f%%', 
    startangle=90,
    explode=(0,0.05),
    pctdistance=0.8
)

centre_circle = plt.Circle((0,0),0.72,fc='white')
plt.gca().add_artist(centre_circle)

plt.title('Arrest Rate Distribution')
plt.tight_layout()
plt.show()






