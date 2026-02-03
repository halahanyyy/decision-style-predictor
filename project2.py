import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import joblib
df = pd.read_csv("decisiondata.csv")
print(df.head())
print(df.info())
print(df.shape)
print(df.duplicated().sum())

#Count plot of decision styles
plt.figure(figsize=(6,4))
sns.countplot(x='decision_style', data=df, color='pink')
plt.title('Count of Each Decision Style')
plt.show()
#Heatmap of feature correlations
plt.figure(figsize=(6,5))
sns.heatmap(df.drop('decision_style', axis=1).corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()
#Boxplot
features = ['risk_taking', 'fear_of_mistakes', 'changes_mind', 'decision_speed', 'uses_logic']
for feature in features:
    plt.figure(figsize=(6,4))
    sns.boxplot(x='decision_style', y=feature, data=df, color='pink')
    plt.title(f'{feature} by Decision Style')
    plt.show()

X = df.drop('decision_style', axis=1)
y = df['decision_style']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest model just to see feature importance
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf.fit(X_train, y_train)
importances = rf.feature_importances_
features = X.columns
plt.figure(figsize=(10, 5))
plt.bar(features, importances)
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

#model
model = LogisticRegression(
    solver='lbfgs',
    max_iter=1000
)
model.fit(X_train, y_train)
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)
# Accuracy
train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)
print("Training Accuracy:", train_acc)
print("Testing Accuracy:", test_acc)
print("\nClassification Report:\n", classification_report(y_test, test_pred))
#good model

scores = cross_val_score(model, X, y, cv=5)  # 5-fold CV
print("CV Scores:", scores)
print("Mean CV Accuracy:", scores.mean())
#save
joblib.dump(model, "model.pkl")