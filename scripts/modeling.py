import pandas as pd

data_dir = "data/processed/final_data.csv"
df = pd.read_csv(data_dir, header=0)
df_dummies = pd.get_dummies(df, drop_first=True)

# shuffle rows prior to splitting data into features and output.
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

df_shuffled = shuffle(df_dummies, random_state=42)

x = df_shuffled.drop ('Churn', axis=1)
y = df_shuffled ['Churn']

# 80/20 split of training and testing data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# fitting the dataset into the Random Forest Classifier model
from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier(n_estimators=100, random_state=42)
rfc.fit(x_train, y_train)

predict = rfc.predict(x_test)

# calculate the accuracy value of the model's prediction
from sklearn.metrics import accuracy_score, precision_score, recall_score
print('Accuracy: %0.4f' % accuracy_score(y_test, predict))
print('Precision: %0.4f' % precision_score(y_test, predict))
print('Recall: %0.4f' % recall_score(y_test, predict))

# figure out the importances of each feature 
importances = rfc.feature_importances_
feature_names = x.columns

feature_importances = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importances = feature_importances.sort_values(by='Importance', ascending=False)
print(feature_importances)