import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import dagshub

#load dataset
# auto logging
mlflow.autolog()
data = load_wine()
X = data.data
y = data.target

# train-test split
x_train,x_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=20)

#parems for model
n_estimators = 40
max_depth = 4

# setting up mlflow id tracking uri with dagshub
mlflow.set_tracking_uri("https://dagshub.com/Ujjwal5200/MLflow_pipeline.mlflow")
dagshub.init(repo_owner='Ujjwal5200', repo_name='MLflow_pipeline', mlflow=True)
#start mlflow run
mlflow.set_experiment("wines RandomForest Experiment")
with mlflow.start_run():
    rf=RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    rf.fit(x_train,y_train)

    y_pred=rf.predict(x_test)
    accuracy_score=accuracy_score(y_test,y_pred)



    # log artifact: confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=data.target_names, yticklabels=data.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    mlflow.log_artifact('confusion_matrix.png')

    # log code file
    mlflow.log_artifact(__file__)

  

    # print accuracy
    print(f"Accuracy: {accuracy_score}")

