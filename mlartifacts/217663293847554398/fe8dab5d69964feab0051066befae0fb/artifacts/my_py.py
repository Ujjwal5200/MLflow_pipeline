import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

#load dataset
data = load_iris()
X = data.data
y = data.target

# train-test split
x_train,x_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)

#parems for model
n_estimators = 50
max_depth = 5

# setting up mlflow id tracking uri
mlflow.set_tracking_uri("http://localhost:5000")
#start mlflow run
mlflow.set_experiment("Iris RandomForest Experiment")
with mlflow.start_run():
    rf=RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    rf.fit(x_train,y_train)

    y_pred=rf.predict(x_test)
    accuracy_score=accuracy_score(y_test,y_pred)


    #log parameters and metrics
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", accuracy_score)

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

    # log model
    mlflow.sklearn.log_model(rf, "random_forest_model")

    # print accuracy
    print(f"Accuracy: {accuracy_score}")

    # auto log
    mlflow.autolog()