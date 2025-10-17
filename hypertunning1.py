from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import mlflow
import pandas as pd


# loding dataset
data=load_breast_cancer()
x=pd.DataFrame(data.data,columns=data.feature_names)
y=pd.Series(data.target,name='class')

#randomforest model
rf=RandomForestClassifier(random_state=42)

# train-test split
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.2,random_state=42)

#setting up grid search parameters
param_grid = {
    'n_estimators': [50, 100,140, 150,170, 200],
    'max_depth': [None, 2, 5, 10, 20, 30],
}

#applying grid search cv
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1)

# without mlflow
'''grid_search.fit(x_train, y_train)

#best parameters
best_params = grid_search.best_params_
print("Best Parameters:", best_params)

best_score = grid_search.best_score_
print("Best  Score:", best_score)'''

# with mlflow
mlflow.set_experiment("Breast Cancer RandomForest Hyperparameter Tuning")
with mlflow.start_run():
    mlflow.autolog()
    grid_search.fit(x_train,y_train)
    # log all child runs
    for i in range(len(grid_search.cv_results_['params'])):
        with mlflow.start_run(nested=True)as child:
            mlflow.log_params(grid_search.cv_results_['params'][i])
            mlflow.log_metric("accuracy", grid_search.cv_results_['mean_test_score'][i])


    # best parameters
    best_params = grid_search.best_params_
    mlflow.log_param("Best Parameters", best_params)

    best_score = grid_search.best_score_
    mlflow.log_metric("Best Score", best_score)

    #logging the model
    mlflow.log_artifact(__file__)

    print("Best Parameters:", best_params)
    print("Best  Score:", best_score)



