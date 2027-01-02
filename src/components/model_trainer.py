import os
import sys

from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

from src.utils import evaluate_model

@dataclass
class ModelTrainerConfig:
        trained_model_config_path = os.path.join('artifact',"Model.pkl")

class ModelTrainer:
        def __init__(self):
                self.model_trainer_config = ModelTrainerConfig()

        def initiate_model_trainer(self,train_array,test_array):
                try:
                     logging.info("splitting test and train input dataset.")
                     X_train, Y_train, X_test, Y_test = (
                         train_array[:, :-1],
                         train_array[:, -1],
                         test_array[:, :-1],
                         test_array[:, -1]
                     )
                     models={
                           "Random Forest": RandomForestRegressor(),
                           "Decision Tree": DecisionTreeRegressor(),
                           "Gradient Boosting":GradientBoostingRegressor(),
                           "Linear Regressor":LinearRegression(),
                           "K-Neighbors Classifier":KNeighborsRegressor(),
                           "XGB Classifier": XGBRegressor(),
                           "Cat Boosting Regressor":CatBoostRegressor(verbose=False),
                           "AdaBoosting Classifier":AdaBoostRegressor()         
                     }
                    # To get best model score
                     model_report:dict = evaluate_model(
                           x_train=X_train,
                           y_train=Y_train,
                           x_test= X_test,
                           y_test=Y_test,
                           models = models
                     )

                    # To get best model name
                     best_model_score = max(sorted(model_report.values()))
                     best_model_name = list(model_report.keys())[
                           list(model_report.values()).index(best_model_score)
                    ]

                     best_model = models[best_model_name]
                     if best_model_score<0.6:
                           raise CustomException("No Best MOdel Found",sys)

                     logging.info("Best found model on both training and testing dataset")

                     best_model.fit(X_train, Y_train)
                     save_object(
                           file_path=self.model_trainer_config.trained_model_config_path,
                           obj = best_model
                     )
                     predicted = best_model.predict(X_test)
                     r2_square_value = r2_score(Y_test,predicted)
                     return r2_square_value

                except Exception as e:
                       raise CustomException(e,sys)