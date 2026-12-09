import os
import sys
from dataclasses import dataclass
from src.logger import logging
from src.exception import CustomException
from src.utils import save_object
from src.utils import evaluation
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)
from sklearn.metrics import r2_score

@dataclass
class ModelTrainingConfig:
    trained_model_path = os.path.join("artifacts","model.pkl")

class ModelTraining:

    def __init__(self):
        self.model_trainer_config = ModelTrainingConfig()

    def intiate_model_training(self,train_arr,test_arr):
        try:
            logging.info("Training started")
            X_train,y_train,X_test,y_test=(
                train_arr[:,:-1],
                train_arr[:,-1],
                test_arr[:,:-1],
                test_arr[:,-1]
            )
            models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest": RandomForestRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "AdaBoost": AdaBoostRegressor()
            }
            logging.info("Evaluation Started")
            model_report = evaluation(X_train,y_train,X_test,y_test,models)
            best_score = max(sorted(model_report.values()))
            best_model_name = max(model_report,key=model_report.get)
            best_model = models[best_model_name]
            logging.info("Evaluation completed")
            save_object(file_path=self.model_trainer_config.trained_model_path,obj=best_model)

            predicted = best_model.predict(X_test)
            score = r2_score(y_test,predicted)
            return score
        except Exception as e:
            raise CustomException(e,sys)