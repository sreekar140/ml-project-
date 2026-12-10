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
    AdaBoostRegressor,
)
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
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
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest": RandomForestRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regression": LinearRegression(),
                "XGBRegressor": XGBRegressor(),
                "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                "AdaBoost Regressor": AdaBoostRegressor(),
            }
            params={
                            "Decision Tree": {
                                'criterion':['squared_error', 'absolute_error', 'poisson'],
                                # 'splitter':['best','random'],
                                # 'max_features':['sqrt','log2'],
                            },
                            "Random Forest":{
                                # 'criterion':['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
                             
                                # 'max_features':['sqrt','log2',None],
                                'n_estimators': [8,16,32,64,128,256]
                            },
                            "Gradient Boosting":{
                                # 'loss':['squared_error', 'huber', 'absolute_error', 'quantile'],
                                'learning_rate':[.1,.01,.05,.001],
                                'subsample':[0.6,0.7,0.75,0.8,0.85,0.9],
                                # 'criterion':['squared_error', 'friedman_mse'],
                                # 'max_features':['auto','sqrt','log2'],
                                'n_estimators': [8,16,32,64,128,256]
                            },
                            "Linear Regression":{},
                            "XGBRegressor":{
                                'learning_rate':[.1,.01,.05,.001],
                                'n_estimators': [8,16,32,64,128,256]
                            },
                            "CatBoosting Regressor":{
                                'depth': [6,8,10],
                                'learning_rate': [0.01, 0.05, 0.1],
                                'iterations': [30, 50, 100]
                            },
                            "AdaBoost Regressor":{
                                'learning_rate':[.1,.01,0.5,.001],
                                # 'loss':['linear','square','exponential'],
                                'n_estimators': [8,16,32,64,128,256]
                            }
                            
                        }

            logging.info("Evaluation Started")
            model_report = evaluation(X_train,y_train,X_test,y_test,models,params)
            best_score = max(sorted(model_report.values()))
            best_model_name = max(model_report,key=model_report.get)
            best_model = models[best_model_name]
            logging.info("Evaluation completed")
            save_object(file_path=self.model_trainer_config.trained_model_path,obj=best_model)
            logging.info("model saved")
            predicted = best_model.predict(X_test)
            score = r2_score(y_test,predicted)
            return score
        except Exception as e:
            raise CustomException(e,sys)