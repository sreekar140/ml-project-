import os
import sys
import pickle 
import numpy as np
import pandas as pd

from dataclasses import dataclass
from src.exception import CustomException
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.logger import logging

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts","preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()
    def get_data_transformer(self):
        try:
            numerical = [
                "writing_score",
                "reading_score"
            ]

            categorical = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course"
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="median")),
                    ("scaler",StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore"))
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline",num_pipeline,numerical),
                    ("cat_pipeline",cat_pipeline,categorical)
                ]
            )
            return preprocessor
        except Exception as e:
            raise CustomException(e,sys)
    def initiate_data_transformation(self,train_path,test_path):
        try:
            logging.info("Reading training and testing data")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("splitting into features ")

            target = "math_score"

            input_train_df = train_df.drop(columns=[target])
            target_train_df = train_df[target]

            input_test_df = test_df.drop(columns=[target])
            target_test_df = test_df[target]

            preprocessing_obj = self.get_data_transformer()
            input_feature_train = preprocessing_obj.fit_transform(input_train_df)
            input_feature_test = preprocessing_obj.transform(input_test_df)

            train_arr = np.c_[
                input_feature_train,
                np.array(target_train_df)
            ]

            test_arr = np.c_[
                input_feature_test,
                np.array(target_test_df)
            ]

            os.makedirs("artifacts", exist_ok=True)
            logging.info("Completed preprocessing")

            with open(
                self.data_transformation_config.preprocessor_obj_file_path,
                "wb"
            ) as file_obj:
                pickle.dump(preprocessing_obj, file_obj)

            logging.info("Preprocessor object saved")
            logging.info("Data transformation completed")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )
        except Exception as e:
            logging.error(e)
            raise CustomException(e, sys)


        