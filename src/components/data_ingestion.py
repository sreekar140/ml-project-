import os 
import sys
import pandas as pd 
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustomException
from src.components.data_transformatio import DataTransformation
from src.components.data_trainer import ModelTraining
class DataIngestion:
    def initiate_data_ingestion(self):
        logging.info("Data ingestion started")

        try:
            data = pd.read_csv("notebook/data/stud.csv")
            logging.info("Read the Data")

            os.makedirs("artifacts",exist_ok=True)
            print("Artifacts folder created")

            data.to_csv("artifacts/raw_data.csv",index=False)

            train_set,test_set = train_test_split(data,test_size=0.2,random_state=42)

            train_set.to_csv("artifacts/train.csv",index=False)
            test_set.to_csv("artifacts/test.csv",index=False)
            
            logging.info("Ingestion of the data is completed")

            return(
                "artifacts/train.csv",
                "artifacts/test.csv"
            )
        except Exception as e:
            logging.error(e)
            raise CustomException(e,sys)

if __name__ == "__main__":
    obj = DataIngestion()
    train_path, test_path = obj.initiate_data_ingestion()
    data_transformation = DataTransformation()
    train_arr,test_arr,_= data_transformation.initiate_data_transformation(train_path,test_path)
    model_trainer = ModelTraining()
    print(model_trainer.intiate_model_training(train_arr,test_arr))
