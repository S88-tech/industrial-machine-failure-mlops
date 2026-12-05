from prefect import flow, task
from src.data_pipeline import generate_data
from src.features import save_features
from src.modeling import train_evaluate

@task
def data_task():
    generate_data()

@task
def feature_task():
    save_features()

@task
def model_task():
    return train_evaluate()

@flow(name="industrial-machine-failure-mlops")
def mlops_flow():
    data_task()
    feature_task()
    selected=model_task()
    print("Selected production model:",selected)
    return selected

if __name__=="__main__":
    mlops_flow()
