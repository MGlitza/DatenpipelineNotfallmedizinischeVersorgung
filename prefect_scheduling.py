# prefect_scheduling.py
from prefect import flow
from extract_google import extract_google
from transform import transform_pipeline

# HAUPTFLOW
@flow
def prefect_flow():

    extract_google()  

    transform_pipeline()  

    print(f"Pipeline FERTIG")


if __name__ == "__main__":
    prefect_flow()
