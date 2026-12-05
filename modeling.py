import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.config import RAW, ARTIFACTS, MLFLOW_URI
from src.features import build_features, MODEL_FEATURES

def metrics(y, pred):
    return {"precision_high":float(precision_score(y,pred,pos_label="High",zero_division=0)),
            "recall_high":float(recall_score(y,pred,pos_label="High",zero_division=0)),
            "f1_high":float(f1_score(y,pred,pos_label="High",zero_division=0)),
            "confusion_matrix_labels":["Normal","High"],
            "confusion_matrix":confusion_matrix(y,pred,labels=["Normal","High"]).tolist()}

def make_pipeline(estimator):
    return Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("classifier",estimator)])

def fit_log(name, train, valid, estimator):
    model = make_pipeline(estimator)
    with mlflow.start_run(run_name=name) as run:
        model.fit(build_features(train),train.failure_risk)
        result = metrics(valid.failure_risk,model.predict(build_features(valid)))
        mlflow.log_param("algorithm",name); mlflow.log_param("feature_count",len(MODEL_FEATURES))
        mlflow.log_metrics({k:v for k,v in result.items() if isinstance(v,float)})
        mlflow.sklearn.log_model(model,artifact_path="model",skops_trusted_types=["numpy.dtype"])
        return model,result,run.info.run_id

def register(run_id, label):
    try:
        return int(mlflow.register_model(f"runs:/{run_id}/model","MachineFailureRisk").version)
    except Exception as exc:
        (ARTIFACTS/f"registry_fallback_{label}.txt").write_text(str(exc))
        return None

def train_evaluate():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("industrial-machine-failure-risk")
    v1=pd.read_csv(RAW/"machines_v1.csv"); v2=pd.read_csv(RAW/"machines_v2.csv")
    hold=pd.read_csv(RAW/"heldout.csv"); ids=set(hold.record_id)
    v1=v1[~v1.record_id.isin(ids)].copy(); v2=v2[~v2.record_id.isin(ids)].copy()
    a,b=train_test_split(v1,test_size=.2,random_state=17,stratify=v1.failure_risk)
    c,d=train_test_split(v2,test_size=.2,random_state=17,stratify=v2.failure_risk)
    m1,val1,r1=fit_log("V1_RandomForest_baseline",a,b,RandomForestClassifier(n_estimators=180,max_depth=8,class_weight="balanced",random_state=17))
    m2,val2,r2=fit_log("V2_GradientBoosting_evolved",c,d,GradientBoostingClassifier(n_estimators=120,learning_rate=.06,max_depth=2,random_state=17))
    ver1=register(r1,"v1"); ver2=register(r2,"v2")
    selected="v2" if val2["f1_high"]>=val1["f1_high"] else "v1"
    production=m2 if selected=="v2" else m1
    report={}
    for name,model in [("v1",m1),("v2",m2)]:
        report[name]={"overall":metrics(hold.failure_risk,model.predict(build_features(hold)))}
        for condition in ["normal","high_workload"]:
            part=hold[hold.condition==condition]
            report[name][condition]=metrics(part.failure_risk,model.predict(build_features(part)))
    joblib.dump(production,ARTIFACTS/"production_model.joblib")
    result={"validation":{"v1":val1,"v2":val2},"heldout":report,"selected_production_model":selected,
            "registered_versions":{"v1":ver1,"v2":ver2},"primary_metric":"positive-class High F1-score"}
    (ARTIFACTS/"model_comparison.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return selected

if __name__=="__main__":
    train_evaluate()
