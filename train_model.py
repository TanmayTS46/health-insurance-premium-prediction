import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df=pd.read_csv("health_insurance_premium_prediction_dataset.csv").drop_duplicates()
df["age_group"]=pd.cut(df.age,bins=[17,30,45,60,75],labels=["18-30","31-45","46-60","61-75"])
X=df.drop(columns=["premium_inr","customer_name"]); y=df.premium_inr
num=["age","weight_kg","bmi","insurance_cover_lakh","policy_term_years"]; cat=["age_group"]
pre=ColumnTransformer([("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)])
Xt,Xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42)
models={"Linear Regression":(LinearRegression(),{}),"KNN Regressor":(KNeighborsRegressor(),{"model__n_neighbors":[5,9],"model__weights":["uniform","distance"]}),"Decision Tree":(DecisionTreeRegressor(random_state=42),{"model__max_depth":[5,10,None],"model__min_samples_split":[2,5]}),"Random Forest":(RandomForestRegressor(random_state=42,n_jobs=1),{"model__n_estimators":[100],"model__max_depth":[None,12],"model__min_samples_split":[2,5]})}
rows=[]; fitted={}
for name,(est,grid) in models.items():
    pipe=Pipeline([("preprocessor",pre),("model",est)])
    if grid:
        search=GridSearchCV(pipe,grid,cv=3,scoring="neg_mean_absolute_error",n_jobs=1); search.fit(Xt,yt); fitted[name]=search.best_estimator_; params=search.best_params_
    else: fitted[name]=pipe.fit(Xt,yt); params={}
    pred=fitted[name].predict(Xv); mse=mean_squared_error(yv,pred)
    rows.append({"Model":name,"MAE":mean_absolute_error(yv,pred),"MSE":mse,"RMSE":np.sqrt(mse),"R2":r2_score(yv,pred),"Best Parameters":str(params)})
results=pd.DataFrame(rows).sort_values("RMSE"); results.to_csv("model_comparison.csv",index=False)
winner=results.iloc[0]["Model"]; joblib.dump(fitted[winner],"best_premium_model.joblib")
print(results.to_string(index=False)); print("Best model:",winner)
