
## Core Libraries
import pandas as pd 
import os 

## Scikit-Learn - For machine learning pipelines and data preprocessing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn_features.transformers import DataFrameSelector


## Load dataset using Pandas 

path = os.path.join(os.getcwd(), 'housing.csv')
df = pd.read_csv(path)


## Clean categorical values: Replace '<1H OCEAN' to avoid potential deployment syntax issues
df['ocean_proximity']=df['ocean_proximity'].replace('<1H OCEAN', '1H OCEAN')

## Feature Engineering: Extract and append new domain-specific features
df['rooms_per_household'] = df['total_rooms'] / df['households']
df['bedroms_per_rooms'] = df['total_bedrooms'] / df['total_rooms']
df['population_per_household'] = df['population'] / df['households']

## Separate dataset into features (X) and target variable (y) 
X =df.drop(columns=['median_house_value'], axis=1)
y =df['median_house_value']

## Perform a randomized split into training and testing sets (cross-validation will be used for validation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, shuffle=True, random_state=123)

## Isolate numerical and categorical feature columns  
num_cols  = X_train.select_dtypes(include = [float,int]).columns.tolist()
cat_cols  = X_train.select_dtypes(exclude =[float,int]).columns.tolist()



## Construct preprocessing pipelines 
num_pipline =Pipeline ( steps=[
                        ('selector', DataFrameSelector(num_cols )),
                        ('impute', SimpleImputer(strategy='median')),
                        ('scaller',StandardScaler())
                              ]

                        )
cat_pipline =Pipeline ( steps=[
                        ('selcetor', DataFrameSelector(cat_cols)),
                        ('impute', SimpleImputer(strategy='constant',fill_value='missing')),
                        ('ohe',OneHotEncoder(sparse_output=False))
                              ]
                        )



total_pipeline  = FeatureUnion(transformer_list=[
    ('num',num_pipline),
    ('cat',cat_pipline)
])

X_train_final = total_pipeline.fit_transform(X_train)


def preprocess_new(X_new):
    ''' 
    Preprocesses new data instances for model inference.
    
    Args:
        X_new (pd.DataFrame): The input features in the exact expected order:
            ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 
             'population', 'households', 'median_income', 'ocean_proximity']
        All features are numerical except the last one, which is categorical.
        
    Returns:
        np.ndarray: Preprocessed feature array ready for model prediction.
    '''
    # Compute feature engineering columns
    X_new = X_new.copy()
    X_new['rooms_per_household'] = X_new['total_rooms'] / X_new['households']
    X_new['bedroms_per_rooms'] = X_new['total_bedrooms'] / X_new['total_rooms']
    X_new['population_per_household'] = X_new['population'] / X_new['households']
    
    return total_pipeline.transform(X_new)


