#%%
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from scikeras.wrappers import KerasClassifier
from sklearn.metrics import make_scorer, f1_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.regularizers import L2
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix

#%%
os.chdir(r"C:\Users\YangxLiu\Downloads\Coding Challenges\Titanic\titanic")


train = pd.read_csv('train.csv').set_index("PassengerId")
# gender_submission = pd.read_csv('gender_submission.csv').set_index("PassengerId")
test = pd.read_csv('test.csv').set_index("PassengerId")

X_train = train.drop(["Survived"], axis=1)
y_train = train["Survived"]

X_train_copy = X_train.copy()
y_train_copy = y_train.copy()

## Additional train/test set

train_base = train.iloc[:700].copy()
train_test= train[700:].copy()


# Data Exploration
missing_cabin_count = train['Cabin'].isna().sum()


# Scatter plot of Fare
def scatterplot(title, x, y, xlabel, ylabel, grid=True, hue=None):
    plt.figure(figsize=(10, 6))
    if hue!=None:
        plt.scatter(y, x, alpha=0.5, hue=hue)
    else:
        plt.scatter(y, x, alpha=0.5)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if grid:
        plt.grid(True)
    plt.show()

scatterplot("Scatter Plot of Fare", x=train["Fare"], y=train.index, xlabel='PassengerId', ylabel='Fare')
scatterplot("Scatter Plot of Fare", x=train["Fare"], y=train['Survived'], xlabel='Survived', ylabel='Fare')

sns.scatterplot(data=train, x='Pclass', y='Fare', hue='Embarked', alpha=0.7)
plt.show()

pd.crosstab(train['Embarked'], train['Pclass'])
train.groupby(by="Embarked")['Pclass'].mean()
train.groupby(by="Embarked")['Fare'].mean()
train.groupby(by="Survived")['Fare'].mean()
train.groupby(by="Pclass")['Fare'].mean()


def calculate_iv(df, feature, target):
    # Create a frequency table
    freq_table = pd.crosstab(df[feature], df[target], normalize='columns')
    freq_table.columns = ['Bad', 'Good']
    freq_table['Total'] = freq_table['Bad'] + freq_table['Good']
    
    # Calculate WOE
    freq_table['WOE'] = np.log(freq_table['Good'] / freq_table['Bad'])
    
    # Calculate IV
    freq_table['IV'] = (freq_table['Good'] - freq_table['Bad']) * freq_table['WOE']
    iv = freq_table['IV'].sum()
    
    return iv

ivs = {}
for col in train.columns:
    if train[col].dtype != "int64" and train[col].dtype != "float64":
        ivs[col] =  calculate_iv(train, col, 'Survived')
    else:
        ivs[col] = train[[col, 'Survived']].corr().iloc[1, 0]

#%%
# NOTE:
# want to create a "class" variable using PCA (Embarked, Fare, Cabin, Sibsp?, Parch?)
# want to create family name variable -> name + Sibsp + Parch
# want to do a XGBoost model, Random Forest, Neural Network, Logistic Regression (outside option)


#%% Simple Neural Network 

def f1_score_metric(y_true, y_pred):
    # y_pred = (y_pred > 0.5).astype(float).flatten()
    tp = tf.reduce_sum(tf.cast(tf.cast(y_true, float) * y_pred, 'float'), axis=0)
    fp = tf.reduce_sum(tf.cast((1 - tf.cast(y_true, float)) * y_pred, 'float'), axis=0) 
    fn = tf.reduce_sum(tf.cast(tf.cast(y_true, float) * (1 - y_pred), 'float'), axis=0) 

    precision = tp / (tp + fp + tf.keras.backend.epsilon())
    recall = tp / (tp + fn + tf.keras.backend.epsilon())
    f1 = 2 * precision * recall / (precision + recall + tf.keras.backend.epsilon())
    return f1

def data_processing_simple_nn(X, y, use_cols=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']):
    X_base = X[use_cols].copy()
    y_base = y.copy()

    X_dummies = pd.get_dummies(X_base[["Sex", "Embarked"]])
    X_base = X_base.drop(["Sex", "Embarked"], axis=1)
    X_base = pd.concat([X_base, X_dummies], axis=1)

    scaler = StandardScaler()
    cols_to_normalize = ["Age", "Fare"]
    X_base[cols_to_normalize] = scaler.fit_transform(X_base[cols_to_normalize])
    X_base[X_base.isna().any(axis=1)]   # only Age has nan values
    X_base = X_base.fillna(0)    # fill nan values with 0

    return X_base, y_base

X_base, y_base = data_processing_simple_nn(X_train, y_train)

simple_nn = Sequential([
    Dense(24, activation="relu", kernel_regularizer=L2(0.01), input_shape=(X_base.shape[1],)),
    Dense(16, activation="relu", kernel_regularizer=L2(0.01), input_shape=(X_base.shape[1],)),
    Dense(8, activation="relu", kernel_regularizer=L2(0.01), input_shape=(X_base.shape[1],)),
    Dense(1, activation="sigmoid")
])

simple_nn.compile(optimizer="adam", 
                  loss="binary_crossentropy", 
                  metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), tf.keras.metrics.AUC(), 
                           tf.keras.metrics.F1Score() ]
                  )

simple_nn.fit(X_base, y_base, epochs=100)
eval_metrics = simple_nn.evaluate(X_base, y_base, verbose=0)

y_pred_prob = simple_nn.predict(X_base)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
conf_matrix = confusion_matrix(y_base, y_pred)

# %% Neural net using K-fold cross validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

metrics_train = []
metrics_val = []
metric_mapping = np.array(["loss", "accuracy", "precision", "recall", "AUC", "F1"])

for train_index, val_index in kf.split(X_train_copy):
    # print(len(train_index), len(val_index))
    X_train, X_val = X_train_copy.iloc[train_index], X_train_copy.iloc[val_index]
    y_train, y_val = y_train_copy.iloc[train_index], y_train_copy.iloc[val_index]

    X_train, y_train = data_processing_simple_nn(X=X_train, y=y_train)
    X_val, y_val = data_processing_simple_nn(X=X_val, y=y_val)

    simple_nn = Sequential([
        Dense(24, activation="relu", kernel_regularizer=L2(0.01), input_shape=(X_base.shape[1],)),
        Dense(16, activation="relu", kernel_regularizer=L2(0.01)),
        Dense(8, activation="relu", kernel_regularizer=L2(0.01)),
        Dense(1, activation="sigmoid")
    ])

    simple_nn.compile(optimizer="adam", 
                      loss="binary_crossentropy", 
                      metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                               tf.keras.metrics.AUC(), f1_score_metric]
                    )
    
    simple_nn.fit(X_train, y_train, epochs=100, verbose=0)
    eval_metrics_train = simple_nn.evaluate(X_train, y_train, verbose=0)
    eval_metrics_val = simple_nn.evaluate(X_val, y_val, verbose=0)
    
    metrics_train.append(eval_metrics_train)
    metrics_val.append(eval_metrics_val)

metrics_train = np.array(metrics_train)
metrics_val = np.array(metrics_val)


# %% Hyperparameter Tuning 
f1_scorer = make_scorer(f1_score)

def create_model(optimizer='adam', n1=16, n2=16, n3=16, activation='relu', reg=0.01):
    model = Sequential([
        Dense(n1, activation=activation, kernel_regularizer=L2(reg), input_shape=(X_base.shape[1],)),
        Dense(n2, activation=activation, kernel_regularizer=L2(reg)),
        Dense(n3, activation=activation, kernel_regularizer=L2(reg)),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    return model

model = KerasClassifier(model=create_model, epochs=50, batch_size=32, verbose=0, optimizer="adam")

# Define the grid of hyperparameters
param_grid = {
    'model__n1': [16, 32, 64],
    'model__n2': [16, 32, 64],
    'model__n3': [8, 16, 32, 64],
    # "model__reg": [0.01, 0.1, 0.05, 0.005],
    'batch_size': [16, 32]
}

# Perform grid search
grid = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, scoring=f1_scorer)
grid_result = grid.fit(X_base, y_base)
results_df = pd.DataFrame(grid.cv_results_)
sorted_results = results_df.sort_values(by="mean_test_score", ascending=False)

final_nn = Sequential([
    Dense(16, activation="relu", kernel_regularizer=L2(0.01), input_shape=(X_base.shape[1],)),
    Dense(32, activation="relu", kernel_regularizer=L2(0.01)),
    Dense(32, activation="relu", kernel_regularizer=L2(0.01)),
    Dense(1, activation="sigmoid")
])

final_nn.compile(optimizer="adam", 
                    loss="binary_crossentropy", 
                    metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                            tf.keras.metrics.AUC(), f1_score_metric]
                )
final_nn.fit(X_base, y_base, epochs=100, verbose=0)
final_eval = final_nn.evaluate(X_base, y_base, verbose=0)

# %% Implementing Learning Curves for regularization term
from sklearn.model_selection import train_test_split
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_base, y_base, test_size=0.2, random_state=42, stratify=y_train
)

def binary_classification_error(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    # Calculate the absolute difference between actual and predicted values
    error = tf.abs(y_true - tf.round(y_pred))
    return tf.reduce_mean(error)

final_nn = Sequential([
    Dense(16, activation="relu", kernel_regularizer=L2(0.01), input_shape=(X_train_split.shape[1],)),
    Dense(32, activation="relu", kernel_regularizer=L2(0.01)),
    Dense(32, activation="relu", kernel_regularizer=L2(0.01)),
    Dense(1, activation="sigmoid")
])

final_nn.compile(optimizer="adam", 
                    loss="binary_crossentropy", 
                    metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                            tf.keras.metrics.AUC(), f1_score_metric, binary_classification_error]
                )
final_nn.fit(X_train_split, y_train_split, epochs=100, verbose=0)
final_eval = final_nn.evaluate(X_train_split, y_train_split, verbose=0)


regularization_terms = [0.001, 0.01, 0.05, 0.1, 0.5]
def learning_curve_loop(reg_term, model, eval_data="train"):
    model.compile(optimizer="adam", 
                        loss="binary_crossentropy", 
                        metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                                tf.keras.metrics.AUC(), f1_score_metric, binary_classification_error]
                    )
    model.fit(X_train_split, y_train_split, epochs=50, verbose=0)
    if eval_data=="train":
        return model.evaluate(X_train_split, y_train_split, verbose=0)
    elif eval_data=="val":
        return model.evaluate(X_val_split, y_val_split, verbose=0)

def gen_learning_curve(reg_term_list, model, outtype="dict", eval_data="train"):
    if outtype=="dict":
        out_dict = {}
        for reg_term in reg_term_list:
            out_dict[reg_term] = learning_curve_loop(reg_term, model, eval_data=eval_data)
        return out_dict
    
    elif outtype=="array":
        out_array = []
        for reg_term in reg_term_list:
            out_array.append(learning_curve_loop(reg_term, model, eval_data=eval_data))
        out_array = np.array(out_array)
        return out_array

learning_curve_results_train = gen_learning_curve(regularization_terms, final_nn, outtype="array", eval_data="train")
learning_curve_results_val = gen_learning_curve(regularization_terms, final_nn, outtype="array", eval_data="val")


# %% Pre-built package
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
import numpy as np

simple_nn_wrapper = KerasClassifier(model=final_nn, epochs=100, verbose=0)

# Generate learning curves
train_sizes, train_scores, val_scores = learning_curve(
    estimator=simple_nn_wrapper,
    X=X_base,
    y=y_base,
    cv=3,  # Number of K-Folds
    scoring='f1',  # Metric to evaluate
)




# %% Auto implementation of K-fold validation

from scikeras.wrappers import KerasClassifier
from sklearn.model_selection import cross_val_score, KFold

# Define a function to create the model
def create_simple_nn():
    model = Sequential([
        Dense(24, activation="relu", kernel_regularizer=L2(0.01), input_shape=(X_base.shape[1],)),
        Dense(16, activation="relu", kernel_regularizer=L2(0.01)),
        Dense(8, activation="relu", kernel_regularizer=L2(0.01)),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", 
                  loss="binary_crossentropy", 
                  metrics=[tf.keras.metrics.Accuracy(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                           tf.keras.metrics.AUC(), f1_score_metric])
    return model

# Wrap the model using KerasClassifier
simple_nn_wrapper = KerasClassifier(model=create_simple_nn, epochs=100, verbose=0)

# Perform K-fold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(simple_nn_wrapper, X_base, y_base, cv=kf, 
                            scoring=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), 
                                    tf.keras.metrics.AUC(), f1_score_metric])

print("Cross-validation scores:", cv_scores)
print("Mean accuracy:", cv_scores.mean())



# %% Refined Random Forest





#%%
## Simple Random Forest - Example Model

from sklearn.ensemble import RandomForestClassifier

y = train_base["Survived"]

features = ["Pclass", "Sex", "SibSp", "Parch"]
# features = ['Pclass', 'Name', 'Sex', 'Age', 'SibSp', 'Parch', 'Ticket',
#        'Fare', 'Cabin', 'Embarked']
X = pd.get_dummies(train_base[features])
X_test = pd.get_dummies(train_test[features])

model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
model.fit(X, y)
predictions = model.predict(X_test)


valid_pred = train_test.copy()
valid_pred['Predicted'] = predictions
valid_pred
pd.crosstab(valid_pred["Predicted"], valid_pred["Survived"])