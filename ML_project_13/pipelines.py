import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
import xgboost as xgb
from sklearn.metrics import f1_score, accuracy_score


def split_folds(train_index, test_index, X_train, y_train):
    X_train_fold = X_train.values[train_index]
    y_train_fold = y_train.values[train_index]
    X_val_fold = X_train.values[test_index,:]
    y_val_fold = y_train.values[test_index]
    return X_train_fold, y_train_fold, X_val_fold, y_val_fold



######## RF PIPELINE #########



def train_RF_KFold(X_train, y_train, ne, md, best_params, best_f1, results):
    F1s, ACCs = [], []
    kfold = KFold(n_splits=3)
    for train_index, test_index in kfold.split(X_train):
        X_train_fold, y_train_fold, X_val_fold, y_val_fold = split_folds(train_index, test_index, X_train, y_train)
        RF = RandomForestClassifier(n_estimators=ne, criterion='gini', max_depth=md)
        RF.fit(X_train_fold, y_train_fold)
        y_pred = RF.predict(X_val_fold)
        F1s.append(f1_score(y_val_fold, y_pred, average='weighted'))
        ACCs.append(accuracy_score(y_val_fold, y_pred))

    mean_F1, mean_Acc = np.mean(F1s), np.mean(ACCs)
    if mean_F1 > best_f1:
        best_f1 = mean_F1
        best_params['n_estimators'], best_params['max_depth'] = ne, md
        print('NEW BEST RF:')
    results.append({'F1_score': mean_F1, 'Accuracy': mean_Acc, 'n_estimators': ne, 'max_depth': md})
    print(f'f1_score:{mean_F1:.3f} -- estmiator_n={ne}, max_depth={md}')
    return best_params, best_f1, results

def RF_pipeline(X_train, y_train):
    best_params = {'n_estimators': None, 'max_depth': None}
    results = []
    best_f1 = 0
    n_estimators, max_depth = [100, 200, 350], [2, 5, None]

    for ne in n_estimators:
        for md in max_depth:
            best_params, best_f1, results = train_RF_KFold(X_train, y_train, ne, md, best_params, best_f1, results)
    pd.DataFrame(results).to_csv('results/RF_crossval.csv', index=False)
    return best_params, best_f1



######## KNN PIPELINE #########



def train_KNN_KFold(X_train, y_train, n_neighbors, weights, best_params, best_f1, results):
    F1s, ACCs = [], []
    kfold = KFold(n_splits=3)
    for train_index, test_index in kfold.split(X_train):
        X_train_fold, y_train_fold, X_val_fold, y_val_fold = split_folds(train_index, test_index, X_train, y_train)
        KNN = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
        KNN.fit(X_train_fold, y_train_fold)
        y_pred = KNN.predict(X_val_fold)
        F1s.append(f1_score(y_val_fold, y_pred, average='weighted'))
        ACCs.append(accuracy_score(y_val_fold, y_pred))

    mean_F1, mean_Acc = np.mean(F1s), np.mean(ACCs)
    if mean_F1 > best_f1:
        best_f1 = mean_F1
        best_params['n_neighbors'], best_params['weights'] = n_neighbors, weights
        print('NEW BEST KNN:')
    results.append({'F1_score': mean_F1, 'Accuracy': mean_Acc, 'n_neighbors': n_neighbors, 'weights': weights})
    print(f'f1_score: {mean_F1:.3f} -- n_neighbors={n_neighbors}, weights={weights}')
    return best_params, best_f1, results

def KNN_pipeline(X_train, y_train):
    best_params = {'n_neighbors': None, 'weights': None}
    results = []
    best_f1 = 0
    n_neighbors = [3, 5, 7, 12]
    weights = ['uniform', 'distance']

    for nn in n_neighbors:
        for wt in weights:
            best_params, best_f1, results = train_KNN_KFold(X_train, y_train, nn, wt, best_params, best_f1, results)
    pd.DataFrame(results).to_csv('results/KNN_crossval.csv', index=False)
    return best_params, best_f1


def train_MLP_KFold(X_train, y_train, hidden_layer_sizes, learning_rate_init, activation, best_params, best_f1, results):
    F1s, ACCs = [], []
    kfold = KFold(n_splits=3)
    for train_index, test_index in kfold.split(X_train):
        X_train_fold, y_train_fold, X_val_fold, y_val_fold = split_folds(train_index, test_index, X_train, y_train)
        MLP = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, learning_rate_init=learning_rate_init, activation=activation, max_iter=2000, random_state=42)
        MLP.fit(X_train_fold, y_train_fold)
        y_pred = MLP.predict(X_val_fold)
        F1s.append(f1_score(y_val_fold, y_pred, average='weighted'))
        ACCs.append(accuracy_score(y_val_fold, y_pred))

    mean_F1, mean_Acc = np.mean(F1s), np.mean(ACCs)
    if mean_F1 > best_f1:
        best_f1 = mean_F1
        best_params['hidden_layer_sizes'], best_params['learning_rate_init'], best_params['activation'] = hidden_layer_sizes, learning_rate_init, activation
        print('NEW BEST MLP:')
    results.append({'F1_score': mean_F1, 'Accuracy': mean_Acc, 'hidden_layer_sizes': hidden_layer_sizes, 'learning_rate_init': learning_rate_init, 'activation': activation})
    print(f'f1_score: {mean_F1:.3f} -- hidden_layer_sizes={hidden_layer_sizes}, learning_rate_init={learning_rate_init}, activation={activation}')
    return best_params, best_f1, results

def MLP_pipeline(X_train, y_train):
    best_params = {'hidden_layer_sizes': None, 'learning_rate_init': None, 'activation': None}
    results = []
    best_f1 = 0
    hidden_layer_sizes = [(40, 30), (100,), (100,100)]
    learning_rate_init = [0.01, 0.001]
    activation = ['tanh', 'relu']

    for hls in hidden_layer_sizes:
        for lr in learning_rate_init:
            for act in activation:
                best_params, best_f1, results = train_MLP_KFold(X_train, y_train, hls, lr, act, best_params, best_f1, results)
    pd.DataFrame(results).to_csv('results/MLP_crossval.csv', index=False)
    return best_params, best_f1



######## LR PIPELINE #########



def train_LR_KFold(X_train, y_train, C, best_params, best_f1, results):
    F1s, ACCs = [], []
    kfold = KFold(n_splits=3)
    for train_index, test_index in kfold.split(X_train):
        X_train_fold, y_train_fold, X_val_fold, y_val_fold = split_folds(train_index, test_index, X_train, y_train)
        LR = LogisticRegression(C=C, max_iter=2000)
        LR.fit(X_train_fold, y_train_fold)
        y_pred = LR.predict(X_val_fold)
        F1s.append(f1_score(y_val_fold, y_pred, average='weighted'))
        ACCs.append(accuracy_score(y_val_fold, y_pred))

    mean_F1, mean_Acc = np.mean(F1s), np.mean(ACCs)
    if mean_F1 > best_f1:
        best_f1 = mean_F1
        best_params['C'] = C
        print('NEW BEST LogReg:')
    print(f'f1_score: {mean_F1:.3f} -- C={C}')
    results.append({'F1_score': mean_F1, 'Accuracy': mean_Acc, 'C': C})
    return best_params, best_f1, results

def LR_pipeline(X_train, y_train):
    best_params = {'C': None}
    results = []
    best_f1 = 0
    C_values = [0.01, 0.1, 1, 10, 100]

    for C_val in C_values:
        best_params, best_f1, results = train_LR_KFold(X_train, y_train, C_val, best_params, best_f1, results)
    pd.DataFrame(results).to_csv('results/LR_crossval.csv', index=False)
    return best_params, best_f1



######## XGB PIPELINE #########



def train_XGB_KFold(X_train, y_train, n_estimators, learning_rate, max_depth, best_params, best_f1, results):
    F1s, ACCs = [], []
    kfold = KFold(n_splits=3)
    for train_index, test_index in kfold.split(X_train):
        X_train_fold, y_train_fold, X_val_fold, y_val_fold = split_folds(train_index, test_index, X_train, y_train)
        XGB = xgb.XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth)
        XGB.fit(X_train_fold, y_train_fold)
        y_pred = XGB.predict(X_val_fold)
        F1s.append(f1_score(y_val_fold, y_pred, average='weighted'))
        ACCs.append(accuracy_score(y_val_fold, y_pred))

    mean_F1, mean_Acc = np.mean(F1s), np.mean(ACCs)
    if mean_F1 > best_f1:
        best_f1 = mean_F1
        best_params['n_estimators'], best_params['learning_rate'], best_params['max_depth'] = n_estimators, learning_rate, max_depth
        print('NEW BEST XGB:')
    results.append({'F1_score': mean_F1, 'Accuracy': mean_Acc, 'n_estimators': n_estimators, 'learning_rate': learning_rate, 'max_depth': max_depth})
    print(f'f1_score: {mean_F1:.3f} -- n_estimators={n_estimators}, learning_rate={learning_rate}, max_depth={max_depth}')
    return best_params, best_f1, results

def XGB_pipeline(X_train, y_train):
    best_params = {'n_estimators': None, 'learning_rate': None, 'max_depth': None}
    results = []
    best_f1 = 0
    n_estimators_values = [100, 300]
    learning_rate_values = [0.01, 0.3]
    max_depth_values = [4, 9]

    for n_estimators in n_estimators_values:
        for learning_rate in learning_rate_values:
            for max_depth in max_depth_values:
                best_params, best_f1, results = train_XGB_KFold(X_train, y_train, n_estimators, learning_rate, max_depth, best_params, best_f1, results)
    pd.DataFrame(results).to_csv('results/XGB_crossval.csv', index=False)
    return best_params, best_f1
                


######## EXT PIPELINE #########



def train_ET_KFold(X_train, y_train, ne, md, cw, best_params, best_f1, results):
    F1s, ACCs = [], []
    kfold = KFold(n_splits=3)
    for train_index, test_index in kfold.split(X_train):
        X_train_fold, y_train_fold, X_val_fold, y_val_fold = split_folds(train_index, test_index, X_train, y_train)
        ET = ExtraTreesClassifier(n_estimators=ne, criterion='gini', max_depth=md, class_weight=cw)
        ET.fit(X_train_fold, y_train_fold)
        y_pred = ET.predict(X_val_fold)
        F1s.append(f1_score(y_val_fold, y_pred, average='weighted'))
        ACCs.append(accuracy_score(y_val_fold, y_pred))

    mean_F1, mean_Acc = np.mean(F1s), np.mean(ACCs)
    if mean_F1 > best_f1:
        best_f1 = mean_F1
        best_params['n_estimators'], best_params['max_depth'], best_params['class_weight'] = ne, md, cw
        print('NEW BEST ET:')
    results.append({'F1_score': mean_F1, 'Accuracy': mean_Acc, 'n_estimators': ne, 'max_depth': md, 'class_weight': cw})
    print(f'f1_score:{mean_F1:.3f} -- n_estimators={ne}, max_depth={md}, class_weight={cw}')
    return best_params, best_f1, results

def ET_pipeline(X_train, y_train):
    best_params = {'n_estimators': None, 'max_depth': None, 'class_weight': None}
    results = []
    best_f1 = 0
    n_estimators = [100, 300]
    max_depth = [5, None]
    class_weight = ['balanced', 'balanced_subsample']

    for ne in n_estimators:
        for md in max_depth:
            for cw in class_weight:
                best_params, best_f1, results = train_ET_KFold(X_train, y_train, ne, md, cw, best_params, best_f1, results)
    pd.DataFrame(results).to_csv('results/ET_crossval.csv', index=False)
    return best_params, best_f1



######## VOTING CLASSIFIER #########

def Assemble_and_Use_VotingClassifier(X_train, y_train, X_test, y_test, voting: str, model_list: list[tuple]):
    voting_classifier = VotingClassifier(estimators=model_list, voting=voting)
    voting_classifier.fit(X_train, y_train)
    
    y_pred = voting_classifier.predict(X_test)

    F1, ACC = f1_score(y_test, y_pred, average='weighted'), accuracy_score(y_test, y_pred)

    print(f'VotingEnsembleClassifier:\nF1_score:{F1:.3f}, Accuracy:{ACC:.3f}\nThe Classifier consists of the following best performing models from before:')
    for model in model_list:
        print(f'{model[0]}')

    return voting_classifier, y_pred, F1, ACC