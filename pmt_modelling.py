import pandas as pd 
import numpy as np
import warnings
import joblib
warnings.filterwarnings("ignore")
import xgboost
from sklearn.metrics import confusion_matrix, mean_squared_error, accuracy_score
from scipy.stats import kendalltau, spearmanr
from sklearn.utils.fixes import parse_version, sp_version
from sklearn.utils import resample
import argparse
import math

def compute_decile_ranks(predictions):
    predictions = np.array(predictions)
    sorted_indices = np.argsort(predictions)
    
    ranks = np.zeros(len(predictions), dtype=np.int32)
    num_samples = len(predictions)
    decile_size = num_samples // 10
    
    for i in range(10):
        start_idx = i * decile_size
        end_idx = (i + 1) * decile_size if i < 9 else num_samples
        ranks[sorted_indices[start_idx:end_idx]] = i
    
    return ranks

def compute_group(df):
    df['group20'] = np.where(df['decile']<=1,0,1)
    df['group40'] = np.where(df['decile']<=3,0,1)
    df['group60'] = np.where(df['decile']<=5,0,1)
    return df

def metrics_evaluation(test_df):
    rank = compute_decile_ranks(test_df['pred'])
    test_df['decile_pred'] = rank

    test_df['qtl_pred'] = np.nan 

    test_df.loc[(test_df['decile_pred'].isin([0,1])),'qtl_pred']=0
    test_df.loc[(test_df['decile_pred'].isin([2,3])),'qtl_pred']=1
    test_df.loc[(test_df['decile_pred'].isin([4,5])),'qtl_pred']=2
    test_df.loc[(test_df['decile_pred'].isin([6,7])),'qtl_pred']=3
    test_df.loc[(test_df['decile_pred'].isin([8,9])),'qtl_pred']=4

    test_df['group20_pred'] = np.where(test_df['decile_pred']<=1,0,1)
    test_df['group40_pred'] = np.where(test_df['decile_pred']<=3,0,1)
    test_df['group60_pred'] = np.where(test_df['decile_pred']<=5,0,1)

    taudcl = kendalltau(test_df['decile_pred'], test_df['decile']).correlation
    tauGroup20 = kendalltau(test_df['group20_pred'], test_df['group20']).correlation
    tauGroup40 = kendalltau(test_df['group40_pred'], test_df['group40']).correlation
    tauGroup60 = kendalltau(test_df['group60_pred'], test_df['group60']).correlation

    mse = mean_squared_error(test_df['KAPITA'], test_df['pred'])
    rmse = np.round(np.sqrt(mse), 2)

    ie20 = inclusion_exclusion(test_df, 'group20_pred', 'group20')
    ie40 = inclusion_exclusion(test_df, 'group40_pred', 'group40')
    ie60 = inclusion_exclusion(test_df, 'group60_pred', 'group60')

    acc20 = accuracy_score(test_df['group20'], test_df['group20_pred'])
    acc40 = accuracy_score(test_df['group40'], test_df['group40_pred'])
    acc60 = accuracy_score(test_df['group60'], test_df['group60_pred'])
    
    return taudcl, tauGroup20, tauGroup40, tauGroup60, ie20, ie40, ie60, rmse, acc20, acc40, acc60


def inclusion_exclusion(testset, pred_group, group):
    tp, fp, fn, tn = confusion_matrix(testset[pred_group], testset[group]).ravel()
    ie = fp / (tp+fp)
    ee = fn / (tp+fn)
    result = {'ie':ie, 'ee':ee}
    return result


def create_new_kode_kab(df):
    df['kode_kab_new'] = df['kode_kab']
    df.loc[df['kode_kab']==1473, 'kode_kab_new']= 1472
    df.loc[df['kode_kab']==9401, 'kode_kab_new']= 9501
    df.loc[df['kode_kab']==9413, 'kode_kab_new']= 9502
    df.loc[df['kode_kab']==9414, 'kode_kab_new']= 9503
    df.loc[df['kode_kab']==9415, 'kode_kab_new']= 9504
    df.loc[df['kode_kab']==9404, 'kode_kab_new']= 9604
    df.loc[df['kode_kab']==9411, 'kode_kab_new']= 9608
    df.loc[df['kode_kab']==9410, 'kode_kab_new']= 9605
    df.loc[df['kode_kab']==9412, 'kode_kab_new']= 9601
    df.loc[df['kode_kab']==9433, 'kode_kab_new']= 9607
    df.loc[df['kode_kab']==9434, 'kode_kab_new']= 9602
    df.loc[df['kode_kab']==9435, 'kode_kab_new']= 9606
    df.loc[df['kode_kab']==9436, 'kode_kab_new']= 9603
    df.loc[df['kode_kab']==9402, 'kode_kab_new']= 9702
    df.loc[df['kode_kab']==9417, 'kode_kab_new']= 9708
    df.loc[df['kode_kab']==9416, 'kode_kab_new']= 9707
    df.loc[df['kode_kab']==9418, 'kode_kab_new']= 9704
    df.loc[df['kode_kab']==9431, 'kode_kab_new']= 9705
    df.loc[df['kode_kab']==9432, 'kode_kab_new']= 9706
    df.loc[df['kode_kab']==9430, 'kode_kab_new']= 9703
    df.loc[df['kode_kab']==9429, 'kode_kab_new']= 9701
    df.loc[df['kode_kab']==9107, 'kode_kab_new']= 9202
    df.loc[df['kode_kab']==9106, 'kode_kab_new']= 9203
    df.loc[df['kode_kab']==9108, 'kode_kab_new']= 9201
    df.loc[df['kode_kab']==9109, 'kode_kab_new']= 9205
    df.loc[df['kode_kab']==9110, 'kode_kab_new']= 9204
    df.loc[df['kode_kab']==9171, 'kode_kab_new']= 9271
    return df


def extract_province_code(kode_kab):
    #mengambil 2 angka diawal  
    return int(str(int(kode_kab))[:2])


def hierarchical_bootstrap_provincial(df, target_kab, prov_col='R101', 
                                     kab_col='kode_kab_new', random_state=None):
    np.random.seed(random_state)
    target_prov = extract_province_code(target_kab)
    prov_data = df[df[prov_col] == target_prov].copy()
    kab_in_prov = prov_data[kab_col].unique()

    K = len(kab_in_prov)
    min_target = math.ceil(K / 2)
    remaining = K - min_target
    other_kabs = kab_in_prov[kab_in_prov != target_kab]
    if len(other_kabs) == 0:
        kab_samples = np.array([target_kab] * K)
    else:
        target_part = np.array([target_kab] * min_target)

        other_part = np.random.choice(
            other_kabs,
            size=remaining,
            replace=True
        )
        kab_samples = np.concatenate([target_part, other_part])
        np.random.shuffle(kab_samples)

    boot_df = []
    
    for kab in kab_samples:
        print("kode kabuapten : ", kab)
        kab_data = prov_data[prov_data[kab_col] == kab]
        
        if len(kab_data) > 0:
            sampled_kab = resample(
                kab_data,
                replace=True,
                n_samples=len(kab_data),
                random_state=random_state
            )
            boot_df.append(sampled_kab)
    return pd.concat(boot_df, ignore_index=True)


def partial_pooling_xgboost_provincial(full_train_df, target_kab, test_df, 
                                       predictors, target='lpcexp', 
                                       n_bootstrap=100, xgb_params=None, 
                                       random_state=123):
    
    if xgb_params is None:
        xgb_params = {
            'objective': 'reg:squarederror',
            'colsample_bytree': 0.3,
            'learning_rate': 0.01,
            'max_depth': 5,
            'n_estimators': 700,
            'reg_lambda': 0.01,
            'subsample': 0.7,
            'seed': random_state
        }
    
    predictions = []
    X_test = test_df[predictors]
    
    target_prov = extract_province_code(target_kab)
    print(f'  Target Province: {target_prov} | Running {n_bootstrap} bootstrap iterations...')
    
    for b in range(n_bootstrap):
        boot_data = hierarchical_bootstrap_provincial(
            df=full_train_df,
            target_kab=target_kab,
            prov_col='R101',
            kab_col='kode_kab_new',
            random_state=random_state + b
        )

        X_train = boot_data[predictors]
        y_train = boot_data[target]
        model = xgboost.XGBRegressor(**xgb_params)
        model.fit(X_train, y_train, verbose=False)

        pred_log = model.predict(X_test)
        predictions.append(pred_log)
        
        if (b + 1) % 20 == 0:
            print(f'    Completed {b + 1}/{n_bootstrap} iterations')
    
    return np.array(predictions)

def partialPoolingModels_Provincial(full_train_df, target_kab, test_df, 
                                   train_description, test_description, 
                                   predictor, variable, RANDOM_STATE, path_model,
                                   n_bootstrap=100):
    
    solver = "highs" if sp_version >= parse_version("1.6.0") else "interior-point"
    metrics_eval = []
    
    print(f'District: {target_kab}')

    bootstrap_preds = partial_pooling_xgboost_provincial(
        full_train_df=full_train_df,
        target_kab=target_kab,
        test_df=test_df,
        predictors=predictor,
        target='lpcexp',
        n_bootstrap=n_bootstrap,
        random_state=RANDOM_STATE
    )

    test_df['lpcexp_pred'] = bootstrap_preds.mean(axis=0)
    test_df['lpcexp_sd'] = bootstrap_preds.std(axis=0)

    test_df['pred'] = np.exp(test_df['lpcexp_pred'])
    test_df['pred_sd'] = np.exp(test_df['lpcexp_sd'])
    
    taudcl, tauGroup20, tauGroup40, tauGroup60, ie20, ie40, ie60, rmse, acc20, acc40, acc60 = metrics_evaluation(test_df)
    
    metrics_eval.append([
        target_kab, target_kab, train_description, test_description, 
        'PartialPooling-Provincial-XGBoost', ie20['ie'], ie40['ie'], ie60['ie'], rmse,
        acc20, acc40, acc60, taudcl, tauGroup20, tauGroup40, tauGroup60,
        len(full_train_df[full_train_df['R101']==extract_province_code(target_kab)]), 
        len(test_df), variable, 'lpcexp'
    ])
    
    joblib.dump({
        'predictions': bootstrap_preds,
        'mean': test_df['lpcexp_pred'].values,
        'std': test_df['lpcexp_sd'].values,
        'province': extract_province_code(target_kab)
    }, f'{path_model}bootstrap_preds_prov_{target_kab}.pkl')
    
    perf = pd.DataFrame(metrics_eval, columns=[
        'district_train', 'district_test', 'train', 'test',
        'model', 'IE20', 'IE40', 'IE60','RMSE', 
        'Acc20', 'Acc40', 'Acc60', 'taudcl', 'tauGroup20', 'tauGroup40', 'tauGroup60',
        'train_size', 'test_size', 'variable', 'target_variable'
    ])
    
    return perf


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dirpath', type=str, help="path to the directory of susenas file")
    parser.add_argument('--ssn22', type=str, help="Susenas 2022 file name")
    parser.add_argument('--ssn23', type=str, help="Susenas 2023 file name")
    parser.add_argument('--modelpath', type=str, help="directory path to save pmt models")
    parser.add_argument('--yeartest', type=int, help="year to test")
    parser.add_argument('--nbootstrap', type=int, default=50, help="number of bootstrap iterations")
    
    args = parser.parse_args()
    path = args.dirpath
    path_model = args.modelpath
    
    df22 = pd.read_csv(path + args.ssn22)
    df23 = pd.read_csv(path + args.ssn23)
    
    print('Susenas 2022 size: ', df22.shape)
    print('Susenas 2023 size: ', df23.shape) 
    
    df22['year'] = 2022
    df23['year'] = 2023
    
    predictors = ['h_hhcount','h_nmale','h_nfemale','h_nage04','h_nage519','h_nage2064','h_nage65up', 
                 'h_ngrad_sd','h_ngrad_smp', 'h_ngrad_sma','h_ngrad_d','h_ngrad_s','h_notgrad',
                 'h_sec1_stat1', 'h_sec1_stat2', 'h_sec1_stat3', 'h_sec1_stat4', 'h_sec1_stat5', 'h_sec1_stat6',
                 'h_sec2_stat1', 'h_sec2_stat2', 'h_sec2_stat3', 'h_sec2_stat4', 'h_sec2_stat5', 'h_sec2_stat6',
                 'h_sec3_stat1', 'h_sec3_stat2', 'h_sec3_stat3', 'h_sec3_stat4', 'h_sec3_stat5', 'h_sec3_stat6',
                 'h_neverschool', 'h_stillschool', 'h_notschool','h_house1','h_house2','h_house3','h_house4',
                 'h_floor1','h_floor2','h_floor3','h_floor4', 'h_wall1','h_wall2','h_wall3','h_wall4',
                 'h_roof1','h_roof2','h_roof3','h_roof4', 'h_dwater1','h_dwater2','h_dwater3','h_dwater4','h_dwater5',
                 'h_lighting1','h_lighting2','h_lighting3', 'h_epower1','h_epower2','h_epower3',
                 'h_cookingfuel1','h_cookingfuel2','h_cookingfuel3','h_cookingfuel4','h_cookingfuel5',
                 'h_toiltype1','h_toiltype2','h_toiltype3','h_toiltype4', 'h_toiltype5', 'h_toiltype6', 
                 'h_septic1','h_septic2','h_septic3', 'h_septic4', 'h_septic5',
                 'h_asset_lpg5kg', 'h_asset_fridge', 'h_asset_ac', 'h_asset_wheater', 'h_asset_phone', 
                 'h_asset_computer', 'h_asset_jewelry', 'h_asset_motorcycle', 'h_asset_boat', 
                 'h_asset_motorboat', 'h_asset_car', 'h_asset_tv', 'h_asset_smartphone', 'h_asset_land', 
                 'h_lnluaslantai', 'h_nfamily','h_notmarried', 'h_married', 'h_divorced', 'h_widowed']
    
    print('Number of predictors: ', len(predictors))
    
    variables = predictors + ['kode_kab', 'kode_kab_new', 'h_luaslantai', 'KAPITA', 'FOOD', 'NONFOOD', 'EXPEND',
                              'pcexp', 'lpcexp', 'lfood', 'lnonfood', 'URUT', 'year', 
                              'decile', 'group20', 'group40', 'group60']
    
    df22 = compute_group(df22)
    df23 = compute_group(df23)

    df22 = create_new_kode_kab(df22)
    df23 = create_new_kode_kab(df23)
    

    
    RANDOM_STATE = 123
    N_BOOTSTRAP = args.nbootstrap

    traindf = df22[variables + ['R101']].copy()
    print(f'Train set: {traindf.shape}')
    print(f'Number of provinces: {traindf["R101"].nunique()}')
    
    yeartest = args.yeartest
    if yeartest == 2023:
        testdf = df23[variables + ['R101']].copy()
    else:
        testdf = df22[variables + ['R101']].copy()
    
    print(f'Test set: {testdf.shape}')
    print(f'Bootstrap iterations: {N_BOOTSTRAP}')
    
    perf = pd.DataFrame([], columns=[
        'district_train', 'district_test', 'train', 'test',
        'model', 'IE20', 'IE40', 'IE60','RMSE', 
        'Acc20', 'Acc40', 'Acc60', 'taudcl', 'tauGroup20', 'tauGroup40', 'tauGroup60',
        'train_size', 'test_size', 'variable', 'target_variable'
    ])
    
    # partial pooling
    for kab in np.unique(traindf['kode_kab_new']):
        testset = testdf[testdf['kode_kab_new']==kab].copy()
        
        if len(testset) == 0:
            continue
            
        outcome = partialPoolingModels_Provincial(
            full_train_df=traindf,  
            target_kab=kab,
            test_df=testset,
            train_description='2022', 
            test_description=str(yeartest), 
            predictor=predictors, 
            variable='encodingHH', 
            RANDOM_STATE=RANDOM_STATE, 
            path_model=path_model,
            n_bootstrap=N_BOOTSTRAP
        )
        perf = pd.concat([perf, outcome])
    
    print('\n' + '='*60)
    print('Selesai')
    perf.to_excel(f"{path_model}perf_partialpooling_provincial_test_{yeartest}.xlsx", index=False)
    print(f'\nHasil pemodelan PMT dengan testing tahun {yeartest})')
    print(perf)