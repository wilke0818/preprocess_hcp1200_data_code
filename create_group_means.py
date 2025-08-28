import os
import numpy as np
import pandas as pd

from scipy import stats
from scipy.spatial import distance
from sklearn import metrics
import csv

from multiprocessing import Pool

def thresholded_dice_auc(y_true, y_pred, absolute_val=True,return_all=False,dx=1):
    if absolute_val:
        y_true = np.abs(y_true)
        y_pred = np.abs(y_pred)

    y_true_sorted = sorted(list(y_true),reverse=True)
    y_pred_sorted = sorted(list(y_pred),reverse=True)
    dice_scores = []

    i = 5
    y_true_thresh = y_true_sorted[int(len(y_true_sorted)*(i/100.0))]
    y_pred_thresh = y_pred_sorted[int(len(y_pred_sorted)*(i/100.0))]
    y_true_thresholded = np.zeros(y_true.shape)
    y_true_thresholded[np.where(y_true > y_true_thresh)[0]] = 1
    y_pred_thresholded = np.zeros(y_pred.shape)
    y_pred_thresholded[np.where(y_pred > y_pred_thresh)[0]] = 1
    while np.sum(y_true_thresholded) + np.sum(y_pred_thresholded) == 0 and i+1 < 10:
        i+=1
        y_true_thresh = y_true_sorted[int(len(y_true_sorted)*(i/100.0))]
        y_pred_thresh = y_pred_sorted[int(len(y_pred_sorted)*(i/100.0))]
        y_true_thresholded = np.zeros(y_true.shape)
        y_true_thresholded[np.where(y_true > y_true_thresh)[0]] = 1
        y_pred_thresholded = np.zeros(y_pred.shape)
        y_pred_thresholded[np.where(y_pred > y_pred_thresh)[0]] = 1

    intersection = np.sum(y_true_thresholded * y_pred_thresholded)
    dice = (2. * intersection) / (np.sum(y_true_thresholded) + np.sum(y_pred_thresholded))
    dice_scores.append(dice)


    for thresh in range(10,51,dx):
        y_true_thresh = y_true_sorted[int(len(y_true_sorted)*(thresh/100.0))]
        y_pred_thresh = y_pred_sorted[int(len(y_pred_sorted)*(thresh/100.0))]
        y_true_thresholded = np.zeros(y_true.shape)
        y_true_thresholded[np.where(y_true > y_true_thresh)[0]] = 1
        y_pred_thresholded = np.zeros(y_pred.shape)
        y_pred_thresholded[np.where(y_pred > y_pred_thresh)[0]] = 1


        intersection = np.sum(y_true_thresholded * y_pred_thresholded)
        dice = (2. * intersection) / (np.sum(y_true_thresholded) + np.sum(y_pred_thresholded))
        dice_scores.append(dice)

    auc = 0
    for i in range(len(dice_scores)-1):
        auc+= (dice_scores[i]+dice_scores[i+1])/2*(dx/100.0)

    if return_all: return auc, np.array(dice_scores)
    return auc


def create_averages(parcellation):

    output_path = f"group_averages/{parcellation}/"

    subject_dir = f'hcp1200_rest_removed_z_scored_hrf_5_parcellated_normalized/4s456/localizer_responses/sub-1/'
    tasks = os.listdir(subject_dir)
    group_averages = {}
    for task in tasks:
        task_dir = os.path.join(subject_dir,task)
        group_averages[task] = {}
        contrasts = ['_'.join(os.path.splitext(f)[0].split('_')[:3]) for f in os.listdir(task_dir) if 'median' not in f and 't_stat' not in f]
        for contrast in contrasts:
            if 'motor_avg' in contrast:
                group_averages[task]['motor_avg'] = []
            else:
                group_averages[task][contrast] = []


    if parcellation=='unparcellated':
        data_dir = 'hcp1200_non_7t_localizers/localizer_responses'
    else:
        data_dir = f'hcp1200_non_7t_localizers_parcellated/{parcellation}/localizer_responses'

    #subjects = os.listdir(data_dir)
    non_7t_subjects = pd.read_csv('non_7t_subjects.csv')
    subjects = [str(f) for f in list(non_7t_subjects['Subject'].unique())]
    for subject in subjects:
        subject_data_dir = os.path.join(data_dir,subject)
        if not os.path.exists(subject_data_dir):
            continue
        tasks = os.listdir(subject_data_dir)
        for task in tasks:
            task_data_dir = os.path.join(subject_data_dir,task)
            contrasts = [f for f in os.listdir(task_data_dir)]
            for contrast in contrasts:
                if 'median' in contrast or 't_stat' in contrast: continue
                contrast_name = '_'.join(os.path.splitext(contrast)[0].split('_')[:3])
                contrast_name = 'motor_avg' if 'motor_avg' in contrast_name else contrast_name
                
                contrast_data = np.load(os.path.join(task_data_dir,contrast))
                if parcellation == 'unparcellated':
                    group_averages[task][contrast_name].append(contrast_data['z_stats'])
                else:
                    group_averages[task][contrast_name].append(contrast_data)

    for task in group_averages:
        for contrast in group_averages[task]:
            output_dir = os.path.join(output_path,task,contrast)
            os.makedirs(output_dir,exist_ok=True)
            output_name = f"group_average_of_{len(group_averages[task][contrast])}_subjects.npy"
            group_average = np.mean(group_averages[task][contrast],axis=0)
            np.save(os.path.join(output_dir,output_name),group_average)
            group_averages[task][contrast] = group_average


    
    example_data_dir = '/orcd/scratch/bcs/001/wilke18/loss_test_focal/ica_15_to_4s456/mini_dice_model/story_vs_math_mean_z_stats/data/'
    train_csv = 'full_train.csv'
    outputs_csv = 'model_test_outputs.csv'

    train_set = pd.read_csv(os.path.join(example_data_dir,train_csv))
    test_set = pd.read_csv(os.path.join(example_data_dir,outputs_csv))
    
    test_subjects = set(test_set['subject'].unique())
    train_subjects = set(train_set['subject'].unique())
    
    unparcellated_data_dir = 'hcp1200_filtered_extracted_rest_removed_z_scored_hrf_5/localizer_responses/'
    parcellated_data_dir = 'hcp1200_rest_removed_z_scored_hrf_5_parcellated_normalized'
    
    group_averages_unparcellated = {}
    test_group = {}
    group_averages_parcellated = {}
    test_group_parcellated = {}
    
    results = []
    individual_results = []
    
    if parcellation == 'unparcellated':
        #generate group average
        subj_dirs = [f for f in os.listdir(unparcellated_data_dir)]
        for subj_dir in subj_dirs:
            subj_path = os.path.join(unparcellated_data_dir,subj_dir)
            tasks = os.listdir(subj_path)
            for task in tasks:
                if task not in group_averages_unparcellated: 
                    group_averages_unparcellated[task] = {}
                    test_group[task] = {}
                task_path = os.path.join(subj_path,task)
                contrasts = os.listdir(task_path)
                for contrast in contrasts:
                    contrast_no_ext = os.path.splitext(contrast)[0]
                    if subj_dir in train_subjects:
                        if contrast_no_ext not in group_averages_unparcellated[task]: group_averages_unparcellated[task][contrast_no_ext] = []
                        contrast_path = os.path.join(task_path,contrast)
                        group_averages_unparcellated[task][os.path.splitext(contrast)[0]].append(np.load(contrast_path)['z_stats'])
                    else:
                        if contrast_no_ext not in test_group[task]: test_group[task][contrast_no_ext] = []
                        contrast_path = os.path.join(task_path,contrast)
                        test_group[task][os.path.splitext(contrast)[0]].append(np.load(contrast_path)['z_stats'])
    
        correlation_total = 0
        dice_auc_total = 0
        r2_score_total = 0
    
        for task in test_group:
            for contrast in test_group[task]:
                correlation_total = 0
                dice_auc_total = 0
                group_average = group_averages[task][contrast]#np.mean(group_averages_unparcellated[task][contrast],axis=0)
                for i,subject_map in enumerate(test_group[task][contrast]):
                    correlation =  stats.pearsonr(subject_map,group_average).statistic
                    dice_auc_val, dice_auc_scores = thresholded_dice_auc(subject_map,group_average,dx=5,return_all=True)
                    r2_score = metrics.r2_score(subject_map,group_average)
                    correlation_total+=correlation
                    dice_auc_total+=dice_auc_val
                    r2_score_total+=r2_score
                    individual_results.append({
                        'parcellation':"unparcellated",
                        'subject_num':i,
                        'task':task,
                        'contrast':contrast,
                        'correlation':correlation,
                        'dice_auc_val':dice_auc_val,
                        'dice_auc_scores':dice_auc_scores,
                        'r2':r2_score
                        })

                results.append(["unparcellated",task,contrast,correlation_total/len(test_group[task][contrast]),dice_auc_total/len(test_group[task][contrast]), r2_score_total/len(test_group[task][contrast])])
        return results, individual_results
    
    
    else:
        group_averages_parcellated[parcellation] = {}
        test_group_parcellated[parcellation] = {}
        subj_dirs = [f for f in os.listdir(os.path.join(parcellated_data_dir,parcellation,'localizer_responses'))]
        for subj_dir in subj_dirs:
            subj_path = os.path.join(parcellated_data_dir,parcellation,'localizer_responses',subj_dir)
            tasks = os.listdir(subj_path)
            for task in tasks:
                if task not in group_averages_parcellated[parcellation]:
                    group_averages_parcellated[parcellation][task] = {}
                    test_group_parcellated[parcellation][task] = {}
                task_path = os.path.join(subj_path,task)
                contrasts = os.listdir(task_path)
                for contrast in contrasts:
                    if 'median' in contrast or 't_stat' in contrast:
                        continue
                    contrast_no_ext = os.path.splitext(contrast)[0]
                    contrast_name = '_'.join(contrast_no_ext.split('_')[:3])
                    contrast_name = 'motor_avg' if 'motor_avg' in contrast_name else contrast_name
                    if subj_dir in train_subjects:
                        if contrast_name not in group_averages_parcellated[parcellation][task]: group_averages_parcellated[parcellation][task][contrast_name] = []
                        contrast_path = os.path.join(task_path,contrast)
                        group_averages_parcellated[parcellation][task][contrast_name].append(np.load(contrast_path))
                    else:
                        if contrast_name not in test_group_parcellated[parcellation][task]: test_group_parcellated[parcellation][task][contrast_name] = []
                        contrast_path = os.path.join(task_path,contrast)
                        test_group_parcellated[parcellation][task][contrast_name].append(np.load(contrast_path))
    
   
        #print('group_avg keys',parcellation,group_averages_parcellated[parcellation].keys())
        #print('test_group_parcellated keys',parcellation,test_group_parcellated[parcellation].keys())
        assert set(group_averages_parcellated[parcellation].keys()) == set(test_group_parcellated[parcellation].keys()), f"{parcellation} has non matching tasks"
        for task in test_group_parcellated[parcellation]:
            #print('group_avg task keys',parcellation,task,group_averages_parcellated[parcellation][task].keys())
            #print('test_group_parcellated task keys',task,parcellation,test_group_parcellated[parcellation][task].keys())
            assert set(test_group_parcellated[parcellation][task].keys()) == set(group_averages_parcellated[parcellation][task].keys()), f"{parcellation} {task} have non matching contrasts"
            for contrast in test_group_parcellated[parcellation][task]:
                correlation_total = 0
                dice_auc_total = 0
                r2_score_total = 0
                group_average = group_averages[task][contrast]#np.mean(group_averages_parcellated[parcellation][task][contrast],axis=0)
                #for subject_map in test_group_parcellated[parcellation][task][contrast]:
                for i,subject_map in enumerate(test_group_parcellated[parcellation][task][contrast]):
                    correlation =  stats.pearsonr(subject_map,group_average).statistic
                    dice_auc_val, dice_auc_scores = thresholded_dice_auc(subject_map,group_average,dx=5,return_all=True)
                    r2_score = metrics.r2_score(subject_map,group_average)
                    correlation_total+=correlation
                    dice_auc_total+=dice_auc_val
                    r2_score_total+=r2_score
                    individual_results.append({
                        'parcellation':parcellation,
                        'subject_num':i,
                        'task':task,
                        'contrast':contrast,
                        'correlation':correlation,
                        'dice_auc_val':dice_auc_val,
                        'dice_auc_scores':dice_auc_scores,
                        'r2':r2_score
                        })

                results.append([parcellation,task,contrast,correlation_total/len(test_group_parcellated[parcellation][task][contrast]),dice_auc_total/len(test_group_parcellated[parcellation][task][contrast]), r2_score_total/len(test_group_parcellated[parcellation][task][contrast])])

                #results.append([parcellation,task,contrast,correlation_total/len(test_group_parcellated[parcellation][task][contrast]),dice_auc_total/len(test_group_parcellated[parcellation][task][contrast])])
        return results,individual_results


def main():

    parcellations = ['4s1056','4s456', '4s156','ica_15','ica_25','ica_50','ica_100', 'unparcellated']
    

    # Create a pool of worker processes
    with Pool(processes=8) as pool:
        # Map the function to the items and get the results
        results = pool.map(create_averages, parcellations)
    print(results)

    with open('large_group_mean_prediction_results.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['Parcellation','Task','Contrast','Correlation','Dice AUC', 'R2 Score'])
        for result, _ in results:
            writer.writerows(result)

    data_frames = [pd.DataFrame(ind_results) for _,ind_results in results]
    combined_df = pd.concat(data_frames, ignore_index=True)
    combined_df.to_csv('large_group_mean_prediction_individual_results.csv',index=False)

if __name__=='__main__':
    main()
