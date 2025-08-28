import os
import numpy as np
import argparse
from dotenv import load_dotenv
import pandas as pd

import math

def main():
    load_dotenv()

    # example call: python make_datasheets.py --parcellation 4s1056
    parser = argparse.ArgumentParser(description="A simple script for ...")
    parser.add_argument('--subject_data_csv', default='filtered_restricted_subject_data.csv', type=str, help='Path to subject data CSV')
    parser.add_argument('--stimuli_data_v1', default='Pre_20140821_version',type=str,help='Path to stimuli data based on version')
    parser.add_argument('--stimuli_data_v2', default='Post_20140821_version',type=str,help='Path to stimuli data based on version')
    parser.add_argument('--input_parcellation', default='4s1056',type=str,help='Input parcellation used')
    parser.add_argument('--output_parcellation', default='4s1056',type=str,help='Output Parcellation used')
    parser.add_argument('--parcellated_data_dir', default='hcp1200_rest_removed_z_scored_hrf_5_parcellated_normalized')
    
    #assumes these two are the same, if not use output path to indicate the stimuli aggregation
    parser.add_argument('--input_aggregation_method', type=str,help='Aggregation method of parcels for stimuli')
    parser.add_argument('--output_aggregation_method', type=str,help='Aggregation method of parcels for localizers')

    parser.add_argument('--localizer_statistic', default='z_stat',type=str,help='Statistic for localizer')
    parser.add_argument('--multitask_targets_output_dir', default='multitask_localizers',type=str)
    parser.add_argument('--multitask_name',type=str)
    parser.add_argument('--output_path', default='multitask_contrast_datasheets',type=str,help='Where to put the output data')
    args = parser.parse_args()

    tasks_to_combine = {
            'language': ['story_vs_math'],
            'relational': ['relational_vs_baseline'],
            'wm': ['face_vs_baseline'],
            'social': ['tom_vs_baseline'],
            'age': None,
    #        'gender': None
        }

    # First need to make appropriate npz files based on desired task


    # Second need to make actual datasheet

    input_data_dir = os.path.join(args.parcellated_data_dir,args.input_parcellation)
    output_data_dir = os.path.join(args.parcellated_data_dir,args.output_parcellation)

    base_dir = os.getenv("HCP_PROCESSING_DIR")

    subject_data = pd.read_csv(os.path.join(base_dir,args.subject_data_csv))
    subject_data = subject_data[['study_subject_id','7T_fMRI_Mov_Vrs','family_grouping','Age_in_Yrs','Race','Ethnicity','Gender']]

    contrast_data = {}
    contrast_datasheet = []
    non_family_count = 1

    for index, row in subject_data.iterrows():
        subject = row['study_subject_id']
        stimuli_path = args.stimuli_data_v1 if row['7T_fMRI_Mov_Vrs']==1 else args.stimuli_data_v2
        if row['family_grouping'] and not pd.isna(row['family_grouping']):
            #print(row['family_grouping'])
            group_id = row['family_grouping']
        else:
            group_id = f"NOFAM-{non_family_count}"
            non_family_count += 1

        age = row['Age_in_Yrs']
        gender = row['Gender']
        ethnicity = row['Ethnicity']
        race = row['Race']

        subject_localizer_path = os.path.join(output_data_dir,'localizer_responses',subject)
        subject_movie_path = os.path.join(input_data_dir,'naturalistic_stimuli_responses',subject)
        tasks = os.listdir(subject_localizer_path)
        for task in tasks_to_combine:
            if task == 'age' or task == 'gender':
                contrast_data[f"{task}"] = np.load(os.path.join(args.parcellated_data_dir,task,f"{subject}_{task}.npy"))
            else:
                task_path = os.path.join(subject_localizer_path,task)
                for contrast_type in tasks_to_combine[task]:
                    contrasts = os.listdir(task_path)
                    #print(contrasts)
                    contrasts = [contrast for contrast in contrasts if (args.output_aggregation_method is None or args.output_aggregation_method in contrast) and args.localizer_statistic in contrast and contrast_type in contrast]
                    #print(contrast_type)
                    #print(contrasts)
                    assert len(contrasts)==1
                    contrast_data[f"{task}_{contrast_type}"] = np.load(os.path.join(task_path,contrasts[0]))
            
        multitask_targets_path = os.path.join(args.multitask_targets_output_dir, args.output_parcellation, subject)
        multitask_targets_file = os.path.join(multitask_targets_path, f"{args.multitask_name}.npz")
        os.makedirs(multitask_targets_path, exist_ok=True)
        np.savez(multitask_targets_file, **contrast_data)

        #print(os.listdir(subject_movie_path)) 
        #print(args.input_aggregation_method)
        movies = [movie for movie in os.listdir(subject_movie_path) if args.input_aggregation_method is None or args.input_aggregation_method in movie]
        #print(movies)
        for movie in movies:
                    movie_name = '_'.join(os.path.splitext(movie)[0].split('_')[:-1]) if args.input_aggregation_method else os.path.splitext(movie)[0]#remove mean/median tag
                    stimuli_name = f"{movie_name}" if row['7T_fMRI_Mov_Vrs']==1 else f"{movie_name}_v2"
                    #sanity check
                    #assert os.path.exists(os.path.join(task_path,contrast_path))
                    assert os.path.exists(os.path.join(subject_movie_path,movie))
                    assert os.path.exists(os.path.join(base_dir,stimuli_path,f"{stimuli_name}.mp4"))
                    contrast_datasheet.append({
                        'subject': subject,
                        'group_id': group_id,
                        'age': age,
                        'race': race,
                        'ethnicity': ethnicity,
                        'gender': gender,
                        'stimuli_path': os.path.abspath(os.path.join(base_dir,stimuli_path,f"{stimuli_name}.mp4")),
                        'subject_stimuli_response_path': os.path.abspath(os.path.join(subject_movie_path,movie)),
                        'localizer_path': os.path.abspath(multitask_targets_file)
                    })
    
    
    parcellation_str = args.input_parcellation if args.input_parcellation==args.output_parcellation else f"{args.input_parcellation}_to_{args.output_parcellation}"
    output_dir = os.path.join(base_dir,args.output_path,f"{parcellation_str}")
    os.makedirs(output_dir,exist_ok=True)
    df = pd.DataFrame(contrast_datasheet)
    #print(contrast_datasheet)
    print(df)
    df.to_csv(os.path.join(output_dir,f"{args.multitask_name}.csv"),index=False)

if __name__=='__main__':
    main()
